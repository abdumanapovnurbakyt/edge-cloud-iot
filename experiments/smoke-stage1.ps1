<#
.SYNOPSIS
    Stage 1 smoke test: runs the Docker stand, waits until every frame is in the journal
    and checks that the latencies are filled in.

.DESCRIPTION
    Results go to experiments/results/<run-id>/ (not committed):
      frames.jsonl          per-frame journal written by the edge node
      run-info.json         parameters, seed, commit hash
      compose.resolved.yml  the exact compose configuration of the run
      compose.log           logs of all containers
      summary.json          counts and latency percentiles
    Latencies of stage 1 come from stub models (fixed sleeps): they check the pipeline,
    they are not measurements of real models.

.EXAMPLE
    .\experiments\smoke-stage1.ps1

.EXAMPLE
    .\experiments\smoke-stage1.ps1 -Cameras 4 -FramesPerCamera 25 -KeepRunning
#>
[CmdletBinding()]
param(
    [int]$Cameras = 2,
    [int]$FramesPerCamera = 50,
    [double]$Fps = 5,
    [long]$Seed = 42,
    [int]$TimeoutSec = 600,
    # Leave the containers running after the test (for Grafana, logs, manual checks).
    [switch]$KeepRunning
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3.0

$repo = Split-Path -Parent $PSScriptRoot
$compose = Join-Path $repo 'deploy\docker-compose.yml'
$runId = 'stage1-smoke-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$resultsDir = Join-Path $repo "experiments\results\$runId"
$journal = Join-Path $resultsDir 'frames.jsonl'
$expected = $Cameras * $FramesPerCamera
$invariant = [Globalization.CultureInfo]::InvariantCulture

function Invoke-Native([string]$Description, [scriptblock]$Command) {
    # Docker writes progress to stderr; that must not be treated as a PowerShell error.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Command } finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "$Description failed with exit code $LASTEXITCODE" }
}

function Write-Utf8([string]$Path, [string]$Text) {
    # UTF-8 without BOM, so Python and pandas read the files without surprises.
    [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding $false))
}

function Get-Stats([double[]]$Values) {
    if ($Values.Count -eq 0) { return $null }
    $sorted = $Values | Sort-Object
    $pick = { param($p) $sorted[[Math]::Max(0, [Math]::Ceiling($p * $sorted.Count) - 1)] }
    [ordered]@{
        p50 = & $pick 0.50
        p95 = & $pick 0.95
        p99 = & $pick 0.99
        max = $sorted[-1]
    }
}

function Get-LineCount([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    return @(Get-Content $Path).Count
}

New-Item -ItemType Directory -Force $resultsDir | Out-Null

# ---- reproducibility: parameters, seed and commit next to the results ----
$commit = (git -C $repo rev-parse HEAD)
$dirty = [bool](git -C $repo status --porcelain)
$runInfo = [ordered]@{
    runId            = $runId
    startedAt        = (Get-Date).ToString('o')
    commit           = $commit
    dirtyWorkingTree = $dirty
    seed             = $Seed
    cameras          = $Cameras
    framesPerCamera  = $FramesPerCamera
    fps              = $Fps
    expectedFrames   = $expected
    note             = 'Stage 1: stub models, latencies are simulated sleeps, not measurements.'
}
Write-Utf8 (Join-Path $resultsDir 'run-info.json') ($runInfo | ConvertTo-Json)

$env:RESULTS_DIR = $resultsDir
$env:CAMERA_COUNT = "$Cameras"
$env:CAMERA_FRAMES = "$FramesPerCamera"
$env:CAMERA_FPS = $Fps.ToString($invariant)
$env:CAMERA_SEED = "$Seed"

Write-Host "Run $runId -> $resultsDir"
Invoke-Native 'docker compose config' {
    Write-Utf8 (Join-Path $resultsDir 'compose.resolved.yml') ((docker compose -f $compose config) -join "`n")
}

$failed = $true
try {
    Invoke-Native 'docker compose up' { docker compose -f $compose up --build --detach }

    # ---- wait: all frames recorded, or the camera finished and the journal stopped growing ----
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $lastCount = -1
    $stableSince = Get-Date
    while ($true) {
        $count = Get-LineCount $journal
        if ($count -ne $lastCount) { $lastCount = $count; $stableSince = Get-Date }
        $cameraState = (docker compose -f $compose ps -a --format '{{.State}}' camera-sim)
        Write-Host ("  journal: {0}/{1} frames, camera-sim: {2}" -f $count, $expected, $cameraState)
        if ($count -ge $expected) { break }
        if ($cameraState -eq 'exited' -and ((Get-Date) - $stableSince).TotalSeconds -ge 10) { break }
        if ((Get-Date) -gt $deadline) { throw "Timeout after $TimeoutSec s: $count of $expected frames" }
        Start-Sleep -Seconds 2
    }
    # In-flight escalations may still finish; give them a moment.
    Start-Sleep -Seconds 3

    $cameraExit = (docker compose -f $compose ps -a --format '{{.ExitCode}}' camera-sim)

    # ---- checks ----
    $records = @(Get-Content $journal | ForEach-Object { $_ | ConvertFrom-Json })
    $problems = New-Object System.Collections.Generic.List[string]
    if ($records.Count -ne $expected) { $problems.Add("expected $expected journal lines, got $($records.Count)") }
    if ("$cameraExit" -ne '0') { $problems.Add("camera-sim exit code $cameraExit (some frames not published)") }
    foreach ($group in ($records | Group-Object frameId | Where-Object Count -gt 1)) {
        $problems.Add("duplicate frame $($group.Name)")
    }
    foreach ($r in $records) {
        if ($r.status -ne 'PROCESSED') { continue }
        foreach ($field in 'queueMs', 'edgeInferenceMs', 'edgeTotalMs', 'endToEndMs') {
            if ($null -eq $r.$field) { $problems.Add("$($r.frameId): $field is empty") }
        }
        if ($r.decision -eq 'ESCALATE_CLOUD' -and $null -eq $r.networkMs) {
            $problems.Add("$($r.frameId): escalated but networkMs is empty")
        }
        if ($r.finalSource -eq 'CLOUD' -and $null -eq $r.cloudInferenceMs) {
            $problems.Add("$($r.frameId): cloud answer but cloudInferenceMs is empty")
        }
    }

    $processed = @($records | Where-Object { $_.status -eq 'PROCESSED' })
    $escalated = @($processed | Where-Object { $_.decision -eq 'ESCALATE_CLOUD' })
    $summary = [ordered]@{
        runId           = $runId
        frames          = $records.Count
        expected        = $expected
        processed       = $processed.Count
        dropped         = @($records | Where-Object { $_.status -eq 'DROPPED' }).Count
        failed          = @($records | Where-Object { $_.status -eq 'FAILED' }).Count
        escalated       = $escalated.Count
        cloudAnswers    = @($processed | Where-Object { $_.finalSource -eq 'CLOUD' }).Count
        edgeFallbacks   = @($processed | Where-Object { $_.finalSource -eq 'EDGE_FALLBACK' }).Count
        payloadBytesAvg = [Math]::Round((($records | Measure-Object payloadBytes -Average).Average), 0)
        queueMs         = Get-Stats ([double[]]@($processed | ForEach-Object { $_.queueMs }))
        edgeTotalMs     = Get-Stats ([double[]]@($processed | ForEach-Object { $_.edgeTotalMs }))
        networkMs       = Get-Stats ([double[]]@($escalated | Where-Object { $null -ne $_.networkMs } | ForEach-Object { $_.networkMs }))
        endToEndMs      = Get-Stats ([double[]]@($processed | ForEach-Object { $_.endToEndMs }))
        problems        = @($problems)
    }
    Write-Utf8 (Join-Path $resultsDir 'summary.json') ($summary | ConvertTo-Json -Depth 4)

    Write-Host ''
    Write-Host ("Frames: {0}/{1}, processed {2}, dropped {3}, failed {4}" -f `
        $summary.frames, $expected, $summary.processed, $summary.dropped, $summary.failed)
    Write-Host ("Escalated: {0} (cloud answered {1}, fallback {2})" -f `
        $summary.escalated, $summary.cloudAnswers, $summary.edgeFallbacks)
    foreach ($name in 'queueMs', 'edgeTotalMs', 'networkMs', 'endToEndMs') {
        $s = $summary[$name]
        if ($null -ne $s) {
            Write-Host ("{0,-12} p50 {1,8:N1}  p95 {2,8:N1}  max {3,8:N1}" -f $name, $s.p50, $s.p95, $s.max)
        }
    }
    if ($problems.Count -gt 0) {
        Write-Host ''
        Write-Host "FAILED: $($problems.Count) problem(s), first ones:" -ForegroundColor Red
        $problems | Select-Object -First 10 | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    } else {
        Write-Host ''
        Write-Host "OK: all $expected frames recorded with latencies. Results: $resultsDir" -ForegroundColor Green
        $failed = $false
    }
} finally {
    Invoke-Native 'docker compose logs' {
        Write-Utf8 (Join-Path $resultsDir 'compose.log') ((docker compose -f $compose logs --no-color) -join "`n")
    }
    if (-not $KeepRunning) {
        Invoke-Native 'docker compose down' { docker compose -f $compose down }
    }
}

if ($failed) { exit 1 }
