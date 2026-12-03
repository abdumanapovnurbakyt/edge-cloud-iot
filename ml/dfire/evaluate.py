"""Evaluates the ONNX models on val and test from the original files and writes the predictions.

    cd ml
    .venv\\Scripts\\python.exe -m dfire.evaluate

Inputs are prepared by the exact preprocessing contract (R-008), without the uint8 cache.
Committed outputs:

* ``ml/results/predictions_val.csv``, ``predictions_test.csv`` - one row per frame: labels,
  box counts, file size, image size and the probabilities of the three models;
* ``ml/results/metrics.json`` - metrics at threshold 0.5, the model selection checks (R-010),
  CPU latency, preprocessing time;
* ``models/manifest.json`` - SHA-256, size, role and input/output spec of the ONNX models.

The edge FP32 and cloud models are used by the system; the edge INT8 model is evaluated
only to document why it was rejected (R-010).

Probabilities are rounded to 6 decimals before metrics are computed, so the metrics match
the CSV files exactly. Latency is measured on this machine's CPU (batch 1, after warm-up).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tqdm import tqdm

from . import dataset, metrics, prepare, preprocess, runinfo
from .export_onnx import INPUT_NAME, OUTPUT_NAME

MODELS = {
    "p_edge_fp32": {"file": "edge_mobilenetv3s_fp32.onnx", "arch": "mobilenet_v3_small", "precision": "fp32",
                    "role": "edge"},
    "p_cloud": {"file": "cloud_convnext_tiny_fp32.onnx", "arch": "convnext_tiny", "precision": "fp32",
                "role": "cloud"},
    "p_edge_int8": {"file": "edge_mobilenetv3s_int8.onnx", "arch": "mobilenet_v3_small", "precision": "int8",
                    "role": "rejected"},
}
ESCALATION_SHARES = (0.05, 0.1, 0.2, 0.3)
DEFAULT_MODELS = runinfo.REPO_ROOT / "models"
DEFAULT_RESULTS = runinfo.REPO_ROOT / "ml" / "results"
FRAME_COLUMNS = ("name", "split", "label", "n_smoke", "n_fire", "file_bytes", "image_format", "width", "height")


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def predict(records: list[dataset.FrameRecord], data_root: Path, sessions: dict, workers: int,
            chunk: int = 256, batch: int = 32) -> dict[str, np.ndarray]:
    paths = [str(data_root / r.image_path) for r in records]
    outputs: dict[str, list[np.ndarray]] = {column: [] for column in sessions}
    with Pool(workers) as pool:
        for start in tqdm(range(0, len(paths), chunk), desc="predict", unit="chunk"):
            inputs = np.stack(pool.map(preprocess.load_for_model, paths[start:start + chunk], chunksize=8))
            for column, model in sessions.items():
                for b in range(0, len(inputs), batch):
                    outputs[column].append(model.run([OUTPUT_NAME], {INPUT_NAME: inputs[b:b + batch]})[0][:, 0])
    return {column: np.round(np.concatenate(parts).astype(np.float64), 6) for column, parts in outputs.items()}


def benchmark(model: ort.InferenceSession, inputs: np.ndarray, warmup: int, runs: int) -> dict:
    for i in range(warmup):
        model.run([OUTPUT_NAME], {INPUT_NAME: inputs[i % len(inputs)][None]})
    times = []
    for i in range(runs):
        x = inputs[i % len(inputs)][None]
        started = time.perf_counter_ns()
        model.run([OUTPUT_NAME], {INPUT_NAME: x})
        times.append((time.perf_counter_ns() - started) / 1e6)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.latency_summary(times).items()}


def preprocessing_time(paths: list[str]) -> dict:
    times = []
    for path in paths:
        with open(path, "rb") as file:
            data = file.read()
        started = time.perf_counter_ns()
        preprocess.preprocess(data)
        times.append((time.perf_counter_ns() - started) / 1e6)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.latency_summary(times).items()}


def write_predictions(records: list[dataset.FrameRecord], probabilities: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([*FRAME_COLUMNS, *probabilities])
        for i, record in enumerate(records):
            frame = [getattr(record, column) for column in FRAME_COLUMNS]
            writer.writerow([*frame, *(f"{probabilities[c][i]:.6f}" for c in probabilities)])


def criterion(labels: np.ndarray, probabilities: dict[str, np.ndarray]) -> dict:
    """Model selection checks (R-010) and the INT8 vs FP32 drop of the edge model.

    The cloud model is worth calling if it misses fewer threats than the edge model and if
    sending the least confident 20 % of frames to it improves both F1 and the miss rate.
    """
    edge, cloud = probabilities["p_edge_fp32"], probabilities["p_cloud"]
    edge_m, cloud_m = metrics.binary_metrics(labels, edge), metrics.binary_metrics(labels, cloud)
    escalation = []
    for share in ESCALATION_SHARES:
        m = metrics.binary_metrics(labels, metrics.escalate_uncertain(edge, cloud, share))
        escalation.append({"share": share, "f1": round(m["f1"], 4), "miss_rate": round(m["miss_rate"], 4),
                           "fpr": round(m["fpr"], 4), "accuracy": round(m["accuracy"], 4)})
    at_20 = next(e for e in escalation if e["share"] == 0.2)
    report = {
        "cloud_f1_minus_edge_f1": round(cloud_m["f1"] - edge_m["f1"], 4),
        "cloud_miss_rate_minus_edge": round(cloud_m["miss_rate"] - edge_m["miss_rate"], 4),
        "cloud_fewer_misses": bool(cloud_m["miss_rate"] < edge_m["miss_rate"]),
        "escalation_of_least_confident": escalation,
        "escalation_20pc_improves_edge": bool(at_20["f1"] > edge_m["f1"] and at_20["miss_rate"] < edge_m["miss_rate"]),
    }
    if "p_edge_int8" in probabilities:
        int8_drop = edge_m["f1"] - metrics.binary_metrics(labels, probabilities["p_edge_int8"])["f1"]
        report.update(edge_int8_f1_drop_vs_fp32=round(int8_drop, 4), int8_drop_within_2pp=bool(int8_drop <= 0.02))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data", type=Path, default=prepare.DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=prepare.DEFAULT_MANIFEST)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--limit", type=int, help="only the first N frames of each split (smoke test)")
    args = parser.parse_args(argv)

    records = dataset.read_manifest(args.manifest)
    files = {column: args.models / spec["file"] for column, spec in MODELS.items()}
    sessions = {column: session(path, threads=0) for column, path in files.items()}

    report = {"threshold": 0.5, "splits": {}, "criterion_val": None, "criterion_test": None}
    for split in ("val", "test"):
        subset = [r for r in records if r.split == split][:args.limit]
        probabilities = predict(subset, args.data, sessions, args.workers)
        write_predictions(subset, probabilities, args.results / f"predictions_{split}.csv")
        labels = np.array([r.label for r in subset])
        report["splits"][split] = {column: metrics.binary_metrics(labels, p) for column, p in probabilities.items()}
        report[f"criterion_{split}"] = criterion(labels, probabilities)

    test = [r for r in records if r.split == "test"]
    sample_paths = [str(args.data / r.image_path) for r in test[:64]]
    inputs = np.stack([preprocess.load_for_model(p) for p in sample_paths])
    report["preprocess_ms"] = preprocessing_time([str(args.data / r.image_path) for r in test[:300]])
    report["latency_cpu_batch1"] = {
        column: {f"threads_{t}": benchmark(session(path, t), inputs, args.warmup, args.runs) for t in (1, 4)}
        for column, path in files.items()}

    model_entries = {column: {**spec, "bytes": files[column].stat().st_size,
                              "sha256": runinfo.sha256_file(files[column])} for column, spec in MODELS.items()}
    report["models"] = model_entries
    runinfo.write_json(args.results / "metrics.json", report)
    runinfo.write_run_info(args.results / "run-info.json", step="evaluate", manifest_sha256=runinfo.sha256_file(
        args.manifest), warmup=args.warmup, runs=args.runs, limit=args.limit,
        note="latency measured on this machine's CPU")
    runinfo.write_json(args.models / "manifest.json", {
        "input": {"name": INPUT_NAME, "shape": ["N", 3, preprocess.INPUT_SIZE, preprocess.INPUT_SIZE],
                  "dtype": "float32", "preprocessing": "docs/decisions.md R-008, ml/dfire/preprocess.py"},
        "output": {"name": OUTPUT_NAME, "shape": ["N", 1], "dtype": "float32", "meaning": "probability of fire or smoke"},
        "models": model_entries, "git": runinfo.git_state()})

    for split in ("val", "test"):
        print(f"\n{split}:")
        for column, m in report["splits"][split].items():
            print(f"  {column:12s} acc {m['accuracy']:.4f}  prec {m['precision']:.4f}  rec {m['recall']:.4f}  "
                  f"f1 {m['f1']:.4f}  miss {m['miss_rate']:.4f}  fpr {m['fpr']:.4f}  auc {m['roc_auc']:.4f}")
        print(f"  criterion: {report[f'criterion_{split}']}")


if __name__ == "__main__":
    main()
