"""Post-training INT8 quantization study of the edge model: why INT8 was rejected (R-010).

    cd ml
    .venv\\Scripts\\python.exe -m dfire.quantize_study

The edge FP32 model is quantized with several ONNX Runtime settings, all calibrated on the
same train frames as ``dfire.quantize``, and every variant is compared with FP32 on the whole
val split, preprocessed by the contract (R-008). For the default setting the relative error
of every intermediate tensor shows where the quantization error grows.

Output: ``ml/results/quantization-study.json`` (committed); the variant models are written
to ``ml/runs/quantization-study/`` and stay local.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType
from onnxruntime.quantization.shape_inference import quant_pre_process

from . import dataset, evaluate, metrics, prepare, preprocess, quantize, runinfo
from .export_onnx import INPUT_NAME

DEFAULT_FP32 = runinfo.REPO_ROOT / "models" / "edge_mobilenetv3s_fp32.onnx"
DEFAULT_OUT = runinfo.REPO_ROOT / "ml" / "runs" / "quantization-study"
DEFAULT_REPORT = runinfo.REPO_ROOT / "ml" / "results" / "quantization-study.json"
CONV_AND_GEMM = ["Conv", "Gemm"]


def prepare_graph(fp32: Path, out: Path) -> Path:
    """The graph as ``quantize.quantize`` prepares it: node and tensor names match the INT8 models."""
    prepared = out / "prepared.onnx"
    prepared.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(str(fp32), str(prepared))
    return prepared


def sensitive_convs(prepared: Path) -> list[str]:
    """Names of the first Conv and of all depthwise Convs."""
    convs = [n for n in onnx.load(str(prepared)).graph.node if n.op_type == "Conv"]
    depthwise = [n.name for n in convs if any(a.name == "group" and a.i > 1 for a in n.attribute)]
    return [convs[0].name, *depthwise]


def variants(prepared: Path) -> dict[str, dict]:
    """Settings that differ from ``quantize.DEFAULTS`` (MinMax, per-channel, uint8/int8, all ops)."""
    return {
        "default": {},
        "percentile calibration": {"method": "percentile"},
        "entropy calibration": {"method": "entropy"},
        "per-tensor weights": {"per_channel": False},
        "reduced range": {"reduce_range": True},
        "int8 activations (S8S8)": {"activation_type": QuantType.QInt8},
        "uint8 weights (U8U8)": {"weight_type": QuantType.QUInt8},
        "Conv and Gemm only": {"op_types_to_quantize": CONV_AND_GEMM},
        "Conv and Gemm only, first and depthwise Conv in FP32": {
            "op_types_to_quantize": CONV_AND_GEMM, "nodes_to_exclude": sensitive_convs(prepared)},
    }


def layer_errors(prepared: Path, int8: Path, inputs: np.ndarray) -> list[dict]:
    """Relative L2 error of every tensor computed by both models (Q/DQ nodes are skipped)."""
    def run_all(path: Path) -> dict[str, np.ndarray]:
        model = onnx.load(str(path))
        names = [o for n in model.graph.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear")
                 for o in n.output]
        model.graph.output.extend(onnx.ValueInfoProto(name=o) for o in names)
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        return dict(zip(names, session.run(names, {INPUT_NAME: inputs})))

    reference, quantized = run_all(prepared), run_all(int8)
    ops = {o: n.op_type for n in onnx.load(str(prepared)).graph.node for o in n.output}
    rows = []
    for name, ref in reference.items():
        if name in quantized and ref.ndim > 1:
            a, b = ref.astype(np.float64), quantized[name].astype(np.float64)
            norm = np.linalg.norm(a)
            # An all-zero FP32 tensor (e.g. a ReLU that is off for every frame) has no relative error.
            error = round(float(np.linalg.norm(a - b) / norm), 4) if norm > 1e-9 else None
            rows.append({"op": ops[name], "tensor": name, "shape": list(a.shape[1:]), "relative_error": error})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", type=Path, default=DEFAULT_FP32)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--data", type=Path, default=prepare.DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=prepare.DEFAULT_MANIFEST)
    parser.add_argument("--count", type=int, default=512, help="calibration frames, as in dfire.quantize")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--limit", type=int, help="only the first N val frames (smoke test)")
    args = parser.parse_args(argv)

    prepared = prepare_graph(args.fp32, args.out)
    calibration, names = quantize.calibration_inputs(args.manifest, args.data, args.count, args.seed, args.workers)
    files = {"fp32": args.fp32}
    settings = {}
    for i, (name, overrides) in enumerate(variants(prepared).items()):
        overrides = dict(overrides)
        method = overrides.pop("method", "minmax")
        files[name] = args.out / f"variant{i}.onnx"
        quantize.quantize(args.fp32, files[name], calibration, method, **overrides)
        settings[name] = {"method": method, **{k: [str(x) for x in v] if isinstance(v, list) else str(v)
                                                for k, v in overrides.items()}}

    val = [r for r in dataset.read_manifest(args.manifest) if r.split == "val"][:args.limit]
    labels = np.array([r.label for r in val])
    sessions = {name: evaluate.session(path, threads=0) for name, path in files.items()}
    probabilities = evaluate.predict(val, args.data, sessions, args.workers)
    sample = np.stack([preprocess.load_for_model(str(args.data / r.image_path)) for r in val[:64]])

    reference = metrics.binary_metrics(labels, probabilities["fp32"])
    rows = []
    for name, path in files.items():
        m = metrics.binary_metrics(labels, probabilities[name])
        latency = evaluate.benchmark(evaluate.session(path, 4), sample, warmup=30, runs=300)
        rows.append({"variant": name, "settings": settings.get(name, {}), "bytes": path.stat().st_size,
                     "f1": round(m["f1"], 4), "roc_auc": round(m["roc_auc"], 4), "miss_rate": round(m["miss_rate"], 4),
                     "fpr": round(m["fpr"], 4), "f1_drop_vs_fp32": round(reference["f1"] - m["f1"], 4),
                     "mean_abs_diff_vs_fp32": round(float(np.abs(probabilities[name] - probabilities["fp32"]).mean()), 4),
                     "latency_threads_4_p50_ms": latency["p50_ms"]})
        print(f"{name:52s} f1 {m['f1']:.4f}  auc {m['roc_auc']:.4f}  p50 {latency['p50_ms']:.2f} ms")

    errors = layer_errors(prepared, files["default"], sample[:32])
    runinfo.write_run_info(args.report, step="quantization-study", split="val", frames=len(val), limit=args.limit,
                           calibration_frames=len(names), calibration_seed=args.seed,
                           note="latency on this machine's CPU, batch 1, 4 threads; hybrid P/E cores make it noisy",
                           results=rows, layer_errors_default=errors)


if __name__ == "__main__":
    main()
