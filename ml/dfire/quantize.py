"""Static INT8 quantization of the edge model with ONNX Runtime (QDQ format, per-channel weights).

    cd ml
    .venv\\Scripts\\python.exe -m dfire.quantize ../models/edge_mobilenetv3s_fp32.onnx ../models/edge_mobilenetv3s_int8.onnx

Calibration uses frames of the project train split (never val or test), preprocessed exactly
as in the contract (R-008). Activations are uint8, weights int8.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from . import dataset, prepare, preprocess, runinfo
from .export_onnx import INPUT_NAME

METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
           "entropy": CalibrationMethod.Entropy}


def calibration_inputs(manifest: Path, data_root: Path, count: int, seed: int, workers: int) -> tuple[np.ndarray, list[str]]:
    """Randomly chosen train frames (fixed seed), as model inputs of shape (count, 3, 224, 224)."""
    train = sorted(r.name for r in dataset.read_manifest(manifest) if r.split == "train")
    by_name = {r.name: r for r in dataset.read_manifest(manifest)}
    chosen = sorted(np.random.default_rng(seed).choice(train, size=count, replace=False).tolist())
    paths = [str(data_root / by_name[name].image_path) for name in chosen]
    with Pool(workers) as pool:
        inputs = np.stack(pool.map(preprocess.load_for_model, paths, chunksize=8))
    return inputs, chosen


class ArrayReader(CalibrationDataReader):
    def __init__(self, inputs: np.ndarray, batch_size: int = 16) -> None:
        self._batches = iter([inputs[i:i + batch_size] for i in range(0, len(inputs), batch_size)])

    def get_next(self) -> dict | None:
        batch = next(self._batches, None)
        return None if batch is None else {INPUT_NAME: batch}


DEFAULTS = {"quant_format": QuantFormat.QDQ, "per_channel": True, "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QInt8}


def quantize(fp32: Path, int8: Path, inputs: np.ndarray, method: str = "minmax", **overrides) -> None:
    """Static quantization with ``DEFAULTS``; ``overrides`` go to ``quantize_static`` (see dfire.quantize_study)."""
    int8.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32), str(prepared))
        quantize_static(str(prepared), str(int8), ArrayReader(inputs),
                        **{**DEFAULTS, "calibrate_method": METHODS[method], **overrides})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("int8", type=Path)
    parser.add_argument("--method", choices=sorted(METHODS), default="minmax")
    parser.add_argument("--count", type=int, default=512, help="number of calibration frames")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=prepare.DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=prepare.DEFAULT_MANIFEST)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)

    inputs, names = calibration_inputs(args.manifest, args.data, args.count, args.seed, args.workers)
    quantize(args.fp32, args.int8, inputs, args.method)
    info = {"fp32": str(args.fp32), "int8": str(args.int8), "method": args.method, "format": "QDQ",
            "per_channel": True, "activations": "uint8", "weights": "int8", "calibration_frames": len(names),
            "calibration_seed": args.seed, "bytes": args.int8.stat().st_size}
    runinfo.write_run_info(runinfo.REPO_ROOT / "ml" / "runs" / f"{args.int8.stem}.quantize.json",
                           step="quantize", calibration_names=names, **info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
