"""Exports the best checkpoint of a training run to ONNX FP32 with the sigmoid inside the graph.

    cd ml
    .venv\\Scripts\\python.exe -m dfire.export_onnx runs/<run>/best.pt ../models/edge_mobilenetv3s_fp32.onnx

The graph has input ``input`` (N, 3, 224, 224) float32 and output ``prob`` (N, 1) float32,
with a dynamic batch dimension. The export is checked against PyTorch on random inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from . import models, preprocess

OPSET = 18
INPUT_NAME = "input"
OUTPUT_NAME = "prob"


def load_model(checkpoint: Path) -> tuple[torch.nn.Module, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = models.build_model(state["arch"], pretrained=False)
    model.load_state_dict(state["state_dict"])
    return models.ProbabilityModel(model).eval(), state


def export(checkpoint: Path, out: Path, opset: int = OPSET) -> dict:
    model, state = load_model(checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    size = preprocess.INPUT_SIZE
    batch = torch.export.Dim("batch", min=1, max=1024)
    torch.onnx.export(model, (torch.zeros(2, 3, size, size),), str(out), input_names=[INPUT_NAME],
                      output_names=[OUTPUT_NAME], opset_version=opset, dynamo=True,
                      dynamic_shapes={"x": {0: batch}}, external_data=False,
                      verbose=False)  # the verbose log prints emoji that a cp1251 console cannot encode
    onnx.checker.check_model(str(out))

    inputs = torch.randn(4, 3, size, size, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = model(inputs).numpy()
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    actual = session.run([OUTPUT_NAME], {INPUT_NAME: inputs.numpy()})[0]
    return {"checkpoint": str(checkpoint), "onnx": str(out), "arch": state["arch"], "epoch": state["epoch"],
            "opset": opset, "bytes": out.stat().st_size,
            "max_abs_diff_vs_torch": float(np.abs(actual - expected).max())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--opset", type=int, default=OPSET)
    args = parser.parse_args(argv)
    info = export(args.checkpoint, args.out, args.opset)
    (args.checkpoint.parent / f"export-{args.out.stem}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    if info["max_abs_diff_vs_torch"] > 1e-4:
        raise SystemExit("ONNX output differs from PyTorch by more than 1e-4")


if __name__ == "__main__":
    main()
