"""Fine-tunes a classifier on the cached D-Fire frames and keeps the epoch with the best val ROC-AUC.

    cd ml
    .venv\\Scripts\\python.exe -m dfire.train configs/edge_mobilenetv3s.yaml

Every run writes ``ml/runs/<name>-<timestamp>/``: the config, run info (commit, versions,
GPU, seed), the per-epoch history and the best checkpoint ``best.pt``. Validation during
training uses the uint8 cache; final metrics are computed later from the original files.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS

import argparse
import csv
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from . import dataset, metrics, models, prepare, preprocess, runinfo

DEFAULT_RUNS = runinfo.REPO_ROOT / "ml" / "runs"


class CachedSplit:
    """Frames of one split from the uint8 cache, kept in RAM, in manifest order."""

    def __init__(self, cache_dir: Path, split: str, records: list[dataset.FrameRecord]) -> None:
        subset = [r for r in records if r.split == split]
        names = (cache_dir / f"{split}_names.txt").read_text(encoding="utf-8").split()
        if names != [r.name for r in subset]:
            raise ValueError(f"cache for {split} does not match the manifest; run dfire.prepare again")
        self.images = np.load(prepare.cache_file(cache_dir, split))
        self.labels = np.array([r.label for r in subset], dtype=np.float32)
        if len(self.images) != len(self.labels):
            raise ValueError(f"cache for {split} has {len(self.images)} images, manifest {len(self.labels)}")

    def __len__(self) -> int:
        return len(self.labels)

    def batches(self, batch_size: int, generator: torch.Generator | None = None, limit: int | None = None):
        """Yields (uint8 NHWC images, float labels); shuffled when a generator is given."""
        n = len(self) if limit is None else min(limit, len(self))
        if generator is not None:
            order = torch.randperm(len(self), generator=generator).numpy()[:n]
        else:
            order = np.arange(n)
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            yield torch.from_numpy(self.images[index]), torch.from_numpy(self.labels[index])


class InputPipeline:
    """Moves cached uint8 batches to the GPU, applies augmentation and the normalization of R-008."""

    def __init__(self, device: torch.device, augment: dict | None, seed: int) -> None:
        self.device = device
        self.augment = augment or {}
        self.generator = torch.Generator().manual_seed(seed)
        self.mean = torch.tensor(preprocess.MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(preprocess.STD, device=device).view(1, 3, 1, 1)

    def __call__(self, images: torch.Tensor, train: bool) -> torch.Tensor:
        x = images.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if train and self.augment:
            x = self._augment(x)
        x = (x - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        draws = torch.rand(n, 3, generator=self.generator).to(self.device)
        flip = draws[:, 0] < self.augment.get("hflip", 0.0)
        x = torch.where(flip.view(n, 1, 1, 1), x.flip(-1), x)
        b = self.augment.get("brightness", 0.0)
        x = x * (1.0 - b + 2.0 * b * draws[:, 1]).view(n, 1, 1, 1)
        c = self.augment.get("contrast", 0.0)
        gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean(dim=(1, 2)).view(n, 1, 1, 1)
        x = (x - gray) * (1.0 - c + 2.0 * c * draws[:, 2]).view(n, 1, 1, 1) + gray
        return x.clamp_(0.0, 1.0)


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate factor: linear warm-up to 1, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def predict(model: nn.Module, split: CachedSplit, pipeline: InputPipeline, batch_size: int, amp: bool,
            limit: int | None = None) -> np.ndarray:
    model.eval()
    probabilities = []
    for images, _ in split.batches(batch_size, limit=limit):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(pipeline(images, train=False))
        probabilities.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy())
    return np.concatenate(probabilities)


def bce(labels: np.ndarray, probabilities: np.ndarray) -> float:
    p = np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def train(config: dict, cache_dir: Path, manifest: Path, run_dir: Path, limit: int | None = None) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for training (decision R-006)")
    device = torch.device("cuda")
    seed_everything(config["seed"])
    records = dataset.read_manifest(manifest)
    train_split = CachedSplit(cache_dir, "train", records)
    val_split = CachedSplit(cache_dir, "val", records)

    model = models.build_model(config["arch"], pretrained=config["pretrained"])
    model = model.to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    n_train = len(train_split) if limit is None else min(limit, len(train_split))
    steps_per_epoch = math.ceil(n_train / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    warmup_steps = max(1, steps_per_epoch * config["warmup_epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, warmup_steps, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    loss_fn = nn.BCEWithLogitsLoss()
    pipeline = InputPipeline(device, config.get("augment"), config["seed"] + 1)
    order_generator = torch.Generator().manual_seed(config["seed"])

    history = []
    best = {"val_roc_auc": -1.0}
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        started = time.perf_counter()
        losses = []
        for images, labels in train_split.batches(config["batch_size"], order_generator, limit):
            inputs = pipeline(images, train=True)
            targets = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=config["amp"]):
                logits = model(inputs).squeeze(1)
            loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        train_seconds = time.perf_counter() - started

        probabilities = predict(model, val_split, pipeline, config["eval_batch_size"], config["amp"], limit)
        val_labels = val_split.labels[:len(probabilities)]
        val = metrics.binary_metrics(val_labels, probabilities)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
               "val_loss": round(bce(val_labels, probabilities), 5), "val_roc_auc": round(val["roc_auc"], 5),
               "val_f1": round(val["f1"], 5), "val_accuracy": round(val["accuracy"], 5),
               "val_recall": round(val["recall"], 5), "lr_end": optimizer.param_groups[0]["lr"],
               "train_seconds": round(train_seconds, 1), "epoch_seconds": round(time.perf_counter() - started, 1)}
        history.append(row)
        improved = row["val_roc_auc"] > best["val_roc_auc"]
        if improved:
            best = dict(row)
            torch.save({"arch": config["arch"], "state_dict": model.state_dict(), "epoch": epoch,
                        "val": val, "config": config}, run_dir / "best.pt")
        print(f"epoch {epoch:2d}/{config['epochs']}  loss {row['train_loss']:.4f}  val loss {row['val_loss']:.4f}"
              f"  auc {row['val_roc_auc']:.4f}  f1 {row['val_f1']:.4f}  {row['epoch_seconds']:.0f} s"
              f"{'  *' if improved else ''}", flush=True)
        write_history(history, run_dir / "history.csv")

    return {"best": best, "epochs_run": len(history), "train_frames": n_train,
            "val_frames": len(val_split) if limit is None else min(limit, len(val_split)),
            "steps_per_epoch": steps_per_epoch, "parameters": models.parameter_count(model),
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def write_history(history: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache", type=Path, default=prepare.DEFAULT_CACHE)
    parser.add_argument("--manifest", type=Path, default=prepare.DEFAULT_MANIFEST)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--limit", type=int, help="use only the first N frames of train and val (smoke test)")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs:
        config["epochs"] = args.epochs
    suffix = "-smoke" if args.limit else ""
    run_dir = args.runs / f"{config['name']}-{time.strftime('%Y%m%d-%H%M%S')}{suffix}"
    run_dir.mkdir(parents=True)
    shutil.copyfile(args.config, run_dir / "config.yaml")

    cache_info = (args.cache / "cache-info.json").read_text(encoding="utf-8")
    manifest_hash = runinfo.sha256_file(args.manifest)
    if manifest_hash not in cache_info:
        raise SystemExit("the cache was built from another manifest; run dfire.prepare again")

    git = runinfo.git_state()  # the code the run starts with; later commits must not change it
    started = time.perf_counter()
    summary = train(config, args.cache, args.manifest, run_dir, args.limit)
    summary["seconds"] = round(time.perf_counter() - started, 1)
    runinfo.write_run_info(run_dir / "run-info.json", git=git, step="train", config=config, seed=config["seed"],
                           manifest_sha256=manifest_hash, limit=args.limit, **summary)
    print(f"best epoch {summary['best']['epoch']} (val ROC-AUC {summary['best']['val_roc_auc']:.4f}); "
          f"run: {run_dir}")


if __name__ == "__main__":
    main()
