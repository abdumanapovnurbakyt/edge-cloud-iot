"""D-Fire layout, the train/val/test split (decision R-007) and the frame manifest.

Expected layout under the data root (the official archive plus the official split lists)::

    train/images/*.jpg   train/labels/*.txt
    test/images/*.jpg    test/labels/*.txt
    official-split/dfire_train.txt   official-split/dfire_test.txt
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import read_label_file

OFFICIAL_LISTS = {"train": "dfire_train.txt", "test": "dfire_test.txt"}
SPLITS = ("train", "val", "test")
VAL_FRACTION = 0.1
SPLIT_SEED = 42


@dataclass(frozen=True)
class FrameRecord:
    """One frame of the manifest; ``split`` is the split used in this project."""

    name: str
    split: str
    official_split: str
    label: int
    n_smoke: int
    n_fire: int
    file_bytes: int
    image_format: str
    width: int
    height: int

    @property
    def image_path(self) -> str:
        return f"{self.official_split}/images/{self.name}"

    @property
    def label_path(self) -> str:
        return f"{self.official_split}/labels/{Path(self.name).stem}.txt"


def read_official_list(root: Path, official_split: str) -> list[str]:
    path = root / "official-split" / OFFICIAL_LISTS[official_split]
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate file names")
    return names


def select_val(names_by_label: dict[int, list[str]], fraction: float = VAL_FRACTION,
               seed: int = SPLIT_SEED) -> set[str]:
    """Stratified random choice: ``round(fraction * n)`` names of every label go to val.

    Names are sorted before shuffling, so the result depends only on the names, the
    fraction and the seed.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for label in sorted(names_by_label):
        names = sorted(names_by_label[label])
        k = int(np.floor(fraction * len(names) + 0.5))
        chosen.update(names[i] for i in rng.permutation(len(names))[:k])
    return chosen


def scan(root: Path, val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> list[FrameRecord]:
    """Reads labels and image headers and assigns every frame to train, val or test."""
    official = {split: read_official_list(root, split) for split in OFFICIAL_LISTS}
    overlap = set(official["train"]) & set(official["test"])
    if overlap:
        raise ValueError(f"{len(overlap)} frames are in both official lists")

    scanned = []
    for official_split, names in official.items():
        folder = {p.name for p in (root / official_split / "images").iterdir()}
        if folder != set(names):
            raise ValueError(f"{official_split}: images folder and official list differ "
                             f"({len(folder - set(names))} extra, {len(set(names) - folder)} missing)")
        for name in sorted(names):
            frame = read_label_file(root / official_split / "labels" / f"{Path(name).stem}.txt")
            image_path = root / official_split / "images" / name
            with Image.open(image_path) as image:
                image_format, (width, height) = image.format, image.size
            scanned.append((name, official_split, frame, image_path.stat().st_size, image_format, width, height))

    train_by_label: dict[int, list[str]] = {}
    for name, official_split, frame, *_ in scanned:
        if official_split == "train":
            train_by_label.setdefault(frame.label, []).append(name)
    val = select_val(train_by_label, val_fraction, seed)

    return [
        FrameRecord(name=name, split="val" if name in val else official_split, official_split=official_split,
                    label=frame.label, n_smoke=frame.n_smoke, n_fire=frame.n_fire, file_bytes=size,
                    image_format=image_format, width=width, height=height)
        for name, official_split, frame, size, image_format, width, height in scanned
    ]


def write_manifest(records: list[FrameRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(FrameRecord)], lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def read_manifest(path: Path) -> list[FrameRecord]:
    types = {f.name: f.type for f in fields(FrameRecord)}
    with path.open(encoding="utf-8", newline="") as file:
        return [
            FrameRecord(**{k: int(v) if types[k] in ("int", int) else v for k, v in row.items()})
            for row in csv.DictReader(file)
        ]


def summarize(records: list[FrameRecord]) -> dict[str, dict[str, float]]:
    summary = {}
    for split in SPLITS:
        subset = [r for r in records if r.split == split]
        positives = sum(r.label for r in subset)
        summary[split] = {"frames": len(subset), "positives": positives,
                          "positive_share": round(positives / len(subset), 4) if subset else 0.0}
    return summary
