"""D-Fire layout, the train/val/test split (decisions R-007, R-009) and the frame manifest.

Expected layout under the data root (the official archive plus the official split lists)::

    train/images/*.jpg   train/labels/*.txt
    test/images/*.jpg    test/labels/*.txt
    official-split/dfire_train.txt   official-split/dfire_test.txt
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import read_label_file

OFFICIAL_LISTS = {"train": "dfire_train.txt", "test": "dfire_test.txt"}
SPLITS = ("train", "val", "test")
VAL_BLOCK = 50  # consecutive frames of one source per val block
VAL_STRATUM = 10  # one block of about every 10 goes to val, i.e. about 10 % of train
SPLIT_SEED = 42
NAME_PATTERN = re.compile(r"(?P<source>[A-Za-z_]+?)(?P<number>\d+)\.[A-Za-z]+")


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


def frame_key(name: str) -> tuple[str, int]:
    """Splits a D-Fire file name such as ``AoF06723.jpg`` into its source and frame number."""
    match = NAME_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"unexpected frame name: {name!r}")
    return match["source"], int(match["number"])


def select_val(labels: dict[str, int], block: int = VAL_BLOCK, stratum: int = VAL_STRATUM,
               seed: int = SPLIT_SEED) -> set[str]:
    """Chooses val as whole blocks of consecutive frames, stratified by label share (R-009).

    Neighbouring frames of a source are often near-duplicates (frames of one video), so a
    frame-level random choice would leak them between train and val. Frames of each source
    are ordered by number and cut into blocks of ``block`` frames (the last one may be
    shorter). The blocks are sorted by their share of positive frames and divided into
    ``round(blocks / stratum)`` nearly equal strata; one random block of each stratum goes
    to val. The result depends only on the names, labels, parameters and seed.
    """
    if block < 1 or stratum < 2:
        raise ValueError(f"need block >= 1 and stratum >= 2, got {block} and {stratum}")
    by_source: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for name in labels:
        source, number = frame_key(name)
        by_source[source].append((number, name))

    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for source in sorted(by_source):
        frames = sorted(by_source[source])
        numbers = [number for number, _ in frames]
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"{source}: two frames share a number")
        blocks = [[name for _, name in frames[i:i + block]] for i in range(0, len(frames), block)]
        share = np.array([np.mean([labels[name] for name in b]) for b in blocks])
        order = np.argsort(share, kind="stable")
        strata = int(np.floor(len(blocks) / stratum + 0.5))
        for group in (np.array_split(order, strata) if strata else []):
            chosen.update(blocks[group[rng.integers(len(group))]])
    return chosen


def val_frames_next_to_train(records: list[FrameRecord]) -> int:
    """Counts val frames whose neighbour by number in the same source is a train frame."""
    by_source: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for record in records:
        if record.official_split == "train":
            source, number = frame_key(record.name)
            by_source[source].append((number, record.split))
    count = 0
    for frames in by_source.values():
        splits = [split for _, split in sorted(frames)]
        for i, split in enumerate(splits):
            neighbours = splits[max(i - 1, 0):i] + splits[i + 1:i + 2]
            if split == "val" and "train" in neighbours:
                count += 1
    return count


def scan(root: Path, block: int = VAL_BLOCK, stratum: int = VAL_STRATUM,
         seed: int = SPLIT_SEED) -> list[FrameRecord]:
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

    train_labels = {name: frame.label for name, official_split, frame, *_ in scanned if official_split == "train"}
    val = select_val(train_labels, block, stratum, seed)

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
