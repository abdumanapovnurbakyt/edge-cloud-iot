"""Builds the frame manifest and the 224x224 uint8 training cache.

    cd ml
    .venv\\Scripts\\python.exe -m dfire.prepare

The manifest (``ml/splits/manifest.csv``) is committed: it fixes the train/val/test split
and stores labels, box counts, file sizes and image sizes of all frames. The cache
(``data/cache``) is local; it holds images resized by the preprocessing contract and rounded
to uint8, which makes training epochs independent of JPEG decoding speed.
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import dataset, preprocess, runinfo

DEFAULT_DATA = runinfo.REPO_ROOT / "data" / "D-Fire"
DEFAULT_MANIFEST = runinfo.REPO_ROOT / "ml" / "splits" / "manifest.csv"
DEFAULT_CACHE = runinfo.REPO_ROOT / "data" / "cache"


def cache_file(cache_dir: Path, split: str) -> Path:
    return cache_dir / f"{split}_{preprocess.INPUT_SIZE}.npy"


def build_cache(records: list[dataset.FrameRecord], data_root: Path, cache_dir: Path, workers: int) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = preprocess.INPUT_SIZE
    counts = {}
    with Pool(workers) as pool:
        for split in dataset.SPLITS:
            subset = [r for r in records if r.split == split]
            out = np.lib.format.open_memmap(cache_file(cache_dir, split), mode="w+", dtype=np.uint8,
                                            shape=(len(subset), size, size, 3))
            paths = [str(data_root / r.image_path) for r in subset]
            images = pool.imap(preprocess.load_for_cache, paths, chunksize=16)
            for i, image in enumerate(tqdm(images, total=len(paths), desc=split, unit="img")):
                out[i] = image
            out.flush()
            del out
            names = "\n".join(r.name for r in subset) + "\n"
            (cache_dir / f"{split}_names.txt").write_text(names, encoding="utf-8")
            counts[split] = len(subset)
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="D-Fire root folder")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--skip-cache", action="store_true", help="only write the manifest")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    records = dataset.scan(args.data)
    dataset.write_manifest(records, args.manifest)
    summary = dataset.summarize(records)
    next_to_train = dataset.val_frames_next_to_train(records)
    print(f"manifest: {args.manifest} ({len(records)} frames)")
    for split, stats in summary.items():
        print(f"  {split}: {stats['frames']} frames, {stats['positives']} with fire or smoke "
              f"({stats['positive_share']:.1%})")
    print(f"  val frames next to a train frame: {next_to_train}")
    if args.skip_cache:
        return

    counts = build_cache(records, args.data, args.cache, args.workers)
    seconds = round(time.perf_counter() - started, 1)
    runinfo.write_run_info(
        args.cache / "cache-info.json",
        step="prepare", manifest=str(args.manifest), manifest_sha256=runinfo.sha256_file(args.manifest),
        input_size=preprocess.INPUT_SIZE, dtype="uint8",
        note="images resized by the preprocessing contract (R-008) and rounded to uint8; training only",
        split=summary, val_block=dataset.VAL_BLOCK, val_stratum=dataset.VAL_STRATUM,
        split_seed=dataset.SPLIT_SEED, val_frames_next_to_train=next_to_train,
        counts=counts, workers=args.workers, seconds=seconds)
    print(f"cache: {args.cache} in {seconds} s")


if __name__ == "__main__":
    main()
