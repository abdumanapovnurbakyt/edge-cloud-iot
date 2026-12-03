from pathlib import Path

import pytest
from PIL import Image

from dfire import dataset


def make_dfire(root: Path, train: dict[str, str], test: dict[str, str], png: set[str] = frozenset()) -> None:
    """Creates a tiny D-Fire layout; dicts map file name to label file text."""
    for split, frames in (("train", train), ("test", test)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for name, label_text in frames.items():
            image = Image.new("RGB", (32, 24), (10, 20, 30))
            image.save(root / split / "images" / name, format="PNG" if name in png else "JPEG")
            (root / split / "labels" / f"{Path(name).stem}.txt").write_text(label_text)
    (root / "official-split").mkdir()
    (root / "official-split" / "dfire_train.txt").write_text("\n".join(train) + "\n")
    (root / "official-split" / "dfire_test.txt").write_text("\n".join(test) + "\n")


def names(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i:04d}.jpg" for i in range(count)]


def blocks_of(chosen: set[str], block: int) -> dict[tuple[str, int], int]:
    """Counts chosen names per (source, block number); names are numbered from 0."""
    counts: dict[tuple[str, int], int] = {}
    for name in chosen:
        source, number = dataset.frame_key(name)
        counts[source, number // block] = counts.get((source, number // block), 0) + 1
    return counts


def test_frame_key_splits_source_and_number():
    assert dataset.frame_key("AoF06723.jpg") == ("AoF", 6723)
    assert dataset.frame_key("PublicDataset00001.jpg") == ("PublicDataset", 1)
    assert dataset.frame_key("WEB09443.jpg") == ("WEB", 9443)
    with pytest.raises(ValueError, match="unexpected frame name"):
        dataset.frame_key("image.jpg")


def test_select_val_takes_whole_blocks_of_consecutive_frames():
    labels = {name: i % 3 == 0 for i, name in enumerate(names("A", 200))}
    chosen = dataset.select_val(labels, block=10, stratum=4, seed=0)
    assert len(chosen) == 50  # 20 blocks -> 5 strata -> 5 blocks of 10
    assert set(blocks_of(chosen, 10).values()) == {10}


def test_select_val_keeps_the_label_balance_through_strata():
    # Blocks 0-19 have only positive frames, blocks 20-39 only negative ones.
    labels = {name: int(i < 200) for i, name in enumerate(names("A", 400))}
    for seed in range(5):
        chosen = dataset.select_val(labels, block=10, stratum=10, seed=seed)
        assert len(chosen) == 40
        assert sum(labels[n] for n in chosen) == 20


def test_select_val_cuts_blocks_within_each_source():
    labels = {**{n: 1 for n in names("A", 95)}, **{n: 0 for n in names("B", 40)}}
    chosen = dataset.select_val(labels, block=10, stratum=2, seed=3)
    counts = blocks_of(chosen, 10)
    # A: 10 blocks (the last has 5 frames) -> 5 strata; B: 4 blocks -> 2 strata.
    assert sum(1 for source, _ in counts if source == "A") == 5
    assert sum(1 for source, _ in counts if source == "B") == 2
    assert all(n == (5 if key == ("A", 9) else 10) for key, n in counts.items())


def test_select_val_skips_a_source_with_too_few_blocks():
    labels = {n: 1 for n in names("A", 40)}
    assert dataset.select_val(labels, block=10, stratum=10) == set()


def test_select_val_is_deterministic_and_independent_of_input_order():
    labels = {name: i % 7 < 3 for i, name in enumerate(names("A", 500))}
    first = dataset.select_val(labels, block=10, stratum=5, seed=42)
    assert first == dataset.select_val(dict(reversed(list(labels.items()))), block=10, stratum=5, seed=42)
    assert first != dataset.select_val(labels, block=10, stratum=5, seed=7)


def test_select_val_rejects_two_frames_with_one_number():
    with pytest.raises(ValueError, match="share a number"):
        dataset.select_val({"A1.jpg": 1, "A01.jpg": 0}, block=1, stratum=2)


def test_val_frames_next_to_train_counts_block_edges():
    def record(name, split):
        return dataset.FrameRecord(name=name, split=split, official_split="test" if split == "test" else "train",
                                   label=0, n_smoke=0, n_fire=0, file_bytes=1, image_format="JPEG", width=1, height=1)
    splits = ["train", "val", "val", "val", "train", "train", "val", "val"]
    records = [record(f"A{i:04d}.jpg", s) for i, s in enumerate(splits)] + [record("A0008.jpg", "test")]
    # A1 and A3 border train, A2 does not; A6 borders A5; A7 is next to a test frame only.
    assert dataset.val_frames_next_to_train(records) == 3


def test_scan_builds_records_and_keeps_test_untouched(tmp_path):
    train = {name: ("1 0.5 0.5 0.1 0.1\n" if i % 2 else "") for i, name in enumerate(names("tr", 40))}
    test = {"te0000.jpg": "0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n", "te0001.jpg": ""}
    make_dfire(tmp_path, train, test, png={"tr0003.jpg"})

    records = dataset.scan(tmp_path, block=5, stratum=4, seed=1)
    by_name = {r.name: r for r in records}

    assert len(records) == 42
    val = sorted(r.name for r in records if r.split == "val")
    assert len(val) == 10  # 8 blocks of 5 -> 2 strata -> 2 blocks
    assert set(blocks_of(set(val), 5).values()) == {5}
    assert {r.split for r in records if r.official_split == "test"} == {"test"}
    assert by_name["te0000.jpg"].n_smoke == 2 and by_name["te0000.jpg"].label == 1
    assert by_name["te0001.jpg"].label == 0
    assert by_name["tr0003.jpg"].image_format == "PNG"
    assert (by_name["tr0001.jpg"].width, by_name["tr0001.jpg"].height) == (32, 24)
    assert by_name["tr0001.jpg"].image_path == "train/images/tr0001.jpg"


def test_scan_rejects_folder_that_differs_from_official_list(tmp_path):
    make_dfire(tmp_path, {"a.jpg": ""}, {"b.jpg": ""})
    (tmp_path / "official-split" / "dfire_train.txt").write_text("a.jpg\nmissing.jpg\n")
    with pytest.raises(ValueError, match="1 missing"):
        dataset.scan(tmp_path)


def test_manifest_round_trip(tmp_path):
    make_dfire(tmp_path / "d", {f: "" for f in names("x", 20)}, {"t.jpg": "1 0.5 0.5 0.1 0.1\n"})
    records = dataset.scan(tmp_path / "d")
    dataset.write_manifest(records, tmp_path / "manifest.csv")
    assert dataset.read_manifest(tmp_path / "manifest.csv") == records
