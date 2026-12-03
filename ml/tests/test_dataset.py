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


def test_select_val_is_stratified_and_deterministic():
    by_label = {1: names("pos", 545), 0: names("neg", 455)}
    first = dataset.select_val(by_label, 0.1, seed=42)
    assert first == dataset.select_val(by_label, 0.1, seed=42)
    assert first != dataset.select_val(by_label, 0.1, seed=7)
    assert sum(n.startswith("pos") for n in first) == 55  # round(54.5) -> 55
    assert sum(n.startswith("neg") for n in first) == 46  # round(45.5) -> 46


def test_select_val_does_not_depend_on_input_order():
    by_label = {1: names("pos", 50), 0: names("neg", 50)}
    reversed_order = {label: list(reversed(v)) for label, v in by_label.items()}
    assert dataset.select_val(by_label, 0.2) == dataset.select_val(reversed_order, 0.2)


def test_scan_builds_records_and_keeps_test_untouched(tmp_path):
    train = {name: ("1 0.5 0.5 0.1 0.1\n" if i % 2 else "") for i, name in enumerate(names("tr", 40))}
    test = {"te0000.jpg": "0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n", "te0001.jpg": ""}
    make_dfire(tmp_path, train, test, png={"tr0003.jpg"})

    records = dataset.scan(tmp_path, val_fraction=0.25, seed=1)
    by_name = {r.name: r for r in records}

    assert len(records) == 42
    assert [r.split for r in records].count("val") == 10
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
