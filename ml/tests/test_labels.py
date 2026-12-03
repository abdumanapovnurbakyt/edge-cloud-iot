import pytest

from dfire.labels import FrameLabel, parse_yolo


def test_empty_text_means_no_threat():
    assert parse_yolo("") == FrameLabel(n_smoke=0, n_fire=0)
    assert parse_yolo("\n  \n").label == 0


def test_counts_smoke_and_fire_boxes():
    text = "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.05 0.05\n1 0.9 0.9 0.1 0.1\n"
    frame = parse_yolo(text)
    assert frame == FrameLabel(n_smoke=1, n_fire=2)
    assert frame.label == 1


@pytest.mark.parametrize("text", ["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2 0.2"])
def test_single_smoke_or_fire_box_is_a_threat(text):
    assert parse_yolo(text).label == 1


def test_wrong_number_of_fields_is_rejected():
    with pytest.raises(ValueError, match="expected 5 fields"):
        parse_yolo("0 0.5 0.5 0.2")


def test_unknown_class_is_rejected():
    with pytest.raises(ValueError, match="unknown class id 2"):
        parse_yolo("2 0.5 0.5 0.2 0.2")


def test_non_numeric_value_is_rejected():
    with pytest.raises(ValueError, match="f.txt:1"):
        parse_yolo("0 0.5 x 0.2 0.2", source="f.txt")
