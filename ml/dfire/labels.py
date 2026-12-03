"""Frame-level binary labels from D-Fire YOLO annotation files.

Each line of a label file is ``class x_center y_center width height`` with normalized
coordinates. D-Fire uses class 0 for smoke and class 1 for fire. A frame is a threat
(label 1) when it has at least one smoke or fire box; an empty file means no threat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SMOKE = 0
FIRE = 1
CLASS_NAMES = {SMOKE: "smoke", FIRE: "fire"}


@dataclass(frozen=True)
class FrameLabel:
    """Box counts of one frame and the derived binary label."""

    n_smoke: int
    n_fire: int

    @property
    def label(self) -> int:
        return 1 if self.n_smoke + self.n_fire > 0 else 0


def parse_yolo(text: str, source: str = "<text>") -> FrameLabel:
    """Counts smoke and fire boxes in YOLO label text; blank lines are ignored."""
    counts = {SMOKE: 0, FIRE: 0}
    for line_no, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{source}:{line_no}: expected 5 fields, got {len(fields)}")
        try:
            class_id = int(fields[0])
            for value in fields[1:]:
                float(value)
        except ValueError as error:
            raise ValueError(f"{source}:{line_no}: {error}") from None
        if class_id not in counts:
            raise ValueError(f"{source}:{line_no}: unknown class id {class_id}")
        counts[class_id] += 1
    return FrameLabel(n_smoke=counts[SMOKE], n_fire=counts[FIRE])


def read_label_file(path: Path) -> FrameLabel:
    return parse_yolo(path.read_text(encoding="utf-8"), source=str(path))
