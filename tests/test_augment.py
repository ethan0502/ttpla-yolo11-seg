import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from augment_tower import flip_label_line, has_tower


def test_flip_label_line_mirrors_cx_only():
    out = flip_label_line("1 0.250000 0.400000 0.100000 0.300000")
    cls, cx, cy, w, h = out.split()
    assert cls == "1"
    assert abs(float(cx) - 0.75) < 1e-6
    assert (cy, w, h) == ("0.400000", "0.100000", "0.300000")


def test_flip_label_line_center_is_fixed_point():
    out = flip_label_line("0 0.500000 0.5 0.9 0.02")
    assert float(out.split()[1]) == 0.5


def test_has_tower(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.9 0.01\n1 0.3 0.4 0.1 0.2\n")
    assert has_tower(p)
    p.write_text("0 0.5 0.5 0.9 0.01\n")
    assert not has_tower(p)
    p.write_text("")
    assert not has_tower(p)
