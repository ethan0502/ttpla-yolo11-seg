import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_ttpla import convert_one, map_label, polygon_to_yolo_bbox


def test_map_label_remap_and_case():
    assert map_label("cable") == 0
    assert map_label("Cable") == 0
    assert map_label("tower_lattice") == 1
    assert map_label("Tower_Tucohy") == 1
    assert map_label("tower_wooden") == 1
    assert map_label("void") is None
    assert map_label("VOID") is None
    assert map_label("something_else") is None


def test_bbox_basic():
    bbox = polygon_to_yolo_bbox([[10, 20], [110, 20], [110, 220], [10, 220]], 200, 400)
    cx, cy, w, h = bbox
    assert abs(cx - 60 / 200) < 1e-6
    assert abs(cy - 120 / 400) < 1e-6
    assert abs(w - 100 / 200) < 1e-6
    assert abs(h - 200 / 400) < 1e-6


def test_bbox_clamps_out_of_bounds_points():
    bbox = polygon_to_yolo_bbox([[-50, -10], [250, 500]], 200, 400)
    cx, cy, w, h = bbox
    assert (cx, cy, w, h) == (0.5, 0.5, 1.0, 1.0)


def test_bbox_rejects_degenerate():
    # sub-pixel width after clamping
    assert polygon_to_yolo_bbox([[10, 0], [10.5, 400]], 200, 400) is None
    # entirely outside the image
    assert polygon_to_yolo_bbox([[-30, -30], [-5, -5]], 200, 400) is None
    assert polygon_to_yolo_bbox([], 200, 400) is None


def _write_json(path, shapes, w=100, h=100):
    path.write_text(json.dumps({
        "shapes": shapes, "imageWidth": w, "imageHeight": h,
        "imagePath": path.stem + ".jpg", "imageData": None,
    }))


def test_convert_one_skips_void_and_counts(tmp_path):
    j = tmp_path / "a.json"
    _write_json(j, [
        {"label": "cable", "points": [[0, 0], [50, 5]]},
        {"label": "Tower_Lattice", "points": [[10, 10], [90, 90]]},
        {"label": "void", "points": [[0, 0], [100, 100]]},
    ])
    out = tmp_path / "a.txt"
    counts = convert_one(j, tmp_path / "a.jpg", out)
    assert counts == {0: 1, 1: 1}
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("1 ")
    # all coords normalized
    for line in lines:
        vals = [float(v) for v in line.split()[1:]]
        assert all(0.0 <= v <= 1.0 for v in vals)


def test_convert_one_background_writes_empty_file(tmp_path):
    j = tmp_path / "b.json"
    _write_json(j, [{"label": "void", "points": [[0, 0], [100, 100]]}])
    out = tmp_path / "b.txt"
    counts = convert_one(j, tmp_path / "b.jpg", out)
    assert not counts
    assert out.exists() and out.read_text() == ""
