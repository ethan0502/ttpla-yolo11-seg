import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from drone_obstacle_avoidance_seg_boxonly import (DANGER, SAFE, WARNING,
                                                  Detection, assess_detection,
                                                  assess_frame, danger_zone)

W, H = 1000.0, 1000.0
ZONE = 1 / 3
RA_D, RA_W = 0.12, 0.04


def det_with(area_ratio: float, center: tuple[float, float]) -> Detection:
    """Square detection with the given area ratio centered at `center`."""
    side = (area_ratio * W * H) ** 0.5
    cx, cy = center
    return Detection(cx - side / 2, cy - side / 2,
                     cx + side / 2, cy + side / 2, 0.9, 0)


CENTER = (500.0, 500.0)   # inside danger zone
EDGE = (50.0, 50.0)       # outside danger zone


def assess(d):
    return assess_detection(d, W, H, ZONE, RA_D, RA_W)[0]


def test_truth_table():
    # (area_ratio, center, expected)
    cases = [
        (0.20, CENTER, DANGER),    # big & centered
        (0.1201, CENTER, DANGER),  # just past danger threshold, in zone
        (0.20, EDGE, WARNING),     # big but off-axis -> warning only
        (0.05, CENTER, WARNING),   # small but centered
        (0.01, CENTER, WARNING),   # tiny but already in danger zone
        (0.05, EDGE, WARNING),     # off-axis but above warning area
        (0.0401, EDGE, WARNING),   # just past warning threshold
        (0.0399, EDGE, SAFE),      # just below warning threshold, off-axis
        (0.01, EDGE, SAFE),        # tiny and off-axis
    ]
    for ra, center, expected in cases:
        assert assess(det_with(ra, center)) == expected, (ra, center)


def test_zone_geometry():
    zx1, zy1, zx2, zy2 = danger_zone(W, H, ZONE)
    assert abs(zx1 - W / 3) < 1e-6 and abs(zx2 - 2 * W / 3) < 1e-6
    assert abs(zy1 - H / 3) < 1e-6 and abs(zy2 - 2 * H / 3) < 1e-6
    # center just outside the zone boundary is not in-zone
    assert assess(det_with(0.01, (zx1 - 1, 500.0))) == SAFE
    assert assess(det_with(0.01, (zx1 + 1, 500.0))) == WARNING


def test_frame_takes_worst():
    dets = [det_with(0.01, EDGE), det_with(0.05, CENTER),
            det_with(0.20, CENTER)]
    assert assess_frame(dets, W, H, ZONE, RA_D, RA_W) == DANGER
    assert assess_frame(dets[:2], W, H, ZONE, RA_D, RA_W) == WARNING
    assert assess_frame(dets[:1], W, H, ZONE, RA_D, RA_W) == SAFE


def test_no_detections_is_safe():
    assert assess_frame([], W, H, ZONE, RA_D, RA_W) == SAFE
