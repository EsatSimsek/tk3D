"""A pulled-back wrist behind the trunk is a guess of the model, so its exact place is withheld."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_structures import COCO_BODY_JOINTS
from src.poomsae_scoring.pose_geometry import KNUCKLE, covered_hand_views
from src.poomsae_scoring.technique_rules import load_technique_rules
from tests.ideal_athlete import ARM, OTHER, SIGN, Ideal

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = load_technique_rules(ROOT / "config/scoring/technique_rules/taegeuk_1_technique_rules_v1.yaml")
WRIST_RULES = {"AM-06", "MA-08", "EM-06", "JR-08"}
REASON = "pulled_wrist_is_behind_the_trunk"


TRUNK_M = 0.53


def _standing(knuckle: tuple[float, float, float] | None = (-0.24, 0.05, 1.05)) -> np.ndarray:
    """Facing +y, right side towards +x, the left fist beside the waist."""
    points = np.full((1, 133, 3), np.nan)
    for name, place in {"left_hip": (-0.12, 0.0, 0.92), "right_hip": (0.12, 0.0, 0.92), "left_wrist": (-0.24, 0.0, 1.05)}.items():
        points[0, COCO_BODY_JOINTS[name]] = place
    if knuckle is not None:
        points[0, KNUCKLE["left"]] = knuckle
    return points


@pytest.mark.parametrize(("camera", "covered"), [
    ((4.0, 0.0, 1.1), 1),    # beyond the trunk
    ((-4.0, 0.0, 1.1), 0),   # on the wrist's own side
    ((-0.24, 4.0, 1.1), 0),  # in front, past the waist
    ((-0.24, 0.0, 6.0), 0),  # overhead
])
def test_the_trunk_covers_a_wrist_only_from_its_far_side(camera: tuple, covered: int) -> None:
    assert covered_hand_views(_standing(), np.array([camera]), 0, "left", TRUNK_M) == covered


def test_a_fist_that_shows_beside_the_trunk_keeps_the_wrist() -> None:
    camera = np.array([[4.0, 0.0, 1.1]])
    assert covered_hand_views(_standing((-0.24, 0.25, 1.05)), camera, 0, "left", TRUNK_M) == 0
    assert covered_hand_views(_standing(None), camera, 0, "left", TRUNK_M) == 1  # an unread fist shows nothing


def test_a_hand_below_the_trunk_or_a_missing_hip() -> None:
    points, camera = _standing((-0.24, 0.05, 0.6)), np.array([[4.0, 0.0, 0.6]])
    points[0, COCO_BODY_JOINTS["left_wrist"], 2] = 0.6
    assert covered_hand_views(points, camera, 0, "left", TRUNK_M) == 0
    points[0, COCO_BODY_JOINTS["left_hip"]] = np.nan
    assert covered_hand_views(points, camera, 0, "left", TRUNK_M) is None


def _cameras(athlete: Ideal, movement: str, direction: float) -> np.ndarray:
    """Two cameras beside the pulled-back wrist: its own side (1) or the other side of the body (-1)."""
    at, side = athlete.segments[movement]["anchors"]["fixation"], OTHER[athlete.active(movement)]
    right, ahead, _ = (axis[0] for axis in athlete.axes(athlete.points, athlete.window(movement)))
    wrist = athlete.points[at, ARM[side][2]]
    outward = SIGN[side] * right * direction
    return np.stack([wrist + 4.0 * outward + 0.3 * ahead, wrist + 4.0 * outward - 0.3 * ahead])


@pytest.mark.parametrize(("movement", "rule"), [("M01", "AM-06"), ("M02", "JR-08")])
def test_a_hidden_wrist_withholds_only_the_pulled_back_place(movement: str, rule: str) -> None:
    athlete = Ideal()
    unknown = athlete.evaluate(CATALOGUE)
    assert unknown[movement, rule]["value"] is not None
    for direction in (1.0, -1.0):
        results = athlete.evaluate(CATALOGUE, cameras=_cameras(athlete, movement, direction))
        changed = {key for key in unknown if json.dumps(unknown[key], sort_keys=True) != json.dumps(results[key], sort_keys=True)}
        assert ((movement, rule) in changed) == (direction < 0)
        by_wrist = {key for key in changed if results[key]["reason"] == REASON}
        assert {name for _, name in by_wrist} <= WRIST_RULES
        assert all(results[key]["state"] == "not_measurable" and results[key]["value"] is None for key in by_wrist)
        assert all(results[key]["reason"] == "toe_may_be_covered_by_the_other_foot" for key in changed - by_wrist)
