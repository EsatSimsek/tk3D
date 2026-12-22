"""A toe hidden by the nearer foot is a guess of the model, so its foot direction is withheld."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.camera_calibration import CalibrationBundle, camera_centres_in_analysis
from src.data_structures import COCO_BODY_JOINTS, COCO_FOOT_JOINTS, CameraCalibration
from src.poomsae_scoring.pose_geometry import covered_toe_views
from src.poomsae_scoring.technique_rules import load_technique_rules
from tests.ideal_athlete import FOOT, Ideal

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = load_technique_rules(ROOT / "config/scoring/technique_rules/taegeuk_1_technique_rules_v1.yaml")
FOOT_M = 0.22
HEADING_RULES = {"AS-02", "AS-03", "AG-02", "AG-03", "HZ-02"}


def _standing(rear_toe_to_front_heel_m: float) -> np.ndarray:
    """Left foot behind, right foot in front along +x, 25 cm nearer to a camera at -y."""
    points = np.full((1, 133, 3), np.nan)
    for side, heel_x, y in (("left", 0.0, 0.0), ("right", FOOT_M + rear_toe_to_front_heel_m, -0.25)):
        points[0, COCO_FOOT_JOINTS[f"{side}_heel"]] = (heel_x, y, 0.03)
        points[0, COCO_FOOT_JOINTS[f"{side}_big_toe"]] = (heel_x + FOOT_M, y, 0.03)
        points[0, COCO_FOOT_JOINTS[f"{side}_small_toe"]] = (heel_x + FOOT_M - 0.03, y, 0.03)
        points[0, COCO_BODY_JOINTS[f"{side}_ankle"]] = (heel_x + 0.04, y, 0.10)
    return points


def _side_camera(points: np.ndarray, side: float) -> np.ndarray:
    """Straight beside the rear toe, 4 m away."""
    return points[0, COCO_FOOT_JOINTS["left_big_toe"]] + np.array([0.0, side * 4.0, 0.0])


def test_only_a_nearer_foot_close_in_the_image_covers_the_toe() -> None:
    close, apart = _standing(0.03), _standing(0.25)
    near, far = _side_camera(close, -1.0), _side_camera(close, 1.0)
    assert covered_toe_views(close, np.stack([near, far]), 0, "left", FOOT_M) == 1
    assert covered_toe_views(close, np.stack([near, near]), 0, "left", FOOT_M) == 2
    assert covered_toe_views(apart, np.stack([near, far]), 0, "left", FOOT_M) == 0
    # The front foot's own toe is on the open side for the near camera.
    assert covered_toe_views(close, near[None], 0, "right", FOOT_M) == 0


def test_a_missing_foot_point_gives_no_answer() -> None:
    points = _standing(0.03)
    points[0, COCO_FOOT_JOINTS["right_heel"]] = np.nan
    assert covered_toe_views(points, _side_camera(points, -1.0)[None], 0, "left", FOOT_M) is None


def _cameras_beside(athlete: Ideal, movement: str) -> tuple[np.ndarray, np.ndarray]:
    """Two cameras on the front foot's side, and two straight ahead, for one movement's end."""
    at, lead = athlete.segments[movement]["anchors"]["fixation"], athlete.lead(movement)
    rear = {"left": "right", "right": "left"}[lead]
    right, ahead, _ = (axis[0] for axis in athlete.axes(athlete.points, athlete.window(movement)))
    toe, heel = athlete.points[at, FOOT[rear][1]], athlete.points[at, FOOT[lead][3]]
    across = heel - toe
    across[2] = 0.0
    across /= np.linalg.norm(across)
    # On the line from the rear toe through the front heel: the front heel hides the toe.
    hidden = np.stack([toe + 4.0 * across, toe + 4.5 * across]) + np.array([0.0, 0.0, 0.05])
    outward = right * (1.0 if rear == "right" else -1.0)
    clear = np.stack([toe + 4.0 * outward + 0.5 * ahead, toe + 4.0 * outward - 0.5 * ahead]) + np.array([0.0, 0.0, 1.0])
    return hidden, clear


def test_a_covered_toe_withholds_only_the_foot_direction() -> None:
    athlete = Ideal()
    hidden, clear = _cameras_beside(athlete, "M02")
    unknown = athlete.evaluate(CATALOGUE)
    seen, covered = athlete.evaluate(CATALOGUE, cameras=clear), athlete.evaluate(CATALOGUE, cameras=hidden)

    def changed(results: dict) -> set[tuple[str, str]]:
        return {key for key in unknown if json.dumps(unknown[key], sort_keys=True) != json.dumps(results[key], sort_keys=True)}

    result = covered["M02", "AS-03"]
    assert unknown["M02", "AS-03"]["state"] == "conforms"
    assert (result["state"], result["reason"], result["value"]) == (
        "not_measurable", "toe_may_be_covered_by_the_other_foot", None)
    assert ("M02", "AS-03") not in changed(seen)
    # Every other rule keeps its result: a foot direction or a pulled-back wrist (its own test) can only be withheld.
    for results in (seen, covered):
        for key in changed(results):
            expected = "toe_may_be_covered_by_the_other_foot" if key[1] in HEADING_RULES else "pulled_wrist_is_behind_the_trunk"
            assert (results[key]["state"], results[key]["reason"]) == ("not_measurable", expected)


def test_the_report_says_whether_the_cameras_were_known() -> None:
    athlete = Ideal()
    _, clear = _cameras_beside(athlete, "M02")
    assert athlete.report(CATALOGUE)["toe_visibility"] == "camera_positions_unknown"
    assert athlete.report(CATALOGUE, cameras=clear)["toe_visibility"] == "checked"


def test_camera_centres_are_given_in_the_coordinates_of_the_pose() -> None:
    # The camera stands at (1, 2, 3) in the source frame; analysis moves it 10 m along x.
    calibration = CameraCalibration(
        camera_id="a", image_size=(1920, 1080), intrinsic_matrix=np.eye(3), distortion_coefficients=np.zeros(5),
        rotation_vector=np.array([0.0, 0.0, np.pi / 2]), translation_vector=np.array([2.0, -1.0, -3.0]),
        projection_matrix=np.zeros((3, 4)),
    )
    move = np.eye(4)
    move[0, 3] = 10.0
    bundle = CalibrationBundle(calibrations={"a": calibration}, metadata={"source_to_analysis": move.tolist()})
    assert camera_centres_in_analysis(bundle) == pytest.approx(np.array([[11.0, 2.0, 3.0]]))
