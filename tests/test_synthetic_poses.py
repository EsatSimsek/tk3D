import numpy as np

from src.biomechanics_3d import angle_deg
from src.coordinate_system import ANALYSIS_COORDINATE_SYSTEM
from tests.synthetic_poses import build_frame, build_leg, build_sequence


def test_scoring_axis_contract_is_right_forward_up():
    assert ANALYSIS_COORDINATE_SYSTEM["axes"] == {"x": "right", "y": "forward", "z": "up"}


def test_build_leg_produces_requested_knee_angle():
    for requested in [180, 150, 130, 90, 45]:
        hip, knee, ankle = build_leg(requested)
        measured = angle_deg(hip, knee, ankle)
        assert abs(measured - requested) < 0.01


def test_straight_leg_ankle_position():
    hip, knee, ankle = build_leg(180)
    np.testing.assert_allclose(ankle, [0.0, 0.0, 0.1], atol=1e-6)


def test_right_angle_leg_ankle_position():
    hip, knee, ankle = build_leg(90)
    np.testing.assert_allclose(ankle, [0.0, -0.4, 0.5], atol=1e-6)


def test_frame_has_correct_shape_and_filled_joints():
    frame = build_frame(130)
    assert frame.shape == (133, 3)
    assert np.all(np.isfinite(frame[[11, 13, 15]]))
    assert np.all(np.isnan(frame[9]))


def test_sequence_shape_and_endpoints():
    seq = build_sequence(180, 90, 60)
    assert seq.shape == (60, 133, 3)
    np.testing.assert_allclose(seq[0, 15], [0.1, 0.0, 0.1], atol=1e-6)
    np.testing.assert_allclose(seq[-1, 15], [0.1, -0.4, 0.5], atol=1e-6)


def test_both_legs_stay_separated_across_angles():
    for angle in [180, 130, 90, 45]:
        frame = build_frame(angle)
        assert abs(frame[15][0] - 0.1) < 1e-6    # left_ankle x stays +0.1
        assert abs(frame[16][0] - (-0.1)) < 1e-6  # right_ankle x stays -0.1
