from __future__ import annotations

import numpy as np
import pytest

from src.poomsae_scoring.automatic_segmentation import (
    adaptive_motion_threshold,
    compare_segments_to_reference,
    detect_automatic_segments,
)
from src.poomsae_scoring.fixation import prepare_fixation_signals, segmentation_motion_energy, short_gap_frames


def _motion_sequence() -> np.ndarray:
    frame_count = 280
    increments = np.zeros(frame_count, dtype=float)
    # A short pre-performance disturbance followed by three real movements.
    for start, end, displacement in (
        (5, 20, 0.10),
        (100, 125, 0.25),
        (160, 185, 0.20),
        (230, 255, 0.30),
    ):
        increments[start : end + 1] = displacement / (end - start + 1)
    position = np.cumsum(increments)
    points = np.zeros((frame_count, 133, 3), dtype=float)
    points[:, 5:7, 2] = 1.5
    points[:, 11:13, 2] = 0.9
    points[:, 13:15, 2] = 0.5
    points[:, 15:17, 2] = 0.1
    points[:, 5:17:2, 0] = -0.2
    points[:, 6:17:2, 0] = 0.2
    points[:, :17, 0] += position[:, None]
    return points


def _movements(count: int) -> list[dict]:
    return [
        {
            "movement_id": f"M{index + 1:02d}",
            "phases": ["preparation", "execution", "fixation"],
        }
        for index in range(count)
    ]


def test_the_motion_threshold_is_capped_for_continuous_motion() -> None:
    energy = np.linspace(0.05, 1.0, 741)
    threshold = adaptive_motion_threshold(energy)
    assert threshold <= np.percentile(energy, 75)
    assert np.count_nonzero(energy >= threshold) >= 0.25 * energy.size


def test_detector_discards_preperformance_motion_and_builds_ordered_phases() -> None:
    points = _motion_sequence()
    result = detect_automatic_segments(
        points,
        fps=30.0,
        movements=_movements(3),
        quality={"reliability_valid_mask": np.ones(points.shape[:2], dtype=bool),
                 "used_cameras": np.full(points.shape[:2], 2),
                 "reprojection_error": np.zeros(points.shape[:2])},
    )

    assert len(result["candidate_episodes"]) == 4
    assert result["selection"]["selected_candidate_episode_ids"] == [1, 2, 3]
    assert [segment["movement_id"] for segment in result["segments"]] == ["M01", "M02", "M03"]
    assert 100 <= result["segments"][0]["start_frame"] <= 102
    assert result["segments"][-1]["end_frame"] == 279
    for segment in result["segments"]:
        anchors = segment["anchors"]
        # Only observed phases get an anchor (this synthetic pose has no hand strike);
        # those present follow the spec order.
        ordered = [anchors[phase] for phase in ("preparation", "execution", "fixation") if phase in anchors]
        assert ordered == sorted(ordered) and "fixation" in anchors
        assert segment["label_status"] == "automatic_diagnostic"
        assert 0.0 <= segment["confidence"] <= 0.95


def test_segmentation_energy_uses_body17_and_requires_supported_joints() -> None:
    speed = np.zeros((3, 133), dtype=float)
    speed[:, :17] = 1.0
    speed[:, 17:] = 100.0  # face/hand speeds must not enter the BODY-17 energy
    speed[:, 0:5] = 2.0
    speed[1, 0:4] = np.nan  # 13 supported joints remain
    speed[2, 0:5] = np.nan  # 12 supported joints: not enough evidence

    energy = segmentation_motion_energy(speed)

    assert energy[0] == (5 * 2.0 + 12 * 1.0) / 17
    assert energy[1] == (2.0 + 12 * 1.0) / 13
    assert np.isnan(energy[2])


@pytest.mark.parametrize(("fps", "crossed"), [(60.0, 9), (30.0, 4)])
def test_only_a_loss_as_short_as_the_joining_gap_is_crossed(fps: float, crossed: int) -> None:
    """0.15 s, one rule for both: two motion parts this close are one, and a joint lost this long moved on."""
    assert short_gap_frames(fps) == crossed
    frames = int(2 * fps)
    points = np.zeros((frames, 133, 3), dtype=float)
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        points[:, [hip, knee, ankle], 2] = [0.9, 0.5, 0.1]
    points[:, 10, 0] = np.arange(frames) / fps  # only the right wrist moves, 1 m/s

    def quality(lost: int) -> dict[str, np.ndarray]:
        seen = np.ones((frames, 133), dtype=bool)
        seen[20:20 + lost, 10] = False
        return {"reliability_valid_mask": seen, "used_cameras": np.full(seen.shape, 2), "reprojection_error": np.ones(seen.shape)}

    for lost, bridged in ((1, True), (crossed, True), (crossed + 1, False)):
        signals = prepare_fixation_signals(points, fps, quality=quality(lost))
        inside = signals["segmentation_motion_energy"][20:20 + lost]
        assert np.allclose(inside, 1.0 / 17.0) is bridged and np.allclose(inside, 0.0) is not bridged
        # The crossed places are used for this one speed: the hand itself stays unseen.
        assert np.isnan(signals["hand_observations"]["right_hand"]["absolute"][20:20 + lost]).all()
    assert np.isfinite(points).all()
    result = detect_automatic_segments(points, fps=fps, movements=_movements(1), quality=quality(1))
    assert result["parameters"]["merge_gap_frames"] == crossed


def test_detector_fails_closed_without_usable_motion() -> None:
    points = np.full((30, 133, 3), np.nan, dtype=float)

    result = detect_automatic_segments(points, fps=30.0, movements=_movements(1))
    assert result["segments"] == []
    assert result["fixation_candidates"] == []
    assert result["thresholds"]["high_motion_mps"] is None


def test_reference_comparison_reports_frame_and_second_errors() -> None:
    proposed = [
        {
            "movement_id": "M01",
            "start_frame": 12,
            "end_frame": 61,
            "anchors": {"preparation": 12, "execution": 42, "fixation": 55},
        }
    ]
    reference = [
        {
            "movement_id": "M01",
            "start_frame": 10,
            "end_frame": 60,
            "anchors": {"preparation": 10, "execution": 40, "fixation": 50},
        }
    ]

    comparison = compare_segments_to_reference(proposed, reference, fps=50.0)

    assert comparison["summary"]["start_boundary_mae_frames"] == 2.0
    assert comparison["summary"]["end_boundary_mae_frames"] == 1.0
    assert comparison["summary"]["phase_anchor_mae_frames"] == 3.0
    assert comparison["summary"]["phase_anchor_max_error_frames"] == 5
    fixation = comparison["movements"][0]["phases"]["fixation"]
    assert fixation["delta_frames"] == 5
    assert fixation["absolute_error_sec"] == 0.1
    assert comparison["reference_review_status"]["status"] == "unverified"
    assert comparison["accuracy_claim_allowed"] is False
