"""Where the athlete's form faces: the session-bound forward direction.

Read from the planted ready stance before M01, or from M01's opening window when that
stance is too short. When M01 was left out, the ready stance before the first movement
found is read instead, if the detector saw one (AD-097). Direction rules measure against
it; without any ready stance there is none and they stay silent. Its quality settings come from ``config/scoring/engineering/
athlete_direction_reference_v1.yaml``. Moved unchanged from the retired v3 rule layer
(AD-077), which kept these settings inside its own profile.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.frame_windows import radius_at_rate
from src.poomsae_scoring.contracts import ScoringContractError, validate_movement_timeline, validate_poomsae_spec
from src.poomsae_scoring.pose_geometry import measure_athlete_forward_vector, measure_ready_forward_vector, planted_ready_frames
from src.poomsae_scoring.wholebody_diagnostics import _pose_arrays

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "scoring" / "engineering" / "athlete_direction_reference_v1.yaml"
CONFIG_KEYS = {
    "schema_version", "config_id", "version", "min_used_cameras", "max_reprojection_error_px",
    "min_group_valid_ratio", "anchor_window_radius_frames", "min_valid_samples", "foot_still_leg_ratio",
}


def load_direction_reference_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return validate_direction_reference_config(yaml.safe_load(stream))


def validate_direction_reference_config(payload: Any) -> dict[str, Any]:
    _exact_keys(payload, CONFIG_KEYS, "direction reference config")
    if payload["schema_version"] != 1:
        raise ScoringContractError("direction reference config schema must be 1")
    integers = {"min_used_cameras": 2, "anchor_window_radius_frames": 0, "min_valid_samples": 1}
    for key, minimum in integers.items():
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ScoringContractError(f"direction reference {key} must be an integer >= {minimum}")
    for key in ("max_reprojection_error_px", "foot_still_leg_ratio", "min_group_valid_ratio"):
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ScoringContractError(f"direction reference {key} must be a positive number")
    if payload["min_group_valid_ratio"] > 1:
        raise ScoringContractError("direction reference min_group_valid_ratio must be at most 1")
    return dict(payload)


def validate_athlete_local_direction_reference(
    payload: dict[str, Any] | None,
    *,
    expected_session_id: str | None = None,
    expected_pose_sha256: str | None = None,
) -> dict[str, Any] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ScoringContractError("athlete-local direction reference must be a mapping")
    expected = {
        "schema_version",
        "session_id",
        "reference_pose_sha256",
        "gravity_up_vector",
        "initial_forward_vector",
        "basis_source",
        "provenance",
        "quality_status",
    }
    _exact_keys(payload, expected, "athlete-local direction reference")
    if payload["schema_version"] != 1:
        raise ScoringContractError("athlete-local direction reference schema must be 1")
    if expected_session_id is not None and payload["session_id"] != expected_session_id:
        raise ScoringContractError("athlete-local direction session binding mismatch")
    if expected_pose_sha256 is not None and payload["reference_pose_sha256"] != expected_pose_sha256:
        raise ScoringContractError("athlete-local direction pose binding mismatch")
    if payload["basis_source"] not in {"manually_declared_session_bound", "derived_session_bound"}:
        raise ScoringContractError("athlete-local direction basis_source is invalid")
    if payload["quality_status"] != "validated_diagnostic_reference":
        raise ScoringContractError("athlete-local direction quality must be validated_diagnostic_reference")
    up = _unit_vector(payload["gravity_up_vector"], "gravity_up_vector")
    forward_raw = np.asarray(payload["initial_forward_vector"], dtype=float)
    if forward_raw.shape != (3,) or not np.all(np.isfinite(forward_raw)):
        raise ScoringContractError("initial_forward_vector must be a finite 3-vector")
    forward_horizontal = forward_raw - np.dot(forward_raw, up) * up
    if np.linalg.norm(forward_horizontal) <= 1e-8:
        raise ScoringContractError("initial_forward_vector is degenerate after horizontal projection")
    forward = forward_horizontal / np.linalg.norm(forward_horizontal)
    left = np.cross(up, forward)
    if np.linalg.norm(left) <= 1e-8:
        raise ScoringContractError("athlete-local basis is degenerate")
    left /= np.linalg.norm(left)
    if abs(float(np.dot(forward, up))) > 1e-6 or abs(float(np.dot(left, up))) > 1e-6 or abs(float(np.dot(left, forward))) > 1e-6:
        raise ScoringContractError("athlete-local basis is not orthogonal and horizontal")
    return {
        **deepcopy(payload),
        "gravity_up_vector": up.tolist(),
        "initial_forward_vector": forward.tolist(),
        "initial_backward_vector": (-forward).tolist(),
        "initial_left_vector": left.tolist(),
        "initial_right_vector": (-left).tolist(),
        "handedness": "right_handed_z_up_with_left=cross(up,forward)",
        "production_calibration_claim": False,
    }


DIRECTION_REFERENCE_ANCHOR_MOVEMENT = "M01"


DIRECTION_REFERENCE_ANCHOR_PHASE = "preparation"


WORLD_UP_VECTOR = (0.0, 0.0, 1.0)


READY_REFERENCE_WINDOW_SEC = 2.0


READY_REFERENCE_MIN_SEC = 0.5


def _ready_stance_frames(arrays: dict[str, Any], first_frame: int, fps: float, config: dict[str, Any]) -> np.ndarray:
    return planted_ready_frames(
        arrays, int(first_frame), fps, float(config["foot_still_leg_ratio"]),
        maximum_sec=READY_REFERENCE_WINDOW_SEC, minimum_sec=READY_REFERENCE_MIN_SEC,
    )


def derive_athlete_local_direction_reference(
    pose_payload: dict[str, Any],
    poomsae_spec: dict[str, Any],
    movement_timeline: dict[str, Any],
    config: dict[str, Any],
    *,
    anchor_movement_id: str = DIRECTION_REFERENCE_ANCHOR_MOVEMENT,
    anchor_phase: str = DIRECTION_REFERENCE_ANCHOR_PHASE,
) -> dict[str, Any]:
    """Derive the session-bound athlete-local direction reference from the ready stance.

    The reference is measured, never assumed. It is read from the ready stance before
    the opening movement starts, only while both feet already stand in place, as the
    median heading of the torso, pelvis and foot bisector; by the start frame the torso
    may already be turning. When that stance is too short or poorly observed, the median torso-forward geometry of the
    opening movement's anchor window is used instead. Headings are horizontal. The
    result is a diagnostic reference bound to one session and one pose hash; it is not
    a production calibration and it never claims a world or judging axis.

    Always returns an envelope. When the geometry cannot be measured the envelope
    carries ``status="not_derived"`` with a skip reason and no reference, so
    direction-bound rules stay fail-closed instead of running on invented geometry.
    """
    spec = validate_poomsae_spec(poomsae_spec)
    timeline = validate_movement_timeline(movement_timeline, spec)
    gates = validate_direction_reference_config(config)
    source_binding = timeline["source_binding"]
    envelope: dict[str, Any] = {
        "schema_version": 1,
        "status": "not_derived",
        "reason": None,
        "binding": {
            "session_id": source_binding["session_id"],
            "reference_pose_sha256": source_binding["pose_file_sha256"],
            "movement_timeline_id": timeline["timeline_id"],
        },
        "anchor": {
            "movement_id": anchor_movement_id,
            "phase": anchor_phase,
            "anchor_frame": None,
            "window": None,
            "sample_count": 0,
        },
        "measurement": "median_torso_forward_horizontal",
        "production_calibration_claim": False,
        "reference": None,
    }

    after_left_out = anchor_movement_id == DIRECTION_REFERENCE_ANCHOR_MOVEMENT and timeline["coverage"].get("ready_before_movement_id")
    if after_left_out:
        anchor_movement_id = after_left_out
        envelope["anchor"]["movement_id"] = anchor_movement_id
    segment = next(
        (item for item in timeline["segments"] if item["movement_id"] == anchor_movement_id),
        None,
    )
    if segment is None:
        # Another movement's trunk is twisted by its technique, so it cannot stand in for the ready stance.
        envelope["reason"] = "first_movement_missing_and_no_ready_stance_seen"
        return envelope
    anchors = segment["anchors"]
    if anchor_phase not in anchors:
        envelope["reason"] = "movement_contract_incomplete"
        return envelope

    arrays = _pose_arrays(
        pose_payload,
        timeline,
        {
            "min_used_cameras": gates["min_used_cameras"],
            "max_reprojection_error_px": gates["max_reprojection_error_px"],
            "min_segment_group_valid_ratio": gates["min_group_valid_ratio"],
        },
    )
    anchor_frame = int(anchors[anchor_phase])
    radius = radius_at_rate(int(gates["anchor_window_radius_frames"]), float(timeline["fps"]))
    start = max(int(segment["start_frame"]), anchor_frame - radius)
    end = min(int(segment["end_frame"]), anchor_frame + radius)
    frames = np.arange(start, end + 1, dtype=int)
    envelope["anchor"].update(
        {"anchor_frame": anchor_frame, "window": [int(start), int(end)], "sample_count": int(len(frames))}
    )

    forward = None
    source = f"{anchor_phase} median torso-forward geometry"
    first = int(segment["start_frame"])
    fps = float(timeline["fps"])
    ready_frames = _ready_stance_frames(arrays, first, fps, gates)
    if len(ready_frames):
        ready = measure_ready_forward_vector(arrays, ready_frames, float(gates["min_group_valid_ratio"]))
        if ready is not None:
            forward, offsets = ready
            source = "planted ready stance, median of torso, pelvis and foot headings"
            envelope["measurement"] = "median_of_ready_torso_pelvis_and_foot_headings"
            envelope["anchor"].update({
                "window": [int(ready_frames[0]), int(ready_frames[-1])], "sample_count": int(len(ready_frames)),
                "cue_offsets_deg": offsets,
            })
    if forward is None and after_left_out:
        # Only M01 opens facing forward; this movement's own first frames do not show it.
        envelope["reason"] = "ready_stance_too_short_or_not_seen"
        return envelope
    if forward is None:
        forward = measure_athlete_forward_vector(arrays, frames, int(gates["min_valid_samples"]))
    if forward is None:
        envelope["reason"] = "insufficient_valid_samples"
        return envelope

    up = np.asarray(WORLD_UP_VECTOR, dtype=float)
    horizontal = forward - float(np.dot(forward, up)) * up
    if not np.all(np.isfinite(horizontal)) or float(np.linalg.norm(horizontal)) <= 1e-8:
        envelope["reason"] = "degenerate_body_axis"
        return envelope
    horizontal = horizontal / float(np.linalg.norm(horizontal))

    reference = {
        "schema_version": 1,
        "session_id": source_binding["session_id"],
        "reference_pose_sha256": source_binding["pose_file_sha256"],
        "gravity_up_vector": [float(value) for value in up],
        "initial_forward_vector": [float(value) for value in horizontal],
        "basis_source": "derived_session_bound",
        "provenance": (
            f"derived from {anchor_movement_id} {source}; "
            "session-bound diagnostic reference, not production calibration"
        ),
        "quality_status": "validated_diagnostic_reference",
    }
    validate_athlete_local_direction_reference(
        reference,
        expected_session_id=source_binding["session_id"],
        expected_pose_sha256=source_binding["pose_file_sha256"],
    )
    envelope["status"] = "derived"
    envelope["reference"] = reference
    return envelope


def _unit_vector(value: Any, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) <= 1e-8:
        raise ScoringContractError(f"{label} must be a finite non-degenerate 3-vector")
    return vector / np.linalg.norm(vector)


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ScoringContractError(f"{label} keys must be exactly {sorted(expected)}")
