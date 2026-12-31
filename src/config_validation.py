from __future__ import annotations

import difflib
import math
from typing import Any

# Every section of model_config.yaml with every setting the program reads from it; "" holds the sections themselves.
_MODEL_SETTINGS: dict[str, tuple[str, ...]] = {
    "": ("pose2d", "person_detector", "triangulation", "zed_depth_fusion", "crossview_2d_feedback",
        "global_optimization", "smoothing", "reliability", "calibration_consistency"),
    "pose2d": ("model_name", "backend", "config_path", "checkpoint_path", "device", "input_size", "keypoint_count",
        "score_threshold", "flip_test", "temporal_filter_enabled", "temporal_stabilize_left_right",
        "adapter_checkpoint_path", "allow_unapproved_adapter", "offline_stabilization"),
    "pose2d.offline_stabilization": ("enabled", "window_size", "polynomial_order", "min_outlier_distance_px"),
    "person_detector": ("enabled", "backend", "model_variant", "threshold", "target_confidence_threshold",
        "person_class_id", "bbox_padding", "bbox_stationary_alpha", "bbox_motion_scale_ratio",
        "track_activation_threshold", "minimum_matching_threshold", "lost_track_buffer", "reacquire_after_frames",
        "optimize_for_inference"),
    "triangulation": ("min_views", "min_keypoint_score", "min_triangulation_score", "max_reprojection_error_px",
        "score_error_scale_px", "max_hypotheses"),
    "zed_depth_fusion": ("enabled", "depth_mode", "confidence_threshold", "min_pose_score", "patch_radius_px",
        "min_patch_samples", "min_depth_m", "max_depth_m", "surface_gate_m", "surface_gate_ratio",
        "minimum_offset_samples", "max_centered_residual_m", "baseline_weight", "depth_weight", "max_correction_m",
        "max_median_reprojection_increase_px", "max_camera_reprojection_increase_px",
        "min_depth_residual_improvement_m", "max_final_median_reprojection_ratio",
        "max_final_median_reprojection_increase_px", "max_final_p95_reprojection_ratio",
        "max_final_p95_reprojection_increase_px", "max_final_p95_acceleration_ratio",
        "max_final_p95_acceleration_increase_mps2", "max_final_bone_cv_increase_percent"),
    "crossview_2d_feedback": ("enabled", "min_supporting_views", "min_observation_score", "trigger_error_px",
        "search_radius_px", "max_candidate_error_px", "min_geometric_improvement_px", "max_error_ratio",
        "min_image_score", "min_peak_score_ratio", "max_hypotheses", "max_reprojection_error_px",
        "projected_fallback_for_visualization"),
    "global_optimization": ("enabled", "min_observation_score", "max_gap_frames", "minimum_bone_samples",
        "outer_iterations", "max_solver_evaluations", "reprojection_scale_px", "bone_scale_m",
        "acceleration_scale_mps2", "jerk_scale_mps3", "angle_scale_deg", "anchor_scale_m", "camera_weight_floor",
        "camera_error_scale_px", "camera_weight_update_alpha", "temporal_speed_reference_mps",
        "temporal_weight_floor", "max_median_reprojection_degradation_ratio",
        "max_p95_reprojection_degradation_ratio", "max_median_reprojection_increase_px",
        "max_p95_reprojection_increase_px", "max_p95_acceleration_degradation_ratio",
        "max_p95_acceleration_increase_mps2", "max_p95_correction_m", "weights"),
    "global_optimization.weights": ("reprojection", "bone", "acceleration", "jerk", "joint_limits", "anchor"),
    "smoothing": ("method", "window_size", "polynomial_order", "min_outlier_distance_m"),
    "reliability": ("max_bone_relative_deviation", "max_bone_absolute_deviation_m", "min_temporal_residual_m",
        "max_temporal_acceleration_mps2", "minimum_bone_samples", "min_output_valid_body_ratio"),
    "calibration_consistency": ("min_keypoint_score", "max_abs_signed_epipolar_median_px", "min_correspondences"),
}  # fmt: skip
# Written by programs before 29 December 2026 and read by none; the settings stored with older runs hold it.
_RETIRED_SECTIONS = frozenset({"pose3d_single_view"})


def validate_model_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("model_config must be a mapping")
    _refuse_unknown_settings(config)
    pose = _mapping(config, "pose2d")
    for key in ("model_name", "backend", "config_path", "checkpoint_path"):
        if not pose.get(key):
            raise ValueError(f"pose2d.{key} is required")
    input_size = pose.get("input_size")
    if (
        not isinstance(input_size, list)
        or len(input_size) != 2
        or any(int(value) <= 0 or int(value) % 16 for value in input_size)
    ):
        raise ValueError("pose2d.input_size must contain two positive multiples of 16")
    if int(pose.get("keypoint_count", 0)) != 133:
        raise ValueError("pose2d.keypoint_count must be 133 for COCO-WholeBody")
    adapter_path = pose.get("adapter_checkpoint_path")
    if adapter_path is not None and not str(adapter_path).strip():
        raise ValueError("pose2d.adapter_checkpoint_path must be a non-empty path when provided")
    if "allow_unapproved_adapter" in pose and not isinstance(pose["allow_unapproved_adapter"], bool):
        raise ValueError("pose2d.allow_unapproved_adapter must be boolean")
    threshold = _finite_number(pose.get("score_threshold", 0.30), "pose2d.score_threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("pose2d.score_threshold must be between 0 and 1")
    for option in ("flip_test", "temporal_filter_enabled", "temporal_stabilize_left_right"):
        if option in pose and not isinstance(pose[option], bool):
            raise ValueError(f"pose2d.{option} must be boolean")
    offline = pose.get("offline_stabilization", {})
    if not isinstance(offline, dict):
        raise ValueError("pose2d.offline_stabilization must be a mapping")
    if "enabled" in offline and not isinstance(offline["enabled"], bool):
        raise ValueError("pose2d.offline_stabilization.enabled must be boolean")
    offline_window = int(offline.get("window_size", 9))
    if offline_window < 1 or offline_window % 2 == 0:
        raise ValueError("pose2d.offline_stabilization.window_size must be a positive odd integer")
    offline_order = int(offline.get("polynomial_order", 2))
    if offline_order < 1 or (offline_window > 1 and offline_order >= offline_window):
        raise ValueError("pose2d.offline_stabilization.polynomial_order must be positive and smaller than window_size")
    if (
        _finite_number(
            offline.get("min_outlier_distance_px", 6.0), "pose2d.offline_stabilization.min_outlier_distance_px"
        )
        < 0.0
    ):
        raise ValueError("pose2d.offline_stabilization.min_outlier_distance_px must be non-negative")

    detector = config.get("person_detector", {})
    if not isinstance(detector, dict):
        raise ValueError("person_detector must be a mapping")
    if "enabled" in detector and not isinstance(detector["enabled"], bool):
        raise ValueError("person_detector.enabled must be boolean")
    if detector.get("enabled", False):
        if detector.get("backend", "rfdetr") != "rfdetr":
            raise ValueError("person_detector.backend must be rfdetr")
        if detector.get("model_variant", "small") not in {"nano", "small", "medium", "large"}:
            raise ValueError("person_detector.model_variant must be nano, small, medium, or large")
        for key, default in (
            ("threshold", 0.25),
            ("target_confidence_threshold", 0.65),
            ("track_activation_threshold", 0.25),
            ("minimum_matching_threshold", 0.80),
        ):
            value = _finite_number(detector.get(key, default), f"person_detector.{key}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"person_detector.{key} must be between 0 and 1")
        if not 0.0 <= _finite_number(detector.get("bbox_padding", 0.18), "person_detector.bbox_padding") <= 1.0:
            raise ValueError("person_detector.bbox_padding must be between 0 and 1")
        stationary_alpha = _finite_number(
            detector.get("bbox_stationary_alpha", 0.35), "person_detector.bbox_stationary_alpha"
        )
        if not 0.0 < stationary_alpha <= 1.0:
            raise ValueError("person_detector.bbox_stationary_alpha must be between 0 and 1")
        if (
            _finite_number(detector.get("bbox_motion_scale_ratio", 0.12), "person_detector.bbox_motion_scale_ratio")
            <= 0.0
        ):
            raise ValueError("person_detector.bbox_motion_scale_ratio must be positive")
        for key, default in (("lost_track_buffer", 30), ("reacquire_after_frames", 12)):
            if int(detector.get(key, default)) < 1:
                raise ValueError(f"person_detector.{key} must be positive")
        if "optimize_for_inference" in detector and not isinstance(detector["optimize_for_inference"], bool):
            raise ValueError("person_detector.optimize_for_inference must be boolean")

    triangulation = _mapping(config, "triangulation")
    if int(triangulation.get("min_views", 2)) < 2:
        raise ValueError("triangulation.min_views must be at least 2")
    keypoint_score = _finite_number(triangulation.get("min_keypoint_score", 0.30), "triangulation.min_keypoint_score")
    if not 0.0 <= keypoint_score <= 1.0:
        raise ValueError("triangulation.min_keypoint_score must be between 0 and 1")
    if (
        _finite_number(triangulation.get("max_reprojection_error_px", 25.0), "triangulation.max_reprojection_error_px")
        <= 0.0
    ):
        raise ValueError("triangulation.max_reprojection_error_px must be positive")
    if _finite_number(triangulation.get("score_error_scale_px", 12.0), "triangulation.score_error_scale_px") <= 0.0:
        raise ValueError("triangulation.score_error_scale_px must be positive")
    quality = _finite_number(
        triangulation.get("min_triangulation_score", 0.20), "triangulation.min_triangulation_score"
    )
    if not 0.0 <= quality <= 1.0:
        raise ValueError("triangulation.min_triangulation_score must be between 0 and 1")
    if int(triangulation.get("max_hypotheses", 16)) < 1:
        raise ValueError("triangulation.max_hypotheses must be positive")

    depth_fusion = config.get("zed_depth_fusion", {})
    if not isinstance(depth_fusion, dict):
        raise ValueError("zed_depth_fusion must be a mapping")
    if "enabled" in depth_fusion and not isinstance(depth_fusion["enabled"], bool):
        raise ValueError("zed_depth_fusion.enabled must be boolean")
    if str(depth_fusion.get("depth_mode", "neural")).lower() not in {
        "performance",
        "quality",
        "ultra",
        "neural",
        "neural_plus",
    }:
        raise ValueError("zed_depth_fusion.depth_mode is not supported")
    confidence_threshold = _finite_number(
        depth_fusion.get("confidence_threshold", 50.0), "zed_depth_fusion.confidence_threshold"
    )
    if not 0.0 <= confidence_threshold <= 100.0:
        raise ValueError("zed_depth_fusion.confidence_threshold must be between 0 and 100")
    for key, default in (("min_pose_score", 0.30), ("surface_gate_ratio", 0.10)):
        value = _finite_number(depth_fusion.get(key, default), f"zed_depth_fusion.{key}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"zed_depth_fusion.{key} must be between 0 and 1")
    for key, default in (
        ("patch_radius_px", 4),
        ("min_patch_samples", 4),
        ("minimum_offset_samples", 24),
    ):
        if int(depth_fusion.get(key, default)) < 1:
            raise ValueError(f"zed_depth_fusion.{key} must be positive")
    for key, default in (
        ("min_depth_m", 0.40),
        ("max_depth_m", 10.0),
        ("surface_gate_m", 0.35),
        ("max_centered_residual_m", 0.20),
        ("baseline_weight", 1.0),
        ("depth_weight", 0.35),
        ("max_correction_m", 0.06),
        ("max_median_reprojection_increase_px", 0.75),
        ("max_camera_reprojection_increase_px", 2.0),
        ("min_depth_residual_improvement_m", 0.001),
        ("max_final_median_reprojection_increase_px", 0.25),
        ("max_final_p95_reprojection_increase_px", 0.50),
        ("max_final_p95_acceleration_increase_mps2", 1.0),
        ("max_final_bone_cv_increase_percent", 0.10),
    ):
        if _finite_number(depth_fusion.get(key, default), f"zed_depth_fusion.{key}") <= 0.0:
            raise ValueError(f"zed_depth_fusion.{key} must be positive")
    if _finite_number(depth_fusion.get("max_depth_m", 10.0), "zed_depth_fusion.max_depth_m") <= _finite_number(
        depth_fusion.get("min_depth_m", 0.40), "zed_depth_fusion.min_depth_m"
    ):
        raise ValueError("zed_depth_fusion.max_depth_m must exceed min_depth_m")
    for key, default in (
        ("max_final_median_reprojection_ratio", 1.02),
        ("max_final_p95_reprojection_ratio", 1.03),
        ("max_final_p95_acceleration_ratio", 1.05),
    ):
        if _finite_number(depth_fusion.get(key, default), f"zed_depth_fusion.{key}") < 1.0:
            raise ValueError(f"zed_depth_fusion.{key} must be at least 1")

    feedback = config.get("crossview_2d_feedback", {})
    if not isinstance(feedback, dict):
        raise ValueError("crossview_2d_feedback must be a mapping")
    for option in ("enabled", "projected_fallback_for_visualization"):
        if option in feedback and not isinstance(feedback[option], bool):
            raise ValueError(f"crossview_2d_feedback.{option} must be boolean")
    if int(feedback.get("min_supporting_views", 4)) < 2:
        raise ValueError("crossview_2d_feedback.min_supporting_views must be at least 2")
    if int(feedback.get("max_hypotheses", 16)) < 1:
        raise ValueError("crossview_2d_feedback.max_hypotheses must be positive")
    for key, default in (
        ("trigger_error_px", 24.0),
        ("search_radius_px", 42.0),
        ("max_candidate_error_px", 20.0),
        ("min_geometric_improvement_px", 12.0),
        ("max_reprojection_error_px", 25.0),
    ):
        if _finite_number(feedback.get(key, default), f"crossview_2d_feedback.{key}") <= 0.0:
            raise ValueError(f"crossview_2d_feedback.{key} must be positive")
    for key, default in (
        ("min_observation_score", 0.30),
        ("max_error_ratio", 0.50),
        ("min_image_score", 0.30),
        ("min_peak_score_ratio", 0.08),
    ):
        value = _finite_number(feedback.get(key, default), f"crossview_2d_feedback.{key}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"crossview_2d_feedback.{key} must be between 0 and 1")

    global_optimization = config.get("global_optimization", {})
    if not isinstance(global_optimization, dict):
        raise ValueError("global_optimization must be a mapping")
    if "enabled" in global_optimization and not isinstance(global_optimization["enabled"], bool):
        raise ValueError("global_optimization.enabled must be boolean")
    optimization_score = _finite_number(
        global_optimization.get("min_observation_score", 0.30), "global_optimization.min_observation_score"
    )
    if not 0.0 <= optimization_score <= 1.0:
        raise ValueError("global_optimization.min_observation_score must be between 0 and 1")
    for key, default in (
        ("max_gap_frames", 12),
        ("minimum_bone_samples", 12),
        ("outer_iterations", 3),
        ("max_solver_evaluations", 35),
    ):
        if int(global_optimization.get(key, default)) < 1:
            raise ValueError(f"global_optimization.{key} must be positive")
    for key, default in (
        ("reprojection_scale_px", 8.0),
        ("bone_scale_m", 0.025),
        ("acceleration_scale_mps2", 25.0),
        ("jerk_scale_mps3", 500.0),
        ("angle_scale_deg", 10.0),
        ("anchor_scale_m", 0.15),
        ("camera_error_scale_px", 12.0),
        ("temporal_speed_reference_mps", 4.0),
        ("max_median_reprojection_increase_px", 1.0),
        ("max_p95_reprojection_increase_px", 2.0),
        ("max_p95_acceleration_increase_mps2", 5.0),
        ("max_p95_correction_m", 0.30),
    ):
        if _finite_number(global_optimization.get(key, default), f"global_optimization.{key}") <= 0.0:
            raise ValueError(f"global_optimization.{key} must be positive")
    for key, default in (
        ("camera_weight_floor", 0.20),
        ("camera_weight_update_alpha", 0.50),
        ("temporal_weight_floor", 0.15),
    ):
        value = _finite_number(global_optimization.get(key, default), f"global_optimization.{key}")
        if not 0.0 < value <= 1.0:
            raise ValueError(f"global_optimization.{key} must be greater than 0 and at most 1")
    for key, default in (
        ("max_median_reprojection_degradation_ratio", 1.05),
        ("max_p95_reprojection_degradation_ratio", 1.10),
        ("max_p95_acceleration_degradation_ratio", 1.10),
    ):
        if _finite_number(global_optimization.get(key, default), f"global_optimization.{key}") < 1.0:
            raise ValueError(f"global_optimization.{key} must be at least 1")
    optimization_weights = global_optimization.get("weights", {})
    if not isinstance(optimization_weights, dict):
        raise ValueError("global_optimization.weights must be a mapping")
    for key, default in (
        ("reprojection", 2.0),
        ("bone", 1.0),
        ("acceleration", 0.06),
        ("jerk", 0.01),
        ("joint_limits", 0.50),
        ("anchor", 0.03),
    ):
        if _finite_number(optimization_weights.get(key, default), f"global_optimization.weights.{key}") < 0.0:
            raise ValueError(f"global_optimization.weights.{key} must be non-negative")
    if _finite_number(optimization_weights.get("reprojection", 1.0), "global_optimization.weights.reprojection") <= 0.0:
        raise ValueError("global_optimization.weights.reprojection must be positive")

    smoothing = _mapping(config, "smoothing")
    if smoothing.get("method") not in {"moving_average", "robust_savgol"}:
        raise ValueError("smoothing.method must be moving_average or robust_savgol")
    window = int(smoothing.get("window_size", 5))
    if window < 1 or window % 2 == 0:
        raise ValueError("smoothing.window_size must be a positive odd integer")
    polynomial_order = int(smoothing.get("polynomial_order", 2))
    if polynomial_order < 1 or (window > 1 and polynomial_order >= window):
        raise ValueError("smoothing.polynomial_order must be positive and smaller than window_size")
    if _finite_number(smoothing.get("min_outlier_distance_m", 0.04), "smoothing.min_outlier_distance_m") < 0.0:
        raise ValueError("smoothing.min_outlier_distance_m must be non-negative")

    reliability = config.get("reliability", {})
    if not isinstance(reliability, dict):
        raise ValueError("reliability must be a mapping")
    if (
        _finite_number(reliability.get("max_bone_relative_deviation", 0.25), "reliability.max_bone_relative_deviation")
        <= 0.0
    ):
        raise ValueError("reliability.max_bone_relative_deviation must be positive")
    if (
        _finite_number(
            reliability.get("max_bone_absolute_deviation_m", 0.08), "reliability.max_bone_absolute_deviation_m"
        )
        <= 0.0
    ):
        raise ValueError("reliability.max_bone_absolute_deviation_m must be positive")
    if _finite_number(reliability.get("min_temporal_residual_m", 0.08), "reliability.min_temporal_residual_m") <= 0.0:
        raise ValueError("reliability.min_temporal_residual_m must be positive")
    if (
        _finite_number(
            reliability.get("max_temporal_acceleration_mps2", 70.0), "reliability.max_temporal_acceleration_mps2"
        )
        <= 0.0
    ):
        raise ValueError("reliability.max_temporal_acceleration_mps2 must be positive")
    if int(reliability.get("minimum_bone_samples", 5)) < 1:
        raise ValueError("reliability.minimum_bone_samples must be positive")
    minimum_ratio = _finite_number(
        reliability.get("min_output_valid_body_ratio", 0.90), "reliability.min_output_valid_body_ratio"
    )
    if not 0.0 <= minimum_ratio <= 1.0:
        raise ValueError("reliability.min_output_valid_body_ratio must be between 0 and 1")
    consistency = config.get("calibration_consistency", {})
    if not isinstance(consistency, dict):
        raise ValueError("calibration_consistency must be a mapping")
    score = _finite_number(consistency.get("min_keypoint_score", 0.80), "calibration_consistency.min_keypoint_score")
    if not 0.0 <= score <= 1.0:
        raise ValueError("calibration_consistency.min_keypoint_score must be between 0 and 1")
    if _finite_number(
        consistency.get("max_abs_signed_epipolar_median_px", 3.0), "calibration_consistency.max_abs_signed_epipolar_median_px"
    ) <= 0.0:
        raise ValueError("calibration_consistency.max_abs_signed_epipolar_median_px must be positive")
    if int(consistency.get("min_correspondences", 200)) < 1:
        raise ValueError("calibration_consistency.min_correspondences must be positive")
    return config


def _refuse_unknown_settings(config: dict[str, Any]) -> None:
    """A misspelt setting would be left out silently and the default would be used in its place."""
    found = []
    for section, known in _MODEL_SETTINGS.items():
        values: Any = config
        for part in filter(None, section.split(".")):
            values = values.get(part) if isinstance(values, dict) else None
        if not isinstance(values, dict):  # left out, or refused below for not being a mapping
            continue
        for key in values:
            if key in known or (not section and key in _RETIRED_SECTIONS):
                continue
            near = difflib.get_close_matches(str(key), known, n=1)
            found.append(f"{section}.{key}".lstrip(".") + (f" ({near[0]} mi demek istediniz?)" if near else ""))
    if found:
        raise ValueError(f"model_config.yaml: bilinmeyen ayar: {'; '.join(found)}. Yanlış yazılan ayar kullanılmaz; adını düzeltin ya da silin.")


def validate_calibration_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("calibration_config must be a mapping")
    checker = _mapping(config, "checkerboard")
    pattern = checker.get("pattern_size")
    if not isinstance(pattern, list) or len(pattern) != 2 or any(int(value) < 2 for value in pattern):
        raise ValueError("checkerboard.pattern_size must contain two integers >= 2")
    if _finite_number(checker.get("square_size_m", 0.0), "checkerboard.square_size_m") <= 0.0:
        raise ValueError("checkerboard.square_size_m must be positive")
    if int(checker.get("min_valid_frames", 0)) < 3:
        raise ValueError("checkerboard.min_valid_frames must be at least 3")
    if int(checker.get("frame_stride", 0)) < 1:
        raise ValueError("checkerboard.frame_stride must be positive")
    if int(checker.get("min_common_frames", 3)) < 3:
        raise ValueError("checkerboard.min_common_frames must be at least 3")
    if (
        "sync_tolerance_sec" in checker
        and _finite_number(checker["sync_tolerance_sec"], "checkerboard.sync_tolerance_sec") <= 0.0
    ):
        raise ValueError("checkerboard.sync_tolerance_sec must be positive")
    floor_times = (config.get("extrinsics") or {}).get("floor_board_times_sec") or []
    if not isinstance(floor_times, list):
        raise ValueError("extrinsics.floor_board_times_sec must be a list of times in seconds")
    for value in floor_times:
        _finite_number(value, "extrinsics.floor_board_times_sec")
    calibration = _mapping(config, "calibration")
    if (
        _finite_number(calibration.get("reprojection_error_warn_px", 0.0), "calibration.reprojection_error_warn_px")
        <= 0.0
    ):
        raise ValueError("calibration.reprojection_error_warn_px must be positive")
    return config


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value
