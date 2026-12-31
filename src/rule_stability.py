"""How stable the technique-rule decisions are when the 2D keypoints are re-drawn.

The analysed recording's raw ViTPose 2D keypoints are perturbed with noise whose
size, temporal correlation and spatial correlation are measured from the same
recording, then the 3D pipeline of the analysed run (2D stabilization,
triangulation, ZED depth fusion, BODY-17 optimization, reliability filtering and
smoothing) and the rule chain (automatic segmentation, direction reference,
technique rules) are run again. Every replicate is compared with the unperturbed
replay, which must reproduce the analysed run exactly.

This measures sensitivity to measurement noise of the observed size. It is not
accuracy: a stable decision can still be wrong.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.signal import savgol_coeffs

from src.camera_calibration import load_calibration_bundle
from src.config_validation import validate_model_config
from src.coordinate_system import require_source_to_analysis, transform_points
from src.crossview_pose2d_feedback import build_feedback_plan, feedback_config_from_mapping
from src.data_structures import COCO_WHOLEBODY_KEYPOINTS, CameraCalibration, PersonPose2D
from src.exporter import _json_ready
from src.multiview_pose_optimization import optimization_config_from_mapping, optimize_body_sequence
from src.multiview_sync import align_poses_to_timeline
from src.frame_windows import frames_at_rate
from src.pixel_limits import REFERENCE_ERROR_KEY
from src.pose2d_stabilization import Pose2DStabilizationConfig, stabilize_pose2d_sequence
from src.pose3d_stability import pose3d_stability_metrics
from src.pose_reliability import filter_unreliable_pose
from src.smoothing_3d import smooth_pose_sequence
from src.triangulation import stack_triangulated, triangulate_frame
from src.zed_depth_fusion import (
    DepthFrameCounts,
    DepthSource,
    ZedDepthFusionConfig,
    depth_camera_report,
    depth_fusion_config_from_mapping,
    depth_observation,
    depth_source_available,
    final_depth_fusion_acceptance_gate,
    fuse_zed_depth_sequence,
    iter_svo_depth_frames,
    load_depth_sources,
    missing_depth_source_report,
)

BODY_JOINT_COUNT = 17

# Keypoint groups share one noise size per score band and one temporal model.
GROUPS: dict[str, tuple[int, ...]] = {
    "head": tuple(range(0, 5)),
    "body": tuple(range(5, 17)),
    "feet": tuple(range(17, 23)),
    "face": tuple(range(23, 91)),
    "hands": tuple(range(91, 133)),
}
# Keypoints of one cluster share part of their error (measured as the mean pairwise
# correlation of their residuals). The wrist moves with its hand.
CLUSTERS: dict[str, tuple[int, ...]] = {
    "head": tuple(range(0, 5)),
    "face": tuple(range(23, 91)),
    "left_arm": (5, 7),
    "right_arm": (6, 8),
    "left_hand": (9, *range(91, 112)),
    "right_hand": (10, *range(112, 133)),
    "left_leg": (11, 13, 15),
    "right_leg": (12, 14, 16),
    "left_foot": tuple(range(17, 20)),
    "right_foot": tuple(range(20, 23)),
}
SCORE_BANDS: tuple[float, ...] = (0.0, 0.5, 0.7, 0.85, 1.0000001)
MIN_BAND_SAMPLES = 50
ACF_LAGS = np.arange(1, 61)

STATE_ORDER = (
    "candidate", "deviation", "boundary", "conforms", "measured_only",
    "not_measurable", "not_observable", "not_in_recording",
)


def _group_of() -> np.ndarray:
    group = np.empty(COCO_WHOLEBODY_KEYPOINTS, dtype=object)
    for name, joints in GROUPS.items():
        group[list(joints)] = name
    return group


JOINT_GROUP = _group_of()


# ---------------------------------------------------------------------------
# Inputs


@dataclass(slots=True)
class ReplayContext:
    """Everything the analysed run's 3D stage used after 2D inference."""

    run_root: Path
    session_path: Path
    camera_ids: tuple[str, ...]
    calibrations: dict[str, CameraCalibration]
    source_to_analysis: np.ndarray
    frame_indices: np.ndarray
    timestamps_sec: np.ndarray
    stabilization: Pose2DStabilizationConfig
    min_views: int
    min_keypoint_score: float
    max_reprojection_error_px: float
    score_error_scale_px: float
    max_hypotheses: int
    min_triangulation_score: float
    global_optimization: Any
    depth_fusion: ZedDepthFusionConfig
    crossview_feedback: Any
    reliability: dict[str, Any]
    smoothing: dict[str, Any]
    base_payload: dict[str, Any]
    # Empty for runs made before images were moved to the common instant.
    image_time_errors_sec: dict[str, np.ndarray] = field(default_factory=dict)


def load_replay_context(run_root: str | Path, pose_payload: dict[str, Any]) -> ReplayContext:
    """Read the analysed run's own configuration snapshots."""
    root = Path(run_root).resolve()
    model = validate_model_config(yaml.safe_load((root / "config" / "model_config.yaml").read_text(encoding="utf-8")))
    bundle = load_calibration_bundle(root / "calibration" / "cameras.json")
    session_path = root / "config" / "session.yaml"
    session = yaml.safe_load(session_path.read_text(encoding="utf-8"))
    camera_ids = tuple(str(camera["camera_id"]) for camera in session["cameras"])
    if pose_payload.get("inference_stride", 1) != 1:
        raise ValueError("Only stride-1 runs can be replayed")
    offline = model["pose2d"].get("offline_stabilization", {})
    triangulation = model["triangulation"]
    smoothing = model.get("smoothing", {})
    # The pose file names the windows it was made with; the settings hold those of a 60 fps recording.
    smoothing_window = int(pose_payload.get("smoothing_window", smoothing.get("window_size", 11)))
    configured_window = int(offline.get("window_size", 9))
    stabilizer_window = int((pose_payload.get("pose2d_offline_stabilization") or {}).get("window_size", configured_window))
    optimization = optimization_config_from_mapping(model.get("global_optimization"))
    if stabilizer_window != configured_window:  # runs before AD-099 read every window as plain frames
        optimization = replace(optimization, max_gap_frames=frames_at_rate(
            optimization.max_gap_frames, float(pose_payload["sample_fps"]), minimum=0))
    return ReplayContext(
        run_root=root,
        # Depth source paths in the snapshot are relative to the original session file.
        session_path=_original_session_path(root, session_path),
        camera_ids=camera_ids,
        calibrations={camera_id: bundle.calibrations[camera_id] for camera_id in camera_ids},
        source_to_analysis=require_source_to_analysis(bundle.metadata),
        frame_indices=np.asarray(pose_payload["frame_indices"], dtype=int),
        timestamps_sec=np.asarray(pose_payload["timestamps_sec"], dtype=float),
        stabilization=Pose2DStabilizationConfig(
            enabled=bool(offline.get("enabled", True)),
            window_size=stabilizer_window,
            polynomial_order=int(offline.get("polynomial_order", 2)),
            min_outlier_distance_px=float(offline.get("min_outlier_distance_px", 6.0)),
        ),
        min_views=int(triangulation.get("min_views", 2)),
        min_keypoint_score=float(triangulation.get("min_keypoint_score", 0.30)),
        max_reprojection_error_px=float(triangulation.get("max_reprojection_error_px", 25.0)),
        score_error_scale_px=float(triangulation.get("score_error_scale_px", 12.0)),
        max_hypotheses=int(triangulation.get("max_hypotheses", 16)),
        min_triangulation_score=float(triangulation.get("min_triangulation_score", 0.20)),
        global_optimization=optimization,
        depth_fusion=depth_fusion_config_from_mapping(model.get("zed_depth_fusion")),
        crossview_feedback=feedback_config_from_mapping(model.get("crossview_2d_feedback")),
        reliability=dict(model.get("reliability", {})),
        smoothing={
            "method": str(smoothing.get("method", "robust_savgol")),
            "window_size": smoothing_window,
            "polynomial_order": int(smoothing.get("polynomial_order", 2)),
            "min_outlier_distance_m": float(smoothing.get("min_outlier_distance_m", 0.04)),
        },
        base_payload=pose_payload,
        image_time_errors_sec={
            camera_id: np.asarray(values, dtype=float)
            for camera_id, values in (pose_payload.get("image_time_errors_sec") or {}).items()
        },
    )


def _original_session_path(run_root: Path, snapshot: Path) -> Path:
    manifest = json.loads((run_root / "json" / "run_manifest.json").read_text(encoding="utf-8"))
    argv = manifest.get("invocation", {}).get("argv", [])
    if "--session" in argv:
        original = Path(argv[argv.index("--session") + 1])
        if original.is_file():
            return original
    return snapshot


def load_raw_pose2d(path: str | Path, camera_ids: Iterable[str]) -> tuple[np.ndarray, dict[str, list[PersonPose2D]]]:
    """Read ``vitpose_keypoints_2d_raw_flat.csv`` back into per-camera pose sequences."""
    cameras = tuple(camera_ids)
    entries: dict[tuple[int, str], dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["frame_idx"]), row["camera_id"])
            entry = entries.get(key)
            if entry is None:
                entry = entries[key] = {
                    "person_id": int(row["person_id"]),
                    "xy": np.full((COCO_WHOLEBODY_KEYPOINTS, 2), np.nan),
                    "scores": np.zeros(COCO_WHOLEBODY_KEYPOINTS),
                    "valid": np.zeros(COCO_WHOLEBODY_KEYPOINTS, dtype=bool),
                }
            joint = int(row["joint_idx"])
            entry["xy"][joint] = (_float(row["x"]), _float(row["y"]))
            entry["scores"][joint] = _float(row["score"])
            entry["valid"][joint] = row["valid"] == "True"
    frames = np.asarray(sorted({frame for frame, _ in entries}), dtype=int)
    poses = {
        camera_id: [
            PersonPose2D(
                camera_id=camera_id,
                frame_idx=int(frame),
                keypoints_xy=entries[(int(frame), camera_id)]["xy"],
                scores=entries[(int(frame), camera_id)]["scores"],
                valid_mask=entries[(int(frame), camera_id)]["valid"],
                person_id=entries[(int(frame), camera_id)]["person_id"],
            )
            for frame in frames
        ]
        for camera_id in cameras
    }
    return frames, poses


def _float(value: str) -> float:
    return float(value) if value not in ("", "nan", "None") else float("nan")


# ---------------------------------------------------------------------------
# Depth saved once from the SVO files


class DepthPatchCache:
    """Depth and confidence around every BODY-17 keypoint, saved from one SVO pass.

    Each window is centred on the unperturbed 2D keypoint and reaches ``margin_px``
    beyond the sampling patch, so a perturbed keypoint samples exactly the pixels
    the SVO would have given. A patch outside its window is counted as a miss and
    gives no depth sample.
    """

    def __init__(self, directory: str | Path, mmap: bool = True):
        self.directory = Path(directory)
        meta = json.loads((self.directory / "depth_cache.json").read_text(encoding="utf-8"))
        self.meta = meta
        mode = "r" if mmap else None
        self.depth = np.load(self.directory / "depth.npy", mmap_mode=mode)
        self.confidence = np.load(self.directory / "confidence.npy", mmap_mode=mode)
        self.origin = np.load(self.directory / "origin.npy")
        keys = np.load(self.directory / "keys.npy")
        self.index = {(int(c), int(s), int(j)): row for row, (c, s, j) in enumerate(keys)}
        frames = np.load(self.directory / "frames.npy")
        self.frames = {
            (int(c), int(s)): (int(f), int(p), int(src)) for c, s, f, p, src in frames
        }
        self.counts = {camera: DepthFrameCounts(**value) for camera, value in meta["counts"].items()}
        self.camera_ids = tuple(meta["camera_ids"])
        self.image_sizes = {camera: tuple(size) for camera, size in meta["image_sizes"].items()}
        self.misses = 0

    def extractor(
        self,
        source: DepthSource,
        frame_indices: np.ndarray,
        points_source: np.ndarray,
        accepted: np.ndarray,
        poses_2d_by_frame: dict[int, dict[str, PersonPose2D]],
        calibration: CameraCalibration,
        config: ZedDepthFusionConfig,
        joint_count: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Drop-in for the SVO reader of ``fuse_zed_depth_sequence``."""
        if not depth_source_available(source):
            return [], missing_depth_source_report(source)
        camera = self.camera_ids.index(source.camera_id)
        width, height = self.image_sizes[source.camera_id]
        radius = config.patch_radius_px
        rows: list[dict[str, Any]] = []
        for sample_idx, frame_idx in enumerate(np.asarray(frame_indices, dtype=int)):
            saved = self.frames.get((camera, sample_idx))
            if saved is None:
                continue
            if saved[0] != int(frame_idx):
                raise ValueError("Depth cache was saved for other frames")
            frame = _CachedFrame(sample_idx, *saved)
            pose = poses_2d_by_frame.get(int(frame_idx), {}).get(source.camera_id)
            if pose is None:
                continue
            for joint_idx in range(joint_count):
                if not accepted[sample_idx, joint_idx] or not pose.valid_mask[joint_idx]:
                    continue
                if float(pose.scores[joint_idx]) < config.min_pose_score:
                    continue
                xy = np.asarray(pose.keypoints_xy[joint_idx], dtype=float)
                if not np.all(np.isfinite(xy)):
                    continue
                cx, cy = np.rint(xy).astype(int)
                x0, x1 = max(cx - radius, 0), min(cx + radius + 1, width)
                y0, y1 = max(cy - radius, 0), min(cy + radius + 1, height)
                if x0 >= x1 or y0 >= y1:
                    continue
                row = self.index.get((camera, sample_idx, joint_idx))
                if row is None:
                    self.misses += 1
                    continue
                ox, oy = (int(value) for value in self.origin[row, :2])
                window_h, window_w = int(self.origin[row, 2]), int(self.origin[row, 3])
                if x0 < ox or y0 < oy or x1 > ox + window_w or y1 > oy + window_h:
                    self.misses += 1
                    continue
                observation = depth_observation(
                    source, frame, joint_idx, pose, points_source[sample_idx, joint_idx], calibration, config,
                    depth=np.asarray(self.depth[row, :window_h, :window_w], dtype=np.float32),
                    confidence=np.asarray(self.confidence[row, :window_h, :window_w], dtype=np.float32),
                    pixel_origin=(ox, oy),
                )
                if observation is not None:
                    rows.append(observation)
        return rows, depth_camera_report(source, self.counts[source.camera_id], len(rows))


@dataclass(frozen=True, slots=True)
class _CachedFrame:
    sample_idx: int
    frame_idx: int
    prepared_frame_idx: int
    source_frame_idx: int


def build_depth_patch_cache(
    context: ReplayContext,
    poses_by_camera: dict[str, list[PersonPose2D]],
    directory: str | Path,
    margin_px: int = 24,
) -> Path:
    """Read every SVO once and save the depth around each BODY-17 keypoint."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=False)
    config = context.depth_fusion
    radius = config.patch_radius_px
    half = radius + margin_px
    size = 2 * half + 1
    sources = [source for source in load_depth_sources(context.session_path) if source.camera_id in context.calibrations]
    by_frame = {
        camera_id: {pose.frame_idx: pose for pose in poses} for camera_id, poses in poses_by_camera.items()
    }
    capacity = len(context.frame_indices) * len(sources) * BODY_JOINT_COUNT
    depth_windows = np.lib.format.open_memmap(target / "depth.npy", mode="w+", dtype=np.float32,
                                              shape=(capacity, size, size))
    confidence_windows = np.lib.format.open_memmap(target / "confidence.npy", mode="w+", dtype=np.float32,
                                                   shape=(capacity, size, size))
    keys: list[tuple[int, int, int]] = []
    origins: list[tuple[int, int, int, int]] = []
    frames: list[tuple[int, int, int, int, int]] = []
    counts: dict[str, dict[str, int]] = {}
    image_sizes: dict[str, list[int]] = {}
    for source in sources:
        camera = context.camera_ids.index(source.camera_id)
        frame_counts = DepthFrameCounts()
        for frame in iter_svo_depth_frames(source, context.frame_indices, config, frame_counts):
            height, width = frame.depth.shape
            image_sizes[source.camera_id] = [int(width), int(height)]
            frames.append((camera, frame.sample_idx, frame.frame_idx, frame.prepared_frame_idx, frame.source_frame_idx))
            pose = by_frame[source.camera_id].get(frame.frame_idx)
            if pose is None:
                continue
            for joint_idx in range(BODY_JOINT_COUNT):
                xy = np.asarray(pose.keypoints_xy[joint_idx], dtype=float)
                if not np.all(np.isfinite(xy)):
                    continue
                cx, cy = np.rint(xy).astype(int)
                x0, x1 = max(cx - half, 0), min(cx + half + 1, width)
                y0, y1 = max(cy - half, 0), min(cy + half + 1, height)
                if x0 >= x1 or y0 >= y1:
                    continue
                row = len(keys)
                depth_windows[row] = np.nan
                confidence_windows[row] = np.nan
                depth_windows[row, : y1 - y0, : x1 - x0] = frame.depth[y0:y1, x0:x1]
                confidence_windows[row, : y1 - y0, : x1 - x0] = frame.confidence[y0:y1, x0:x1]
                keys.append((camera, frame.sample_idx, joint_idx))
                origins.append((x0, y0, y1 - y0, x1 - x0))
        counts[source.camera_id] = {
            "requested": frame_counts.requested,
            "retrieved": frame_counts.retrieved,
            "depth_output_frames": frame_counts.depth_output_frames,
        }
    depth_windows.flush()
    confidence_windows.flush()
    del depth_windows, confidence_windows
    np.save(target / "origin.npy", np.asarray(origins, dtype=np.int32).reshape(-1, 4))
    np.save(target / "keys.npy", np.asarray(keys, dtype=np.int32).reshape(-1, 3))
    np.save(target / "frames.npy", np.asarray(frames, dtype=np.int64).reshape(-1, 5))
    (target / "depth_cache.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_root": str(context.run_root),
                "depth_mode": config.depth_mode,
                "patch_radius_px": radius,
                "margin_px": margin_px,
                "camera_ids": list(context.camera_ids),
                "image_sizes": image_sizes,
                "counts": counts,
                "window_count": len(keys),
                "window_capacity": capacity,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


# ---------------------------------------------------------------------------
# Replaying the 3D stage


@dataclass(slots=True)
class ReplayResult:
    payload: dict[str, Any]
    keypoints_3d: np.ndarray
    stabilized_by_camera: dict[str, list[PersonPose2D]]
    triangulated_source_3d: np.ndarray
    diagnostics: dict[str, Any]


def replay_3d(
    context: ReplayContext,
    raw_by_camera: dict[str, list[PersonPose2D]],
    depth_cache: DepthPatchCache | None,
) -> ReplayResult:
    """Run the analysed run's post-inference 3D stage on (possibly perturbed) raw 2D."""
    cameras = context.camera_ids
    stabilized = {camera: stabilize_pose2d_sequence(raw_by_camera[camera], context.stabilization) for camera in cameras}
    if context.image_time_errors_sec:
        stabilized = {
            camera: align_poses_to_timeline(
                stabilized[camera], context.timestamps_sec, context.image_time_errors_sec[camera], context.min_keypoint_score
            )[0]
            for camera in cameras
        }
    frames = context.frame_indices
    poses_by_frame = {
        int(frame): {camera: stabilized[camera][index] for camera in cameras} for index, frame in enumerate(frames)
    }
    triangulated = [
        triangulate_frame(
            frame_idx=int(frame),
            poses_by_camera=poses_by_frame[int(frame)],
            calibrations=context.calibrations,
            min_views=context.min_views,
            min_keypoint_score=context.min_keypoint_score,
            max_reprojection_error_px=context.max_reprojection_error_px,
            max_hypotheses=context.max_hypotheses,
            score_error_scale_px=context.score_error_scale_px,
        )
        for frame in frames
    ]
    arrays = stack_triangulated(triangulated)
    triangulated_source = arrays["keypoints_3d_world"].copy()
    plan = build_feedback_plan(arrays["frame_idx"], poses_by_frame, triangulated_source, context.calibrations,
                               context.crossview_feedback)
    arrays["keypoints_3d_world"] = transform_points(arrays["keypoints_3d_world"], context.source_to_analysis)
    triangulated_analysis = arrays["keypoints_3d_world"].copy()
    accepted = (
        np.isfinite(arrays[REFERENCE_ERROR_KEY])
        & (arrays[REFERENCE_ERROR_KEY] <= context.max_reprojection_error_px)
        & (arrays["triangulation_score"] >= context.min_triangulation_score)
        & (arrays["used_cameras"] >= context.min_views)
    )
    misses_before = depth_cache.misses if depth_cache is not None else 0
    depth = fuse_zed_depth_sequence(
        arrays["keypoints_3d_world"], accepted, arrays["frame_idx"], poses_by_frame, context.calibrations,
        context.source_to_analysis, context.session_path, context.depth_fusion, body_joint_count=BODY_JOINT_COUNT,
        camera_depth_extractor=depth_cache.extractor if depth_cache is not None else None,
    )
    arrays["keypoints_3d_world"] = depth.keypoints_3d_analysis
    analysis_to_source = np.linalg.inv(context.source_to_analysis)
    rgb_reference = None
    if depth.report.get("applied"):
        rgb_reference = optimize_body_sequence(
            triangulated_analysis, accepted, arrays["triangulation_score"], arrays["frame_idx"],
            context.timestamps_sec, poses_by_frame, context.calibrations, analysis_to_source,
            context.global_optimization, used_camera_ids=arrays["used_camera_ids"],
        )
    candidate = optimize_body_sequence(
        arrays["keypoints_3d_world"], accepted, arrays["triangulation_score"], arrays["frame_idx"],
        context.timestamps_sec, poses_by_frame, context.calibrations, analysis_to_source, context.global_optimization,
        used_camera_ids=arrays["used_camera_ids"],
    )
    optimization = candidate
    depth_gate_passed = None
    if rgb_reference is not None:
        gate = final_depth_fusion_acceptance_gate(rgb_reference.report, candidate.report, context.depth_fusion)
        depth.report["final_acceptance_gate"] = gate
        depth.report["final_output_used"] = bool(gate["passed"])
        depth_gate_passed = bool(gate["passed"])
        if not gate["passed"]:
            optimization = rgb_reference
    else:
        depth.report["final_acceptance_gate"] = {
            "passed": False, "fallback_to_rgb_reference": False, "reason": "depth_fusion_not_applied",
        }
        depth.report["final_output_used"] = False
    arrays["keypoints_3d_world"] = optimization.keypoints_3d
    body = min(BODY_JOINT_COUNT, arrays["keypoints_3d_world"].shape[1])
    accepted[:, :body] = optimization.valid_mask[:, :body]
    for name, optimized_error in (
        ("reprojection_error", optimization.body_reprojection_error_px),
        (REFERENCE_ERROR_KEY, optimization.body_reference_error_px),
    ):
        arrays[name][:, :body] = np.where(np.isfinite(optimized_error), optimized_error, arrays[name][:, :body])
    settings = context.reliability
    reliability = filter_unreliable_pose(
        arrays["keypoints_3d_world"], accepted, context.timestamps_sec, confidence=arrays["triangulation_score"],
        max_bone_relative_deviation=float(settings.get("max_bone_relative_deviation", 0.25)),
        max_bone_absolute_deviation_m=float(settings.get("max_bone_absolute_deviation_m", 0.08)),
        min_temporal_residual_m=float(settings.get("min_temporal_residual_m", 0.08)),
        max_temporal_acceleration_mps2=float(settings.get("max_temporal_acceleration_mps2", 70.0)),
        minimum_bone_samples=int(settings.get("minimum_bone_samples", 5)),
    )
    unsmoothed = np.where(reliability.valid_mask[..., None], reliability.keypoints_3d, np.nan)
    smoothing = context.smoothing
    final = smooth_pose_sequence(
        unsmoothed, method=smoothing["method"], window_size=smoothing["window_size"],
        valid_mask=reliability.valid_mask, polynomial_order=smoothing["polynomial_order"],
        min_outlier_distance_m=smoothing["min_outlier_distance_m"],
    )
    if optimization.applied:
        final[:, :body] = unsmoothed[:, :body]
    final = np.where(reliability.valid_mask[..., None], final, np.nan)
    payload = dict(context.base_payload)
    payload.update(_json_ready({
        "global_body17_optimization": optimization.report,
        "zed_depth_fusion": depth.report,
        "keypoints_3d_world": final,
        "triangulation_score": arrays["triangulation_score"],
        "reprojection_error": arrays["reprojection_error"],
        REFERENCE_ERROR_KEY: arrays[REFERENCE_ERROR_KEY],
        "used_cameras": arrays["used_cameras"],
        "reliability_valid_mask": reliability.valid_mask,
        "reliability_rejection_reasons": reliability.rejection_reasons,
        "optimization_provenance": optimization.provenance,
        "reliability_summary": reliability.summary,
        "pose3d_stability": pose3d_stability_metrics(unsmoothed, final),
    }))
    return ReplayResult(
        payload=payload,
        keypoints_3d=final,
        stabilized_by_camera=stabilized,
        triangulated_source_3d=triangulated_source,
        diagnostics={
            "crossview_feedback_target_count": plan.target_count,
            "depth_fusion_applied": bool(depth.report.get("applied")),
            "depth_final_gate_passed": depth_gate_passed,
            "global_optimization_applied": bool(optimization.applied),
            "global_optimization_fallback": bool(optimization.report.get("fallback_used", False)),
            "depth_cache_misses": (depth_cache.misses - misses_before) if depth_cache is not None else None,
            "valid_body_ratio": float(np.mean(np.isfinite(final[:, :body]).all(-1))),
        },
    )


# ---------------------------------------------------------------------------
# Noise model measured from the recording


def estimate_noise_model(
    context: ReplayContext,
    raw_by_camera: dict[str, list[PersonPose2D]],
    clean: ReplayResult,
) -> dict[str, Any]:
    """Measure the 2D error of this recording from its own two-view inconsistency.

    With two views, the triangulation residuals of a point in both images add up to
    about one axis's error variance of one view; calibration error is included,
    which makes the estimate conservative. The error the offline stabilizer removes
    (raw minus stabilized) gives the fast part. Temporal correlation comes from the
    residual series and spatial correlation from residual pairs in one cluster.
    """
    centre_weight = float(savgol_coeffs(context.stabilization.window_size,
                                        context.stabilization.polynomial_order)[context.stabilization.window_size // 2])
    residual: dict[str, np.ndarray] = {}
    fast: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    points = clean.triangulated_source_3d
    finite = np.isfinite(points).all(-1)
    for camera in context.camera_ids:
        raw_xy = np.stack([pose.keypoints_xy for pose in raw_by_camera[camera]])
        stable_xy = np.stack([pose.keypoints_xy for pose in clean.stabilized_by_camera[camera]])
        calibration = context.calibrations[camera]
        projected, _ = cv2.projectPoints(
            np.nan_to_num(points.reshape(-1, 3)), calibration.rotation_vector, calibration.translation_vector,
            calibration.intrinsic_matrix, calibration.distortion_coefficients,
        )
        projected = projected.reshape(points.shape[0], points.shape[1], 2)
        projected[~finite] = np.nan
        residual[camera] = stable_xy - projected
        fast[camera] = raw_xy - stable_xy
        scores[camera] = np.stack([pose.scores for pose in raw_by_camera[camera]])
    first, second = context.camera_ids[:2]
    pair_squared = np.sum(residual[first] ** 2, -1) + np.sum(residual[second] ** 2, -1)
    pair_score = np.minimum(scores[first], scores[second])
    groups: dict[str, Any] = {}
    for name, joints in GROUPS.items():
        index = list(joints)
        fast_squared = np.concatenate([np.sum(fast[camera][:, index] ** 2, -1).ravel() / 2 for camera in context.camera_ids])
        fast_sigma = float(np.sqrt(np.nanmean(fast_squared) / (1.0 - centre_weight)))
        squared = pair_squared[:, index]
        band_scores = pair_score[:, index]
        usable = np.isfinite(squared)
        bands = []
        for low, high in zip(SCORE_BANDS[:-1], SCORE_BANDS[1:], strict=True):
            mask = usable & (band_scores >= low) & (band_scores < high)
            count = int(np.count_nonzero(mask))
            sigma = None
            if count >= MIN_BAND_SAMPLES:
                sigma = float(np.sqrt(max(np.mean(squared[mask]) - centre_weight * fast_sigma**2, 0.0)))
            bands.append({"score_low": low, "score_high": min(high, 1.0), "samples": count, "slow_sigma_px": sigma})
        _fill_bands(bands)
        groups[name] = {
            "fast_sigma_px": fast_sigma,
            "bands": bands,
            "temporal": _fit_temporal(residual, context.camera_ids, index),
            "residual_rms_px": float(np.sqrt(np.mean(squared[usable]))),
            "samples": int(np.count_nonzero(usable)),
        }
    clusters = {name: _cluster_correlation(residual, context.camera_ids, joints) for name, joints in CLUSTERS.items()}
    return {
        "schema_version": 1,
        "method": "two_view_triangulation_residual_and_stabilizer_residual",
        "stabilizer_centre_weight": centre_weight,
        "groups": groups,
        "clusters": clusters,
        "interpretation": (
            "Per-axis 2D error of one view, measured from this recording's own two-view inconsistency "
            "(including calibration error). Not compared with hand-marked points."
        ),
    }


def _fill_bands(bands: list[dict[str, Any]]) -> None:
    """A band with too few samples uses the largest measured sigma at its score or below."""
    measured = [band["slow_sigma_px"] for band in bands if band["slow_sigma_px"] is not None]
    for position, band in enumerate(bands):
        if band["slow_sigma_px"] is not None:
            band["source"] = "measured"
            continue
        lower = [item["slow_sigma_px"] for item in bands[:position] if item.get("source") == "measured"]
        candidates = lower or measured
        band["slow_sigma_px"] = max(candidates) if candidates else None
        band["source"] = "filled_from_lower_score" if lower else "filled_from_group_maximum"


def _fit_temporal(residual: dict[str, np.ndarray], cameras: tuple[str, ...], joints: list[int]) -> dict[str, Any]:
    series = []
    for camera in cameras:
        for joint in joints:
            for axis in range(2):
                values = residual[camera][:, joint, axis]
                if np.count_nonzero(np.isfinite(values)) < 0.8 * values.size:
                    continue
                centred = np.where(np.isfinite(values), values - np.nanmean(values), 0.0)
                energy = float(centred @ centred)
                if energy <= 0.0:
                    continue
                series.append([float(centred[:-lag] @ centred[lag:]) / energy for lag in ACF_LAGS])
    if not series:
        return {"components": [{"weight": 1.0, "tau_frames": 1.0}], "fit_max_error": None, "series": 0}
    acf = np.mean(series, axis=0)

    def residuals(params: np.ndarray) -> np.ndarray:
        weight, tau1, tau2 = params
        return weight * np.exp(-ACF_LAGS / tau1) + (1.0 - weight) * np.exp(-ACF_LAGS / tau2) - acf

    fit = least_squares(residuals, [0.6, 5.0, 40.0], bounds=([0.0, 1.0, 5.0], [1.0, 30.0, 600.0]))
    weight, tau1, tau2 = (float(value) for value in fit.x)
    return {
        "components": [{"weight": weight, "tau_frames": tau1}, {"weight": 1.0 - weight, "tau_frames": tau2}],
        "fit_max_error": float(np.max(np.abs(fit.fun))),
        "series": len(series),
        "acf_lag_1_6_15_30": [float(acf[lag - 1]) for lag in (1, 6, 15, 30)],
    }


def _cluster_correlation(residual: dict[str, np.ndarray], cameras: tuple[str, ...], joints: tuple[int, ...]) -> dict[str, Any]:
    values = []
    for camera in cameras:
        for axis in range(2):
            block = residual[camera][:, list(joints), axis]
            rows = np.isfinite(block).all(1)
            if np.count_nonzero(rows) < 100:
                continue
            matrix = np.corrcoef(block[rows].T)
            values.append(float(np.mean(matrix[np.triu_indices(len(joints), 1)])))
    shared = float(np.clip(np.mean(values), 0.0, 0.95)) if values else 0.0
    return {"joints": list(joints), "shared_fraction": shared, "estimates": len(values)}


def _ar1(rng: np.random.Generator, count: int, tau_frames: float, width: int) -> np.ndarray:
    rho = float(np.exp(-1.0 / max(tau_frames, 1e-6)))
    innovation = np.sqrt(1.0 - rho * rho)
    values = np.empty((count, width))
    values[0] = rng.standard_normal(width)
    shocks = rng.standard_normal((count, width)) * innovation
    for index in range(1, count):
        values[index] = rho * values[index - 1] + shocks[index]
    return values


def _slow_process(rng: np.random.Generator, count: int, temporal: dict[str, Any], width: int) -> np.ndarray:
    total = np.zeros((count, width))
    for component in temporal["components"]:
        if component["weight"] > 0.0:
            total += np.sqrt(component["weight"]) * _ar1(rng, count, component["tau_frames"], width)
    return total


def perturb_raw_pose2d(
    raw_by_camera: dict[str, list[PersonPose2D]],
    model: dict[str, Any],
    rng: np.random.Generator,
    scale: float = 1.0,
) -> dict[str, list[PersonPose2D]]:
    """Copy of the raw 2D sequences with noise drawn from ``model`` added to valid keypoints."""
    output: dict[str, list[PersonPose2D]] = {}
    shared_of = np.zeros(COCO_WHOLEBODY_KEYPOINTS)
    cluster_of = np.full(COCO_WHOLEBODY_KEYPOINTS, -1)
    cluster_names = list(model["clusters"])
    for position, name in enumerate(cluster_names):
        joints = model["clusters"][name]["joints"]
        cluster_of[joints] = position
        shared_of[joints] = model["clusters"][name]["shared_fraction"]
    for camera, poses in raw_by_camera.items():
        count = len(poses)
        scores = np.stack([pose.scores for pose in poses])
        unit = np.zeros((count, COCO_WHOLEBODY_KEYPOINTS, 2))
        for name, joints in GROUPS.items():
            unit[:, list(joints)] = _slow_process(
                rng, count, model["groups"][name]["temporal"], len(joints) * 2,
            ).reshape(count, len(joints), 2)
        for position, name in enumerate(cluster_names):
            joints = np.flatnonzero(cluster_of == position)
            if not joints.size:
                continue
            temporal = model["groups"][JOINT_GROUP[joints[-1]]]["temporal"]
            common = _slow_process(rng, count, temporal, 2)
            weight = shared_of[joints]
            unit[:, joints] = np.sqrt(weight)[None, :, None] * common[:, None, :] + np.sqrt(1.0 - weight)[None, :, None] * unit[:, joints]
        sigma = np.zeros((count, COCO_WHOLEBODY_KEYPOINTS))
        fast_sigma = np.zeros(COCO_WHOLEBODY_KEYPOINTS)
        for name, joints in GROUPS.items():
            index = list(joints)
            group = model["groups"][name]
            fast_sigma[index] = group["fast_sigma_px"]
            band_sigma = np.zeros_like(scores[:, index])
            for band in group["bands"]:
                inside = (scores[:, index] >= band["score_low"]) & (scores[:, index] < band["score_high"] + 1e-9)
                band_sigma[inside] = band["slow_sigma_px"] or 0.0
            sigma[:, index] = band_sigma
        noise = sigma[..., None] * unit + fast_sigma[None, :, None] * rng.standard_normal((count, COCO_WHOLEBODY_KEYPOINTS, 2))
        noise *= scale
        perturbed = []
        for index, pose in enumerate(poses):
            usable = pose.valid_mask & np.all(np.isfinite(pose.keypoints_xy), axis=-1)
            keypoints = pose.keypoints_xy.copy()
            keypoints[usable] += noise[index][usable]
            perturbed.append(PersonPose2D(
                camera_id=pose.camera_id, frame_idx=pose.frame_idx, keypoints_xy=keypoints,
                scores=pose.scores.copy(), valid_mask=pose.valid_mask.copy(), person_id=pose.person_id,
            ))
        output[camera] = perturbed
    return output


# ---------------------------------------------------------------------------
# Rule results of one replicate


def compact_rule_report(report: dict[str, Any]) -> dict[str, Any]:
    results = []
    for section in report["sections"]:
        for result in section["results"]:
            results.append({
                "movement_id": result["movement_id"],
                "rule_id": result["rule_id"],
                "state": result["state"],
                "value": result.get("value"),
                "reason": result.get("reason"),
            })
    return {
        "results": results,
        # Reports made before AD-097 have no findings about the form.
        "candidate_groups": [f"{group['movement_id']}:{group['error_group']}" for group in report["candidate_groups"]] + [
            f"{item['movement_id']}:{item['kind']}" for item in report.get("form_findings", []) if item["state"] == "candidate"],
        "deviation_groups": [f"{group['movement_id']}:{group['error_group']}" for group in report["deviation_groups"]],
        "fixation_frames": {section["movement_id"]: section.get("fixation_frame") for section in report["sections"]},
        "state_counts": report["summary"]["state_counts"],
    }


def summarize_replicates(baseline: dict[str, Any], replicates: list[dict[str, Any]]) -> dict[str, Any]:
    """Per result: how often each replicate kept the unperturbed state, and the value spread."""
    rows = []
    reference = {(item["movement_id"], item["rule_id"]): item for item in baseline["results"]}
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {key: [] for key in reference}
    for replicate in replicates:
        for item in replicate["results"]:
            by_key.setdefault((item["movement_id"], item["rule_id"]), []).append(item)
    for key, items in by_key.items():
        base = reference.get(key)
        if base is None or base["state"] == "not_in_recording" and all(i["state"] == "not_in_recording" for i in items):
            continue
        states = Counter(item["state"] for item in items)
        values = np.asarray([item["value"] for item in items if isinstance(item["value"], (int, float))], dtype=float)
        same = states.get(base["state"], 0)
        rows.append({
            "movement_id": key[0],
            "rule_id": key[1],
            "baseline_state": base["state"],
            "baseline_value": base["value"],
            "replicates": len(items),
            "same_state_fraction": same / len(items) if items else None,
            "state_counts": {state: states[state] for state in STATE_ORDER if states.get(state)},
            "value_p05": float(np.percentile(values, 5)) if values.size else None,
            "value_median": float(np.median(values)) if values.size else None,
            "value_p95": float(np.percentile(values, 95)) if values.size else None,
            "value_count": int(values.size),
        })
    events = Counter()
    for replicate in replicates:
        for kind in ("candidate_groups", "deviation_groups"):
            for event in replicate[kind]:
                events[(kind, event)] += 1
    baseline_events = {(kind, event) for kind in ("candidate_groups", "deviation_groups") for event in baseline[kind]}
    event_rows = [
        {
            "kind": kind,
            "event": event,
            "in_baseline": (kind, event) in baseline_events,
            "fraction": events[(kind, event)] / len(replicates) if replicates else None,
        }
        for kind, event in sorted(baseline_events | set(events))
    ]
    fixations = {}
    for movement, frame in baseline["fixation_frames"].items():
        if frame is None:
            continue
        shifts = [
            replicate["fixation_frames"].get(movement) - frame
            for replicate in replicates
            if replicate["fixation_frames"].get(movement) is not None
        ]
        fixations[movement] = {
            "baseline_frame": frame,
            "found": len(shifts),
            "shift_frames_p05": float(np.percentile(shifts, 5)) if shifts else None,
            "shift_frames_median": float(np.median(shifts)) if shifts else None,
            "shift_frames_p95": float(np.percentile(shifts, 95)) if shifts else None,
            "unchanged_fraction": float(np.mean(np.asarray(shifts) == 0)) if shifts else None,
        }
    return {"results": rows, "events": event_rows, "fixations": fixations}


def summarize_allowances(
    official_report: dict[str, Any], baseline: dict[str, Any], readings: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Which rule values moved further in another reading than the allowance the rule run gave them."""
    allowances = {
        (item["movement_id"], item["rule_id"]): (item.get("uncertainty"), item.get("unit"))
        for section in official_report["sections"] for item in section["results"]
    }
    values = {
        name: {(item["movement_id"], item["rule_id"]): item["value"] for item in reading["results"]}
        for name, reading in readings.items()
    }
    compared, outside = 0, []
    for item in baseline["results"]:
        key = (item["movement_id"], item["rule_id"])
        allowance, unit = allowances.get(key, (None, None))
        moves = {
            name: abs(found[key] - item["value"]) for name, found in values.items()
            if isinstance(item["value"], (int, float)) and isinstance(found.get(key), (int, float))
        }
        if not allowance or not moves:
            continue
        compared += 1
        framing = max(moves, key=moves.__getitem__)
        if moves[framing] > allowance:
            outside.append({
                "movement_id": key[0], "rule_id": key[1], "state": item["state"], "value": item["value"], "unit": unit,
                "allowance": allowance, "largest_move": moves[framing], "framing": framing,
            })
    return {"compared": compared, "outside": sorted(outside, key=lambda row: -row["largest_move"] / row["allowance"])}


# ---------------------------------------------------------------------------
# Rule chain


@dataclass(slots=True)
class RuleChain:
    """The rule run's own snapshots: what turns a 3D pose into rule results."""

    spec: dict[str, Any]
    rules: Any
    fixed_timeline: dict[str, Any]
    reference_timeline: dict[str, Any] | None
    direction_config: dict[str, Any]
    foot_length_m: list[float] | None
    official_report: dict[str, Any]
    camera_centres: np.ndarray | None = None


def same_rules(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Whether two catalogues give the same results; texts and source notes may differ."""
    def deciding(catalogue: dict[str, Any]) -> tuple[Any, ...]:
        return (
            catalogue["quality_gates"],
            {key: movement["direction"] for key, movement in catalogue["movements"].items()},
            {rule["id"]: (rule["applies_to"], rule["error_group"], rule["check"]) for rule in catalogue["rules"]},
        )

    return deciding(first) == deciding(second)


def latest_rule_run(runs_root: str | Path, pose_sha256: str, catalogue: dict[str, Any]) -> Path | None:
    """The newest completed rule run of this pose that used the rules of ``catalogue``.

    Only runs with an automatic timeline count, because the replay segments the pose again.
    """
    from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping
    from src.poomsae_scoring.technique_rules import load_technique_rules

    completed = []
    for report in Path(runs_root).glob("*/json/technique_rules_report.json"):
        root = report.parents[1]
        state_path = root / "run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        if state.get("status") == "completed":
            completed.append((str(state.get("updated_at")), root))
    for _, root in sorted(completed, reverse=True):
        report = json.loads((root / "json" / "technique_rules_report.json").read_text(encoding="utf-8"))
        if report["bindings"]["pose"]["sha256"] != pose_sha256:
            continue
        timeline = load_yaml_mapping(root / "config" / "movement_timeline.yaml", label="movement timeline")
        try:
            rules = load_technique_rules(root / "config" / "technique_rule_catalogue.yaml")
        except ScoringContractError:
            continue  # an old catalogue the loader no longer accepts
        if timeline.get("label_source") == "automatic" and same_rules(rules, catalogue):
            return root
    return None


def load_rule_chain(rules_run_root: str | Path) -> RuleChain:
    from src.poomsae_scoring import load_movement_timeline, load_poomsae_spec
    from src.poomsae_scoring.direction_reference import DEFAULT_CONFIG_PATH, load_direction_reference_config
    from src.poomsae_scoring.technique_rules import load_technique_rules

    root = Path(rules_run_root).resolve()
    config = root / "config"
    spec = load_poomsae_spec(config / "poomsae_spec.yaml")
    reference = config / "reference_movement_timeline.yaml"
    report = json.loads((root / "json" / "technique_rules_report.json").read_text(encoding="utf-8"))
    return RuleChain(
        spec=spec,
        rules=load_technique_rules(config / "technique_rule_catalogue.yaml"),
        fixed_timeline=load_movement_timeline(config / "movement_timeline.yaml", spec),
        reference_timeline=load_movement_timeline(reference, spec) if reference.is_file() else None,
        # Runs before AD-077 kept these settings inside the v3 profile; the values are the same.
        direction_config=load_direction_reference_config(
            config / "direction_reference_config.yaml" if (config / "direction_reference_config.yaml").is_file()
            else DEFAULT_CONFIG_PATH),
        foot_length_m=report.get("foot_length_range_m"),
        official_report=report,
        # Older rule runs did not use the cameras; they are replayed the way they were made.
        camera_centres=_rule_run_cameras(report),
    )


def _rule_run_cameras(report: dict[str, Any]) -> np.ndarray | None:
    from src.camera_calibration import camera_centres_in_analysis

    binding = report["bindings"].get("calibration")
    return None if binding is None else camera_centres_in_analysis(load_calibration_bundle(binding["path"]))


def run_rule_chain(chain: RuleChain, payload: dict[str, Any]) -> dict[str, Any]:
    """Rule results with the rule run's timeline, and with a timeline segmented from ``payload``."""
    from src.poomsae_scoring import (
        build_automatic_segmentation_diagnostics,
        build_segmentation_timeline,
        derive_athlete_local_direction_reference,
        validate_movement_timeline,
    )
    from src.poomsae_scoring.technique_rules import evaluate_technique_rules

    def rules_with(timeline: dict[str, Any]) -> dict[str, Any]:
        envelope = derive_athlete_local_direction_reference(payload, chain.spec, timeline, chain.direction_config)
        direction = envelope["reference"] if envelope.get("status") == "derived" else None
        report = evaluate_technique_rules(
            payload, chain.spec, timeline, chain.rules, direction_reference=direction, foot_length_m=chain.foot_length_m,
            camera_centres=chain.camera_centres,
        )
        compact = compact_rule_report(report)
        compact["direction_reference_status"] = envelope.get("status")
        return compact

    segmentation, _ = build_automatic_segmentation_diagnostics(payload, chain.spec, chain.reference_timeline)
    automatic = build_segmentation_timeline(
        segmentation, chain.spec,
        source_binding=dict(chain.fixed_timeline["source_binding"]),
        timeline_id=chain.fixed_timeline["timeline_id"],
    )
    timeline = validate_movement_timeline(
        yaml.safe_load(yaml.safe_dump(automatic, sort_keys=False, allow_unicode=True)), chain.spec,
    )
    return {
        "fixed_timeline": rules_with(chain.fixed_timeline),
        "resegmented": rules_with(timeline),
        "segments": [
            {"movement_id": segment["movement_id"], "start_frame": segment["start_frame"],
             "end_frame": segment["end_frame"], "anchors": segment.get("anchors")}
            for segment in timeline.get("segments", [])
        ],
    }
