from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from typing import Any

import numpy as np

from .data_structures import COCO_WHOLEBODY_KEYPOINTS, CameraCalibration, PersonPose2D, TriangulatedPose3D
from .pixel_limits import REFERENCE_ERROR_KEY, focal_ratio, reference_projection


def triangulate_frame(
    frame_idx: int,
    poses_by_camera: dict[str, PersonPose2D],
    calibrations: dict[str, CameraCalibration],
    min_views: int = 2,
    min_keypoint_score: float = 0.0,
    max_reprojection_error_px: float = 25.0,
    max_hypotheses: int = 16,
    score_error_scale_px: float = 12.0,
) -> TriangulatedPose3D:
    """All joints of one instant. Pixel limits hold for the reference focal length of ``pixel_limits``."""
    if min_views < 2:
        raise ValueError("min_views must be at least 2")
    if not np.isfinite(min_keypoint_score) or not 0.0 <= min_keypoint_score <= 1.0:
        raise ValueError("min_keypoint_score must be finite and between 0 and 1")
    if not np.isfinite(max_reprojection_error_px) or max_reprojection_error_px <= 0:
        raise ValueError("max_reprojection_error_px must be finite and positive")
    if max_hypotheses < 1:
        raise ValueError("max_hypotheses must be positive")
    if not np.isfinite(score_error_scale_px) or score_error_scale_px <= 0:
        raise ValueError("score_error_scale_px must be finite and positive")
    ratios = {camera_id: focal_ratio(calibrations[camera_id]) for camera_id in poses_by_camera if camera_id in calibrations}
    projections = {camera_id: reference_projection(calibrations[camera_id]) for camera_id in ratios}
    keypoints_3d = np.full((COCO_WHOLEBODY_KEYPOINTS, 3), np.nan, dtype=float)
    triangulation_score = np.zeros(COCO_WHOLEBODY_KEYPOINTS, dtype=float)
    reprojection_error = np.full(COCO_WHOLEBODY_KEYPOINTS, np.nan, dtype=float)
    reference_error = np.full(COCO_WHOLEBODY_KEYPOINTS, np.nan, dtype=float)
    used_cameras = np.zeros(COCO_WHOLEBODY_KEYPOINTS, dtype=int)
    used_camera_ids: list[tuple[str, ...]] = [()] * COCO_WHOLEBODY_KEYPOINTS

    for joint_idx in range(COCO_WHOLEBODY_KEYPOINTS):
        pixel_points_2d: list[np.ndarray] = []
        normalized_points_2d: list[np.ndarray] = []
        pixel_projection_mats: list[np.ndarray] = []
        normalized_projection_mats: list[np.ndarray] = []
        scores: list[float] = []
        point_ratios: list[float] = []
        camera_ids: list[str] = []

        for camera_id, pose in poses_by_camera.items():
            if camera_id not in calibrations or not pose.valid_mask[joint_idx]:
                continue
            point = pose.keypoints_xy[joint_idx]
            score = float(pose.scores[joint_idx])
            if not np.all(np.isfinite(point)) or not np.isfinite(score) or score < min_keypoint_score:
                continue
            calibration = calibrations[camera_id]
            pixel_point = undistort_point(point, calibration, pixel_coordinates=True)
            normalized_point = undistort_point(point, calibration, pixel_coordinates=False)
            if not np.all(np.isfinite(pixel_point)) or not np.all(np.isfinite(normalized_point)):
                continue
            pixel_points_2d.append(pixel_point.astype(float) / ratios[camera_id])
            normalized_points_2d.append(normalized_point.astype(float))
            pixel_projection_mats.append(projections[camera_id])
            point_ratios.append(ratios[camera_id])
            normalized_projection_mats.append(normalized_projection_matrix(calibration))
            scores.append(float(np.clip(score, 0.0, 1.0)))
            camera_ids.append(camera_id)

        if len(normalized_points_2d) < min_views:
            continue

        result = robust_triangulate_n_view(
            normalized_points_2d=normalized_points_2d,
            normalized_projection_mats=normalized_projection_mats,
            pixel_points_2d=pixel_points_2d,
            pixel_projection_mats=pixel_projection_mats,
            scores=scores,
            min_views=min_views,
            max_reprojection_error_px=max_reprojection_error_px,
            max_hypotheses=max_hypotheses,
        )
        if result is None:
            continue
        point_3d, conditioning_score, inlier_indices, inlier_error = result

        keypoints_3d[joint_idx] = point_3d
        used_cameras[joint_idx] = len(inlier_indices)
        used_camera_ids[joint_idx] = tuple(camera_ids[index] for index in inlier_indices)
        reference_error[joint_idx] = inlier_error
        if all(ratio == 1.0 for ratio in point_ratios):
            reprojection_error[joint_idx] = inlier_error
        else:
            errors = reprojection_errors(point_3d, pixel_points_2d, pixel_projection_mats) * np.array(point_ratios)
            reprojection_error[joint_idx] = float(np.mean(errors[inlier_indices]))
        triangulation_score[joint_idx] = triangulation_quality_score(
            scores=[scores[index] for index in inlier_indices],
            reprojection_error_px=reference_error[joint_idx],
            used_views=len(inlier_indices),
            conditioning_score=conditioning_score,
            reprojection_tolerance_px=score_error_scale_px,
        )

    return TriangulatedPose3D(
        frame_idx=frame_idx,
        keypoints_3d_world=keypoints_3d,
        triangulation_score=triangulation_score,
        reprojection_error=reprojection_error,
        reference_error=reference_error,
        used_cameras=used_cameras,
        used_camera_ids=tuple(used_camera_ids),
    )


# Rays closer to one line than this do not tell where on it the point is.
_MIN_CROSSING_DEG = 1.0
# Below this many frames starting worker processes costs more than it saves.
PARALLEL_MIN_FRAMES = 48


def triangulate_frames(
    frames: list[tuple[int, dict[str, PersonPose2D]]],
    calibrations: dict[str, CameraCalibration],
    workers: int | None = None,
    **options: float | int,
) -> list[TriangulatedPose3D]:
    """``triangulate_frame`` for many frames, spread over CPU cores, in input order.

    Every frame is computed by the same function as alone, so the result does not depend
    on the number of workers.
    """
    count = default_worker_count() if workers is None else max(1, int(workers))
    job = partial(_triangulate_job, calibrations=calibrations, options=options)
    if count == 1 or len(frames) < PARALLEL_MIN_FRAMES:
        return [job(frame) for frame in frames]
    with ProcessPoolExecutor(max_workers=count) as pool:
        return list(pool.map(job, frames, chunksize=max(1, len(frames) // (count * 4))))


def default_worker_count() -> int:
    """Leave cores for the rest of the computer; TK3D_WORKERS overrides."""
    configured = os.environ.get("TK3D_WORKERS")
    if configured:
        return max(1, int(configured))
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def _triangulate_job(frame: tuple[int, dict[str, PersonPose2D]], calibrations: dict, options: dict) -> TriangulatedPose3D:
    frame_idx, poses = frame
    return triangulate_frame(frame_idx=int(frame_idx), poses_by_camera=poses, calibrations=calibrations, **options)


def undistort_point(point: np.ndarray, calibration: CameraCalibration, pixel_coordinates: bool = True) -> np.ndarray:
    distortion = np.asarray(calibration.distortion_coefficients, dtype=float).reshape(-1)
    intrinsic = calibration.intrinsic_matrix.astype(float)
    if distortion.size == 0 or not np.any(np.abs(distortion) > 1e-12):
        if pixel_coordinates:
            return np.asarray(point, dtype=float)
        homogeneous = np.array([point[0], point[1], 1.0], dtype=float)
        normalized = np.linalg.solve(intrinsic, homogeneous)
        if abs(normalized[2]) < 1e-12:
            return np.array([np.nan, np.nan], dtype=float)
        return (normalized[:2] / normalized[2]).astype(float)
    import cv2

    src = np.asarray(point, dtype=float).reshape(1, 1, 2)
    if pixel_coordinates:
        corrected = cv2.undistortPoints(src, intrinsic, distortion, P=intrinsic)
        return corrected.reshape(2)
    corrected = cv2.undistortPoints(src, intrinsic, distortion, P=None)
    return corrected.reshape(2)


def normalized_projection_matrix(calibration: CameraCalibration) -> np.ndarray:
    intrinsic = calibration.intrinsic_matrix.astype(float)
    projection = calibration.projection_matrix.astype(float)
    return np.linalg.solve(intrinsic, projection)


def triangulate_n_view(
    points_2d: list[np.ndarray],
    projection_mats: list[np.ndarray],
    weights: list[float] | None = None,
) -> tuple[np.ndarray, float] | None:
    if len(points_2d) != len(projection_mats):
        raise ValueError("points_2d and projection_mats must have equal length")
    if weights is not None and len(weights) != len(points_2d):
        raise ValueError("weights and points_2d must have equal length")
    rows = []
    for index, (point, projection) in enumerate(zip(points_2d, projection_mats, strict=True)):
        point_values = np.asarray(point, dtype=float).reshape(-1)
        projection_values = np.asarray(projection, dtype=float)
        if point_values.shape != (2,) or projection_values.shape != (3, 4):
            raise ValueError("Each point must have shape [2] and each projection matrix shape [3, 4]")
        x, y = point_values
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if not np.all(np.isfinite(projection_values)):
            continue
        if weights is not None:
            raw_weight = float(weights[index])
            if not np.isfinite(raw_weight) or raw_weight < 0.0:
                continue
            weight = float(np.sqrt(max(raw_weight, 1e-6)))
        else:
            weight = 1.0
        rows.append((x * projection_values[2, :] - projection_values[0, :]) * weight)
        rows.append((y * projection_values[2, :] - projection_values[1, :]) * weight)
    if len(rows) < 4:
        return None
    design = np.asarray(rows, dtype=float)
    row_norms = np.linalg.norm(design, axis=1)
    valid_rows = row_norms > 1e-12
    if np.count_nonzero(valid_rows) < 4:
        return None
    design = design[valid_rows] / row_norms[valid_rows, None]
    if not np.all(np.isfinite(design)):
        return None
    try:
        _, singular_values, vt = np.linalg.svd(design)
    except np.linalg.LinAlgError:
        return None
    homogeneous = vt[-1]
    if abs(homogeneous[3]) < 1e-12:
        return None
    conditioning_score = _conditioning_score(singular_values)
    return (homogeneous[:3] / homogeneous[3]).astype(float), conditioning_score


def robust_triangulate_n_view(
    normalized_points_2d: list[np.ndarray],
    normalized_projection_mats: list[np.ndarray],
    pixel_points_2d: list[np.ndarray],
    pixel_projection_mats: list[np.ndarray],
    scores: list[float],
    min_views: int,
    max_reprojection_error_px: float,
    max_hypotheses: int = 16,
) -> tuple[np.ndarray, float, list[int], float] | None:
    if min_views < 2:
        raise ValueError("min_views must be at least 2")
    if not np.isfinite(max_reprojection_error_px) or max_reprojection_error_px <= 0.0:
        raise ValueError("max_reprojection_error_px must be finite and positive")
    if max_hypotheses < 1:
        raise ValueError("max_hypotheses must be positive")
    count = len(normalized_points_2d)
    lengths = {count, len(normalized_projection_mats), len(pixel_points_2d), len(pixel_projection_mats), len(scores)}
    if len(lengths) != 1:
        raise ValueError("All triangulation observation lists must have equal length")
    if count < min_views:
        return None
    required_inliers = min_views if count <= 3 else max(min_views, count // 2 + 1)
    ranking_scores = np.nan_to_num(
        np.clip(np.asarray(scores, dtype=float), 0.0, 1.0),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    pair_candidates = list(combinations(range(count), 2))
    pair_candidates.sort(
        key=lambda pair: ranking_scores[pair[0]] * ranking_scores[pair[1]],
        reverse=True,
    )
    if len(pair_candidates) > max_hypotheses:
        pair_candidates = pair_candidates[:max_hypotheses]
    hypotheses: list[tuple[int, float, float, list[int], np.ndarray]] = []
    for pair in pair_candidates:
        result = triangulate_n_view(
            [normalized_points_2d[index] for index in pair],
            [normalized_projection_mats[index] for index in pair],
            [ranking_scores[index] for index in pair],
        )
        if result is None:
            continue
        point, _ = result
        errors = reprojection_errors(point, pixel_points_2d, pixel_projection_mats)
        positive_depth = positive_depth_mask(point, normalized_projection_mats)
        inliers = [
            index for index, error in enumerate(errors)
            if positive_depth[index] and np.isfinite(error) and error <= max_reprojection_error_px
        ]
        if len(inliers) < required_inliers:
            continue
        median_error = float(np.median(errors[inliers]))
        confidence = float(np.mean(ranking_scores[inliers]))
        hypotheses.append((len(inliers), -median_error, confidence, inliers, point))
    if not hypotheses:
        return None
    _, _, _, inliers, _ = max(hypotheses, key=lambda item: item[:3])

    linear_result = triangulate_n_view(
        [normalized_points_2d[index] for index in inliers],
        [normalized_projection_mats[index] for index in inliers],
        [ranking_scores[index] for index in inliers],
    )
    if linear_result is None:
        return None
    conditioning = linear_result[1]
    point = refine_point_nonlinear(
        linear_result[0],
        [pixel_points_2d[index] for index in inliers],
        [pixel_projection_mats[index] for index in inliers],
        max_reprojection_error_px,
    )
    errors = reprojection_errors(point, pixel_points_2d, pixel_projection_mats)
    positive_depth = positive_depth_mask(point, normalized_projection_mats)
    refined_inliers = [
        index for index, error in enumerate(errors)
        if positive_depth[index] and np.isfinite(error) and error <= max_reprojection_error_px
    ]
    if len(refined_inliers) < required_inliers:
        return None
    if refined_inliers != inliers:
        refined_linear = triangulate_n_view(
            [normalized_points_2d[index] for index in refined_inliers],
            [normalized_projection_mats[index] for index in refined_inliers],
            [ranking_scores[index] for index in refined_inliers],
        )
        if refined_linear is None:
            return None
        conditioning = refined_linear[1]
        point = refine_point_nonlinear(
            refined_linear[0],
            [pixel_points_2d[index] for index in refined_inliers],
            [pixel_projection_mats[index] for index in refined_inliers],
            max_reprojection_error_px,
        )
        errors = reprojection_errors(point, pixel_points_2d, pixel_projection_mats)
    mean_error = float(np.mean(errors[refined_inliers]))
    if not np.isfinite(mean_error) or mean_error > max_reprojection_error_px:
        return None
    if widest_ray_crossing_deg(point, [normalized_projection_mats[index] for index in refined_inliers]) < _MIN_CROSSING_DEG:
        return None
    return point, conditioning, refined_inliers, mean_error


def refine_point_nonlinear(
    initial_point: np.ndarray,
    points_2d: list[np.ndarray],
    projection_mats: list[np.ndarray],
    reprojection_scale_px: float,
) -> np.ndarray:
    if len(points_2d) != len(projection_mats):
        raise ValueError("points_2d and projection_mats must have equal length")
    try:
        from scipy.optimize import least_squares
    except ModuleNotFoundError:
        return np.asarray(initial_point, dtype=float)

    def residuals(point: np.ndarray) -> np.ndarray:
        homogeneous = np.r_[point, 1.0]
        values: list[float] = []
        for observed, projection in zip(points_2d, projection_mats, strict=True):
            projected = projection @ homogeneous
            if abs(projected[2]) <= 1e-12:
                values.extend([reprojection_scale_px * 10.0, reprojection_scale_px * 10.0])
            else:
                values.extend((projected[:2] / projected[2] - observed).tolist())
        return np.asarray(values, dtype=float)

    try:
        optimized = least_squares(
            residuals,
            np.asarray(initial_point, dtype=float),
            method="trf",
            loss="soft_l1",
            f_scale=max(float(reprojection_scale_px) / 3.0, 1.0),
            max_nfev=60,
        )
    except (FloatingPointError, ValueError):
        return np.asarray(initial_point, dtype=float)
    return optimized.x.astype(float) if optimized.success and np.all(np.isfinite(optimized.x)) else np.asarray(initial_point, dtype=float)


def reprojection_errors(
    point_3d: np.ndarray,
    points_2d: list[np.ndarray],
    projection_mats: list[np.ndarray],
) -> np.ndarray:
    if len(points_2d) != len(projection_mats):
        raise ValueError("points_2d and projection_mats must have equal length")
    homogeneous = np.r_[np.asarray(point_3d, dtype=float), 1.0]
    errors = np.full(len(points_2d), np.inf, dtype=float)
    for index, (observed, projection) in enumerate(zip(points_2d, projection_mats, strict=True)):
        projected = np.asarray(projection, dtype=float) @ homogeneous
        if abs(projected[2]) > 1e-12:
            errors[index] = float(np.linalg.norm(projected[:2] / projected[2] - observed))
    return errors


def positive_depth_mask(point_3d: np.ndarray, normalized_projection_mats: list[np.ndarray]) -> np.ndarray:
    homogeneous = np.r_[np.asarray(point_3d, dtype=float), 1.0]
    return np.asarray([(projection @ homogeneous)[2] > 1e-9 for projection in normalized_projection_mats], dtype=bool)


def widest_ray_crossing_deg(point_3d: np.ndarray, projection_mats: list[np.ndarray]) -> float:
    """How far the two rays that cross best are from being parallel: 90 is best, 0 says nothing about the distance.

    Two cameras that face each other with the point between them see it along one line too, only from both ends.
    """
    rays: list[np.ndarray] = []
    for projection in projection_mats:
        rotation = np.asarray(projection[:, :3], dtype=float)
        translation = np.asarray(projection[:, 3], dtype=float)
        try:
            center = -np.linalg.solve(rotation, translation)
        except np.linalg.LinAlgError:
            continue
        ray = np.asarray(point_3d, dtype=float) - center
        norm = np.linalg.norm(ray)
        if norm > 1e-12 and np.isfinite(norm):
            rays.append(ray / norm)
    maximum = 0.0
    for first, second in combinations(rays, 2):
        angle = float(np.degrees(np.arccos(np.clip(np.dot(first, second), -1.0, 1.0))))
        maximum = max(maximum, min(angle, 180.0 - angle))
    return maximum


def triangulation_quality_score(
    scores: list[float],
    reprojection_error_px: float,
    used_views: int,
    conditioning_score: float,
    reprojection_tolerance_px: float = 12.0,
) -> float:
    finite_scores = np.asarray([score for score in scores if np.isfinite(score)], dtype=float)
    confidence = float(np.mean(np.clip(finite_scores, 0.0, 1.0))) if finite_scores.size else 0.0
    if np.isfinite(reprojection_error_px):
        reprojection_quality = float(np.exp(-max(reprojection_error_px, 0.0) / max(reprojection_tolerance_px, 1e-6)))
    else:
        reprojection_quality = 0.0
    view_quality = min(max((used_views - 1) / 2.0, 0.0), 1.0)
    return float(np.clip(confidence * reprojection_quality * view_quality * conditioning_score, 0.0, 1.0))


def _conditioning_score(singular_values: np.ndarray) -> float:
    if singular_values.size < 2 or singular_values[-2] <= 1e-12:
        return 0.0
    residual_ratio = float(np.clip(singular_values[-1] / singular_values[-2], 0.0, 1.0))
    return float(1.0 - residual_ratio)


def stack_triangulated(poses: list[TriangulatedPose3D]) -> dict[str, Any]:
    """Arrays with one row per frame; ``used_camera_ids`` is a list of the frames' names per joint."""
    if not poses:
        return {
            "frame_idx": np.empty((0,), dtype=int),
            "keypoints_3d_world": np.empty((0, COCO_WHOLEBODY_KEYPOINTS, 3), dtype=float),
            "triangulation_score": np.empty((0, COCO_WHOLEBODY_KEYPOINTS), dtype=float),
            "reprojection_error": np.empty((0, COCO_WHOLEBODY_KEYPOINTS), dtype=float),
            REFERENCE_ERROR_KEY: np.empty((0, COCO_WHOLEBODY_KEYPOINTS), dtype=float),
            "used_cameras": np.empty((0, COCO_WHOLEBODY_KEYPOINTS), dtype=int),
            "used_camera_ids": [],
        }
    return {
        "frame_idx": np.asarray([pose.frame_idx for pose in poses], dtype=int),
        "keypoints_3d_world": np.stack([pose.keypoints_3d_world for pose in poses], axis=0),
        "triangulation_score": np.stack([pose.triangulation_score for pose in poses], axis=0),
        "reprojection_error": np.stack([pose.reprojection_error for pose in poses], axis=0),
        REFERENCE_ERROR_KEY: np.stack([pose.reference_error for pose in poses], axis=0),
        "used_cameras": np.stack([pose.used_cameras for pose in poses], axis=0),
        "used_camera_ids": [pose.used_camera_ids for pose in poses],
    }
