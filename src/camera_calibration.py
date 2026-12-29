from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from .coordinate_system import require_source_to_analysis, transform_points
from .data_structures import CameraCalibration
from .refusals import Refusal, UnreadableVideo
from .video_io import iter_video_frames


PRODUCTION_CALIBRATION_MODES = {
    "multiview_common_reference",
    "aist_official_multiview",
    "mads_official_multiview",
    "zed_fusion_multiview",
    # Fusion poses with one camera orientation re-estimated from the recording's own
    # keypoints (src/calibration_refinement.py); carries its own provenance.
    "zed_fusion_multiview_keypoint_refined",
}

# Wide enough for the squares of a board several metres away; 4K adds only time.
_SEARCH_WIDTH_PX = 1920
# A shared board view is dropped when it disagrees with the other views of the same two
# cameras by this many times their median disagreement, and by at least the pixel floor.
_OUTLIER_FACTOR = 5.0
_OUTLIER_FLOOR_PX = 2.0
# Camera positions that leave a larger error than this are refused, not saved.
_MAX_MULTIVIEW_RMS_PX = 5.0
# The solve slows down with more than the square of the views, and more of them add nothing measurable.
_MAX_SOLVED_VIEWS = 120
# Boards laid on the floor must lie in one plane, otherwise "up" is not known.
_FLOOR_SEARCH_SEC = 0.5
_FLOOR_IMAGE_STRETCH = 4
_MAX_FLOOR_TILT_DEG = 3.0
_MAX_FLOOR_HEIGHT_DIFFERENCE_M = 0.03
# Finding the floor without being told when the board lay on it.
_FLOOR_SCAN_SEC = 1.0
_FLOOR_REST_SAMPLES = 2
_FLOOR_REST_MOVE_M = 0.02
_FLOOR_PLACE_DISTANCE_M = 0.3
_BELOW_FLOOR_M = 0.05
_MAX_CAMERA_LEAN_DEG = 45.0


@dataclass(frozen=True, slots=True)
class CalibrationBundle:
    calibrations: dict[str, CameraCalibration]
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MultiviewCalibration:
    """Cameras in the reference camera's axes and what their places rest on.

    ``source_to_analysis`` puts the floor at z = 0 with z pointing up. It is None when
    no board on the floor was given: the reference camera's own tilt is then unknown.
    """

    cameras: list[CameraCalibration]
    report: dict[str, Any]
    source_to_analysis: np.ndarray | None


def checkerboard_object_points(pattern_size: tuple[int, int], square_size_m: float) -> np.ndarray:
    cols, rows = pattern_size
    points = np.zeros((rows * cols, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points *= float(square_size_m)
    return points


def detect_checkerboard(gray: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    """Inner corners of the board in one image, or None when it is not fully visible.

    The board is searched in at most ``_SEARCH_WIDTH_PX`` columns and refined in the
    full image. The refinement window follows the size of the squares in this image:
    a window larger than a square, as a fixed one is for a distant board, pulls
    corners onto their neighbours and spoils the lens estimate.
    """
    scale = min(1.0, _SEARCH_WIDTH_PX / gray.shape[1])
    search = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(search, pattern_size)
    if not found:
        return None
    corners = np.asarray((corners + 0.5) / scale - 0.5, dtype=np.float32).reshape(-1, 1, 2)
    cols, rows = pattern_size
    grid = corners.reshape(rows, cols, 2)
    spacing = min(
        float(np.linalg.norm(np.diff(grid, axis=0), axis=2).min()),
        float(np.linalg.norm(np.diff(grid, axis=1), axis=2).min()),
    )
    half_window = int(np.clip(spacing / 2.0 - 1.0, 2, 11))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (half_window, half_window), (-1, -1), criteria)
    return _start_at_dark_square(gray, refined, pattern_size)


def detect_floor_board(gray: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    """Like ``detect_checkerboard`` for a board lying on the floor.

    A phone at chest height sees such a board at a low angle: its squares are several
    times wider than high and the finder misses them. Stretching the image upwards
    makes them square enough. The finder's own sub-pixel corners are kept, because a
    refinement window in the original image would reach the next row of corners.
    """
    scale = min(1.0, _SEARCH_WIDTH_PX / gray.shape[1])
    stretched = cv2.resize(gray, None, fx=scale, fy=scale * _FLOOR_IMAGE_STRETCH, interpolation=cv2.INTER_LINEAR)
    found, corners = cv2.findChessboardCornersSB(stretched, pattern_size)
    if not found:
        return detect_checkerboard(gray, pattern_size)
    size_ratio = np.array([stretched.shape[1] / gray.shape[1], stretched.shape[0] / gray.shape[0]])
    corners = np.asarray((corners.reshape(-1, 2) + 0.5) / size_ratio - 0.5, dtype=np.float32).reshape(-1, 1, 2)
    return _start_at_dark_square(gray, corners, pattern_size)


def _start_at_dark_square(gray: np.ndarray, corners: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray:
    """Number the corners from the same end of the board in every camera.

    With one odd and one even count the two outermost squares on the board's diagonal
    have different colours, so a board held upside down can be told apart. Boards
    without that difference are returned unchanged.
    """
    cols, rows = pattern_size
    if (cols + rows) % 2 == 0:
        return corners
    grid = corners.reshape(rows, cols, 2)
    outer_squares = np.stack(
        [grid[0, 0] - (grid[1, 1] - grid[0, 0]) / 2.0, grid[-1, -1] + (grid[-1, -1] - grid[-2, -2]) / 2.0]
    )
    first, last = cv2.remap(
        gray, outer_squares[None].astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0]
    return corners if first <= last else corners[::-1].copy()


def collect_checkerboard_points(
    video_path: str | Path,
    pattern_size: tuple[int, int],
    square_size_m: float,
    frame_stride: int,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    object_template = checkerboard_object_points(pattern_size, square_size_m)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for _, _, frame in iter_video_frames(video_path, stride=frame_stride):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        refined = detect_checkerboard(gray, pattern_size)
        if refined is None:
            continue
        object_points.append(object_template.copy())
        image_points.append(refined)

    if image_size is None:
        raise UnreadableVideo(
            "video_without_image", f"No frames found in calibration video: {video_path}", file=Path(video_path).name)
    return object_points, image_points, image_size


def collect_checkerboard_detections(
    video_path: str | Path,
    pattern_size: tuple[int, int],
    sample_interval_sec: float,
    start_sec: float = 0.0,
    floor_times_sec: Sequence[float] | None = (),
) -> tuple[dict[int, tuple[float, np.ndarray]], tuple[int, int]]:
    """Board corners at common instants: {instant number: (common time, corners)}.

    Every camera is read at the frame nearest to the same instants (0, 1, 2, ...
    times the interval), so recordings that start at different moments or run at
    different frame rates still describe the same board positions. ``start_sec`` is
    the common time of this video's first frame. Around ``floor_times_sec`` the board
    is searched as one lying on the floor; None searches the whole video that way.
    """
    if not np.isfinite(sample_interval_sec) or sample_interval_sec <= 0.0:
        raise ValueError("Checkerboard sample interval must be positive")
    half_frame_sec = 0.5 / video_fps(video_path)
    detections: dict[int, tuple[float, np.ndarray]] = {}
    image_size: tuple[int, int] | None = None
    last_instant: int | None = None
    previous_sec: float | None = None
    for _, local_sec, frame in iter_video_frames(video_path):
        if previous_sec is not None:  # a phone may take fewer frames than its header says
            near_sec = max(half_frame_sec, 0.5 * (local_sec - previous_sec))
        else:
            near_sec = half_frame_sec
        previous_sec = local_sec
        image_size = (frame.shape[1], frame.shape[0])
        common_sec = local_sec + start_sec
        instant = int(round(common_sec / sample_interval_sec))
        if instant == last_instant or abs(common_sec - instant * sample_interval_sec) > near_sec + 1e-9:
            continue
        last_instant = instant
        on_floor = floor_times_sec is None or any(
            _near_floor_time(common_sec, floor_time, sample_interval_sec) for floor_time in floor_times_sec
        )
        find_board = detect_floor_board if on_floor else detect_checkerboard
        corners = find_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern_size)
        if corners is not None:
            detections[instant] = (common_sec, corners)
    if image_size is None:
        raise UnreadableVideo(
            "video_without_image", f"No frames found in calibration video: {video_path}", file=Path(video_path).name)
    return detections, image_size


def first_board_sec(video_path: str | Path, pattern_size: tuple[int, int], sample_interval_sec: float) -> float | None:
    """Time in the video at which the board is found first; None when no sampled image shows it."""
    next_sec = 0.0
    for _, seconds, frame in iter_video_frames(video_path):
        if seconds < next_sec - 1e-9:
            continue
        next_sec = seconds + sample_interval_sec
        if detect_checkerboard(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern_size) is not None:
            return seconds
    return None


def calibrate_multiview_cameras(
    camera_videos: dict[str, str | Path],
    frame_offsets: dict[str, int],
    pattern_size: tuple[int, int],
    square_size_m: float,
    frame_stride: int = 10,
    min_valid_frames: int = 12,
    min_common_frames: int = 3,
    reference_camera_id: str | None = None,
    calibration_flags: int = 0,
    time_offsets_sec: dict[str, float] | None = None,
    sync_tolerance_sec: float | None = None,
    floor_times_sec: Sequence[float] = (),
    find_floor: bool = False,
    read_detections: Callable | None = None,
    check_cameras: Callable[[list[CameraCalibration], dict], None] | None = None,
) -> MultiviewCalibration:
    """Calibrate every lens, then place all cameras in the reference camera's axes.

    Each lens is estimated from all board views of its own video, so close-up views
    that no other camera sees count too. Positions come from OpenCV's multiview
    calibration with those lenses held fixed. The cameras do not all have to see the
    board together: it is enough that shared views link them, for example 1-2, 2-3
    and 3-4. ``floor_times_sec`` are common times at which the board lay still on the floor;
    ``find_floor`` finds those times in the videos instead. ``read_detections`` stands in for
    ``collect_checkerboard_detections``. ``check_cameras`` gets the cameras and their report before the
    slow search for the floor; an error it raises ends the calibration there.
    """
    if find_floor and len(floor_times_sec):
        raise ValueError("Give the floor times or let them be found, not both.")
    if len(camera_videos) < 2:
        raise ValueError("Multi-view calibration requires at least two cameras.")
    reference_id = reference_camera_id or next(iter(camera_videos))
    if reference_id not in camera_videos:
        raise ValueError(f"Reference camera is not part of calibration set: {reference_id}")
    # OpenCV expresses every pose relative to the first camera.
    camera_ids = [reference_id, *(camera_id for camera_id in camera_videos if camera_id != reference_id)]
    object_template = checkerboard_object_points(pattern_size, square_size_m)
    seconds = time_offsets_sec or {}
    fps_by_camera = {camera_id: video_fps(camera_videos[camera_id]) for camera_id in camera_ids}
    sample_interval_sec = frame_stride / min(fps_by_camera.values())
    start_secs = {
        camera_id: int(frame_offsets.get(camera_id, 0)) / fps_by_camera[camera_id] + float(seconds.get(camera_id, 0.0))
        for camera_id in camera_ids
    }

    def read_boards(interval_sec: float, floor_times: Sequence[float] | None) -> dict:
        with ThreadPoolExecutor(max_workers=min(len(camera_ids), 4)) as readers:
            found = readers.map(
                lambda camera_id: (read_detections or collect_checkerboard_detections)(
                    video_path=camera_videos[camera_id],
                    pattern_size=pattern_size,
                    sample_interval_sec=interval_sec,
                    start_sec=start_secs[camera_id],
                    floor_times_sec=floor_times,
                ),
                camera_ids,
            )
            return dict(zip(camera_ids, found, strict=True))

    boards_by_camera = read_boards(sample_interval_sec, floor_times_sec)

    detections: dict[str, dict[int, tuple[float, np.ndarray]]] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    intrinsics: dict[str, np.ndarray] = {}
    distortions: dict[str, np.ndarray] = {}
    rms_errors: dict[str, float] = {}
    for camera_id in camera_ids:
        found, image_size = boards_by_camera[camera_id]
        if len(found) < min_valid_frames:
            raise Refusal(
                "boards_too_few", f"{camera_id}: need at least {min_valid_frames} checkerboard detections, got {len(found)}",
                name=camera_id, found=len(found), needed=min_valid_frames,
            )  # fmt: skip
        rms, intrinsic, distortion, _, _ = cv2.calibrateCamera(
            [object_template] * len(found),
            [corners for _, corners in found.values()],
            image_size,
            None,
            None,
            flags=int(calibration_flags),
        )
        detections[camera_id] = found
        image_sizes[camera_id] = image_size
        intrinsics[camera_id] = intrinsic
        distortions[camera_id] = distortion
        rms_errors[camera_id] = float(rms)

    instants = shared_board_instants(detections, sync_tolerance_sec)
    rotations, translations, position_report = _solve_camera_positions(
        camera_ids, detections, instants, object_template, image_sizes, intrinsics, distortions, min_common_frames
    )

    calibrations: list[CameraCalibration] = []
    for camera_id, rotation, translation in zip(camera_ids, rotations, translations, strict=True):
        calibrations.append(
            CameraCalibration(
                camera_id=camera_id,
                image_size=image_sizes[camera_id],
                intrinsic_matrix=intrinsics[camera_id],
                distortion_coefficients=distortions[camera_id],
                rotation_vector=cv2.Rodrigues(rotation)[0].reshape(-1),
                translation_vector=translation,
                projection_matrix=intrinsics[camera_id] @ np.hstack([rotation, translation.reshape(3, 1)]),
                reprojection_error_px=rms_errors[camera_id],
            )
        )
    if check_cameras is not None:
        check_cameras(calibrations, position_report)
    floor = None
    if find_floor:
        detections = {camera_id: found for camera_id, (found, _) in read_boards(_FLOOR_SCAN_SEC, None).items()}
        sample_interval_sec = _FLOOR_SCAN_SEC
        floor_times_sec = find_floor_board_times(calibrations, detections, object_template)
    if len(floor_times_sec):
        floor, position_report["floor"] = floor_to_analysis(
            calibrations, detections, object_template, floor_times_sec, sample_interval_sec
        )
    position_report["last_board_sec"] = max(
        [seconds for found in detections.values() for seconds, _ in found.values()]
        + [seconds for found, _ in boards_by_camera.values() for seconds, _ in found.values()]
    )
    order = {camera_id: index for index, camera_id in enumerate(camera_videos)}
    cameras = sorted(calibrations, key=lambda calibration: order[calibration.camera_id])
    return MultiviewCalibration(cameras, position_report, floor)


def shared_board_instants(
    detections: dict[str, dict[int, tuple[float, np.ndarray]]],
    sync_tolerance_sec: float | None = None,
) -> list[int]:
    """Instants at which at least two cameras saw the board, close enough in time."""
    if sync_tolerance_sec is not None and sync_tolerance_sec <= 0.0:
        raise ValueError("Synchronization tolerance must be positive")
    shared: list[int] = []
    for instant in sorted(set().union(*detections.values())):
        times = [found[instant][0] for found in detections.values() if instant in found]
        if len(times) < 2:
            continue
        if sync_tolerance_sec is not None and max(times) - min(times) > sync_tolerance_sec + 1e-12:
            continue
        shared.append(instant)
    return shared


def _shared_view_counts(camera_ids: list[str], seen: np.ndarray) -> dict[tuple[str, str], int]:
    return {
        (camera_ids[first], camera_ids[second]): int(np.sum(seen[first] & seen[second]))
        for first in range(len(camera_ids))
        for second in range(first + 1, len(camera_ids))
    }


def _unlinked_cameras(camera_ids: list[str], counts: dict[tuple[str, str], int], minimum: int) -> list[str]:
    linked = {camera_ids[0]}
    while True:
        reached = {
            camera_id
            for pair, count in counts.items()
            if count >= minimum and linked & set(pair)
            for camera_id in pair
        }
        if reached <= linked:
            return [camera_id for camera_id in camera_ids if camera_id not in linked]
        linked |= reached


def _spread_over_pairs(seen: np.ndarray, limit: int, minimum: int) -> np.ndarray:
    """Columns of ``seen`` to solve with: the same share for every pair of cameras, spread over the recording."""
    if seen.shape[1] <= limit:
        return np.arange(seen.shape[1])
    pairs = [
        np.flatnonzero(seen[first] & seen[second])
        for first in range(len(seen))
        for second in range(first + 1, len(seen))
    ]
    share = max(limit // len(pairs), minimum)
    return np.unique(
        np.concatenate([views[np.linspace(0, len(views) - 1, min(share, len(views))).astype(int)] for views in pairs])
    )


def _inconsistent_instants(
    camera_ids: list[str],
    detections: dict[str, dict[int, tuple[float, np.ndarray]]],
    instants: list[int],
    object_template: np.ndarray,
    intrinsics: dict[str, np.ndarray],
    distortions: dict[str, np.ndarray],
    min_common_frames: int,
) -> set[int]:
    """Shared views that contradict the other views of the same two cameras.

    The cameras stand still, so every view of a pair must give the same relative
    position. A board caught while it is being carried does not, and OpenCV's solve
    has no protection against even a few of those.
    """
    poses: dict[str, dict[int, np.ndarray]] = {}
    for camera_id in camera_ids:
        poses[camera_id] = {}
        for instant in instants:
            if instant not in detections[camera_id]:
                continue
            _, rotation_vector, translation = cv2.solvePnP(
                object_template, detections[camera_id][instant][1], intrinsics[camera_id], distortions[camera_id]
            )
            pose = np.eye(4)
            pose[:3, :3] = cv2.Rodrigues(rotation_vector)[0]
            pose[:3, 3] = translation.reshape(3)
            poses[camera_id][instant] = pose

    rejected: set[int] = set()
    for index, first in enumerate(camera_ids):
        for second in camera_ids[index + 1 :]:
            shared = [instant for instant in instants if instant in poses[first] and instant in poses[second]]
            if len(shared) < min_common_frames:
                continue
            errors = np.empty((len(shared), len(shared)))
            for row, source in enumerate(shared):
                first_to_second = poses[second][source] @ np.linalg.inv(poses[first][source])
                for column, target in enumerate(shared):
                    pose = first_to_second @ poses[first][target]
                    # A wrong pose can put the board beside or behind the camera.
                    with np.errstate(over="ignore", invalid="ignore"):
                        errors[row, column] = _view_reprojection_error(
                            object_template,
                            detections[second][target][1],
                            intrinsics[second],
                            distortions[second],
                            cv2.Rodrigues(pose[:3, :3])[0],
                            pose[:3, 3],
                        )
            errors = np.nan_to_num(errors, nan=np.inf)
            best = errors[int(np.argmin(np.median(errors, axis=1)))]
            limit = max(_OUTLIER_FACTOR * float(np.median(best)), _OUTLIER_FLOOR_PX)
            rejected.update(instant for instant, error in zip(shared, best, strict=True) if error > limit)
    return rejected


def _solve_camera_positions(
    camera_ids: list[str],
    detections: dict[str, dict[int, tuple[float, np.ndarray]]],
    instants: list[int],
    object_template: np.ndarray,
    image_sizes: dict[str, tuple[int, int]],
    intrinsics: dict[str, np.ndarray],
    distortions: dict[str, np.ndarray],
    min_common_frames: int,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    rejected = _inconsistent_instants(
        camera_ids, detections, instants, object_template, intrinsics, distortions, min_common_frames
    )
    instants = [instant for instant in instants if instant not in rejected]
    seen = np.array([[instant in detections[camera_id] for instant in instants] for camera_id in camera_ids], dtype=bool)
    counts = _shared_view_counts(camera_ids, seen)
    unlinked = _unlinked_cameras(camera_ids, counts, min_common_frames)
    if unlinked:
        listing = ", ".join(f"{first}-{second}: {count}" for (first, second), count in counts.items())
        raise Refusal(
            "phones_not_linked",
            f"Not linked to {camera_ids[0]} by at least {min_common_frames} shared checkerboard views: "
            f"{', '.join(unlinked)}. Usable shared views per pair: {listing}",
            names=", ".join(unlinked), reference=camera_ids[0], needed=min_common_frames, views=listing,
        )
    usable_views = len(instants)
    solved = _spread_over_pairs(seen, _MAX_SOLVED_VIEWS, min_common_frames)
    instants, seen = [instants[index] for index in solved], seen[:, solved]
    unseen = np.full((len(object_template), 2), -1.0, dtype=np.float32)
    image_points = [
        [
            np.asarray(detections[camera_id][instant][1], dtype=np.float32).reshape(-1, 2) if visible else unseen
            for instant, visible in zip(instants, seen[index], strict=True)
        ]
        for index, camera_id in enumerate(camera_ids)
    ]
    # With a given lens OpenCV leaves it unchanged here and solves the positions only.
    try:
        rms, _, _, rotations, translations, _, _, _, frame_errors = cv2.calibrateMultiviewExtended(
            [object_template] * len(instants),
            image_points,
            [image_sizes[camera_id] for camera_id in camera_ids],
            seen.astype(np.uint8),
            np.full(len(camera_ids), cv2.CALIB_MODEL_PINHOLE, dtype=np.uint8),
            [intrinsics[camera_id].copy() for camera_id in camera_ids],
            [distortions[camera_id].copy() for camera_id in camera_ids],
            None,
            None,
            flagsForIntrinsics=np.full(len(camera_ids), cv2.CALIB_USE_INTRINSIC_GUESS, dtype=np.int32),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS,
        )
    except cv2.error as exc:
        raise Refusal(
            "positions_unsolved", "Camera positions could not be solved from the shared checkerboard views."
        ) from exc
    matrices = [
        cv2.Rodrigues(np.asarray(rotation, dtype=float))[0] if np.size(rotation) == 3 else np.asarray(rotation, dtype=float)
        for rotation in rotations
    ]
    vectors = [np.asarray(translation, dtype=float).reshape(3) for translation in translations]
    if not np.isfinite(rms) or not all(np.all(np.isfinite(value)) for value in (*matrices, *vectors)):
        raise Refusal("positions_unsolved", "Multiview calibration did not produce finite camera positions.")
    if rms > _MAX_MULTIVIEW_RMS_PX:
        raise Refusal(
            "positions_disagree",
            f"Camera positions disagree with the shared checkerboard views ({rms:.1f} px, limit "
            f"{_MAX_MULTIVIEW_RMS_PX:.1f} px). Hold the board still at every place and check the time offsets.",
            error_px=float(rms), limit_px=_MAX_MULTIVIEW_RMS_PX,
        )
    errors = np.asarray(frame_errors, dtype=float).reshape(seen.shape)[seen]
    return matrices, vectors, {
        "multiview_rms_px": float(rms),
        "multiview_median_error_px": float(np.median(errors)),
        "shared_board_views": usable_views,
        "solved_board_views": len(instants),
        "rejected_board_views": len(rejected),
        "shared_views_by_pair": {f"{first}-{second}": count for (first, second), count in counts.items()},
    }


def floor_to_analysis(
    calibrations: list[CameraCalibration],
    detections: dict[str, dict[int, tuple[float, np.ndarray]]],
    object_template: np.ndarray,
    floor_times_sec: Sequence[float],
    sample_interval_sec: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reference camera axes -> TK3D axes, from boards lying on the floor.

    z points up from the floor, y is the reference camera's viewing direction along
    the floor, and the origin is the middle of the boards. ``calibrations[0]`` is the
    reference camera.
    """
    boards = []
    seen_by = []
    for floor_time in floor_times_sec:
        views = {}
        for calibration in calibrations:
            corners = [
                found
                for seconds, found in detections[calibration.camera_id].values()
                if _near_floor_time(seconds, floor_time, sample_interval_sec)
            ]
            if corners:
                views[calibration.camera_id] = np.median(np.stack(corners), axis=0).reshape(-1, 2)
        if len(views) < 2:
            raise Refusal(
                "floor_board_unseen",
                f"The floor board at {float(floor_time):.2f}s is seen by {len(views)} camera(s); at least two are needed.",
                at_sec=float(floor_time), seen=len(views),
            )
        boards.append(_board_in_reference(calibrations, views, object_template, float(floor_time)))
        seen_by.append(sorted(views))

    points = np.concatenate(boards)
    origin = points.mean(axis=0)
    camera_centre = np.mean([_camera_center_world(c.rotation_vector, c.translation_vector) for c in calibrations], axis=0)

    def upward_normal(plane: np.ndarray) -> np.ndarray:
        normal = np.linalg.svd(plane - plane.mean(axis=0))[2][2]
        return normal if normal @ (camera_centre - plane.mean(axis=0)) > 0.0 else -normal

    up = upward_normal(points)
    tilts = [float(np.degrees(np.arccos(np.clip(upward_normal(board) @ up, -1.0, 1.0)))) for board in boards]
    heights = [float((board.mean(axis=0) - origin) @ up) for board in boards]
    if max(tilts) > _MAX_FLOOR_TILT_DEG or np.ptp(heights) > _MAX_FLOOR_HEIGHT_DIFFERENCE_M:
        raise Refusal(
            "floor_boards_uneven",
            f"The floor boards do not lie in one plane (tilt up to {max(tilts):.1f} deg, height difference "
            f"{np.ptp(heights) * 1000:.0f} mm). Check floor_board_times_sec and that the board lay flat and still.",
            tilt_deg=float(max(tilts)), height_mm=float(np.ptp(heights)) * 1000.0,
        )
    forward = np.array([0.0, 0.0, 1.0]) - up[2] * up
    if np.linalg.norm(forward) < 0.1:
        raise Refusal(
            "camera_looks_down", "The reference camera looks straight along the vertical; choose another reference camera.")
    forward /= np.linalg.norm(forward)
    transform = np.eye(4)
    transform[:3, :3] = np.stack([np.cross(forward, up), forward, up])
    transform[:3, 3] = -transform[:3, :3] @ origin
    return transform, {
        "boards": len(boards),
        "seen_by": seen_by,
        "max_board_tilt_deg": max(tilts),
        "height_difference_mm": float(np.ptp(heights) * 1000.0),
        "reference_camera_height_m": float(transform[2, 3]),
    }


def find_floor_board_times(
    calibrations: list[CameraCalibration],
    detections: dict[str, dict[int, tuple[float, np.ndarray]]],
    object_template: np.ndarray,
) -> list[float]:
    """Common times at which the board lay on the floor, one for every place.

    A board on the floor rests, lies in the lowest plane any board was in, and shares that plane
    with the board at another place. One place alone could be a table or a pair of steady hands,
    so at least two are needed. The cameras are taken to stand roughly upright.
    """
    boards: list[tuple[int, float, np.ndarray]] = []
    for instant in sorted(set().union(*detections.values())):
        views = {name: found[instant][1].reshape(-1, 2) for name, found in detections.items() if instant in found}
        if len(views) < 2:
            continue
        seconds = float(np.mean([found[instant][0] for found in detections.values() if instant in found]))
        try:
            boards.append((instant, seconds, _board_in_reference(calibrations, views, object_template, seconds)))
        except ValueError:  # the board was moving, or one camera saw something else
            continue

    rests: list[list[tuple[int, float, np.ndarray]]] = []
    for board in boards:
        previous = rests[-1][-1] if rests else None
        if (
            previous is not None
            and board[0] - previous[0] <= 2
            and np.linalg.norm(board[2] - rests[-1][0][2], axis=1).max() <= _FLOOR_REST_MOVE_M
        ):
            rests[-1].append(board)
        else:
            rests.append([board])
    camera_ups = [-cv2.Rodrigues(camera.rotation_vector)[0][1] for camera in calibrations]
    planes = []
    for rest in rests:
        if len(rest) < _FLOOR_REST_SAMPLES:
            continue
        corners = np.median([board for _, _, board in rest], axis=0)
        centre = corners.mean(axis=0)
        normal = np.linalg.svd(corners - centre)[2][2]
        if normal @ np.sum(camera_ups, axis=0) < 0.0:
            normal = -normal
        if all(normal @ up >= np.cos(np.radians(_MAX_CAMERA_LEAN_DEG)) for up in camera_ups):
            planes.append((float(np.median([seconds for _, seconds, _ in rest])), centre, normal))

    best: list[tuple[float, np.ndarray, np.ndarray]] = []
    for _, centre, normal in planes:
        if any(((board - centre) @ normal).min() < -_BELOW_FLOOR_M for _, _, board in boards):
            continue
        together = [
            plane
            for plane in planes
            if plane[2] @ normal >= np.cos(np.radians(_MAX_FLOOR_TILT_DEG))
            and abs((plane[1] - centre) @ normal) <= _MAX_FLOOR_HEIGHT_DIFFERENCE_M
        ]
        if len(together) > len(best):
            best = together
    places: list[tuple[float, np.ndarray]] = []
    for seconds, centre, _ in best:
        if all(np.linalg.norm(centre - place) >= _FLOOR_PLACE_DISTANCE_M for _, place in places):
            places.append((seconds, centre))
    if len(places) < 2:
        raise Refusal(
            "floor_not_found",
            f"The floor was not found: the board rested flat at {len(places)} place(s) of the lowest plane, "
            "at least 2 are needed. Lay the board on the floor at 3 places, 5 seconds each, seen by two cameras.",
            places=len(places),
        )
    return [seconds for seconds, _ in places]


def _near_floor_time(seconds: float, floor_time_sec: float, sample_interval_sec: float) -> bool:
    return abs(seconds - float(floor_time_sec)) <= max(_FLOOR_SEARCH_SEC, sample_interval_sec)


def _board_in_reference(
    calibrations: list[CameraCalibration],
    views: dict[str, np.ndarray],
    object_template: np.ndarray,
    floor_time: float,
) -> np.ndarray:
    """Board corners in the reference camera's axes that fit every view together."""
    cameras = [calibration for calibration in calibrations if calibration.camera_id in views]

    def residuals(pose: np.ndarray) -> np.ndarray:
        corners = object_template @ cv2.Rodrigues(pose[:3])[0].T + pose[3:]
        return np.concatenate(
            [
                (
                    cv2.projectPoints(
                        corners,
                        camera.rotation_vector,
                        camera.translation_vector,
                        camera.intrinsic_matrix,
                        camera.distortion_coefficients,
                    )[0].reshape(-1, 2)
                    - views[camera.camera_id]
                ).ravel()
                for camera in cameras
            ]
        )

    # One distant view of a flat board allows two tilts; the other cameras decide.
    starts = []
    for camera in cameras:
        _, rotation_vectors, translations, _ = cv2.solvePnPGeneric(
            object_template,
            views[camera.camera_id],
            camera.intrinsic_matrix,
            camera.distortion_coefficients,
            flags=cv2.SOLVEPNP_IPPE,
        )
        to_camera = cv2.Rodrigues(camera.rotation_vector)[0]
        for rotation_vector, translation in zip(rotation_vectors, translations, strict=True):
            rotation = to_camera.T @ cv2.Rodrigues(rotation_vector)[0]
            place = to_camera.T @ (translation.reshape(3) - camera.translation_vector)
            starts.append(np.concatenate([cv2.Rodrigues(rotation)[0].reshape(3), place]))
    solution = min((least_squares(residuals, start, x_scale="jac") for start in starts), key=lambda fit: fit.cost)
    rms = float(np.sqrt(2.0 * solution.cost / (len(object_template) * len(cameras))))
    if not np.isfinite(rms) or rms > _MAX_MULTIVIEW_RMS_PX:
        raise Refusal(
            "floor_board_disagree", f"The cameras disagree about the floor board at {floor_time:.2f}s ({rms:.1f} px).",
            at_sec=float(floor_time), error_px=float(rms),
        )
    return object_template @ cv2.Rodrigues(solution.x[:3])[0].T + solution.x[3:]


def video_fps(video_path: str | Path) -> float:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        capture.release()
    if fps <= 0.0 or not np.isfinite(fps):
        raise Refusal("video_without_rate", f"Video does not report a valid FPS: {video_path}", file=Path(video_path).name)
    return fps

def calibrate_single_camera(
    camera_id: str,
    video_path: str | Path,
    pattern_size: tuple[int, int],
    square_size_m: float,
    frame_stride: int = 10,
    min_valid_frames: int = 12,
    calibration_flags: int = 0,
) -> CameraCalibration:
    object_points, image_points, image_size = collect_checkerboard_points(
        video_path=video_path,
        pattern_size=pattern_size,
        square_size_m=square_size_m,
        frame_stride=frame_stride,
    )
    if len(object_points) < min_valid_frames:
        raise ValueError(
            f"{camera_id}: need at least {min_valid_frames} checkerboard detections, got {len(object_points)}"
        )

    rms, intrinsic, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None, flags=int(calibration_flags)
    )
    best_idx = representative_extrinsic_index(object_points, image_points, intrinsic, distortion, rvecs, tvecs)
    rotation_vector = rvecs[best_idx]
    translation_vector = tvecs[best_idx]
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    extrinsic = np.hstack([rotation_matrix, translation_vector.reshape(3, 1)])
    projection = intrinsic @ extrinsic

    return CameraCalibration(
        camera_id=camera_id,
        image_size=image_size,
        intrinsic_matrix=intrinsic,
        distortion_coefficients=distortion,
        rotation_vector=rotation_vector.reshape(-1),
        translation_vector=translation_vector.reshape(-1),
        projection_matrix=projection,
        reprojection_error_px=float(rms),
    )


def representative_extrinsic_index(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    intrinsic: np.ndarray,
    distortion: np.ndarray,
    rvecs: tuple[np.ndarray, ...],
    tvecs: tuple[np.ndarray, ...],
) -> int:
    if not rvecs or not tvecs:
        raise ValueError("No extrinsic estimates were produced by camera calibration.")
    errors = np.asarray(
        [
            _view_reprojection_error(object_point, image_point, intrinsic, distortion, rvec, tvec)
            for object_point, image_point, rvec, tvec in zip(object_points, image_points, rvecs, tvecs)
        ],
        dtype=float,
    )
    centers = np.asarray([_camera_center_world(rvec, tvec) for rvec, tvec in zip(rvecs, tvecs)], dtype=float)
    finite_centers = np.all(np.isfinite(centers), axis=1)
    finite_errors = np.isfinite(errors)
    if not np.any(finite_errors):
        return 0
    if np.any(finite_centers):
        median_center = np.median(centers[finite_centers], axis=0)
        center_distance = np.linalg.norm(centers - median_center, axis=1)
        center_distance[~np.isfinite(center_distance)] = np.inf
        error_scale = np.nanmedian(errors[finite_errors]) or 1.0
        distance_scale = np.nanmedian(center_distance[np.isfinite(center_distance)]) or 1.0
        combined = (errors / max(error_scale, 1e-9)) + (center_distance / max(distance_scale, 1e-9))
        combined[~finite_errors] = np.inf
        return int(np.argmin(combined))
    return int(np.nanargmin(errors))


def _view_reprojection_error(
    object_points: np.ndarray,
    image_points: np.ndarray,
    intrinsic: np.ndarray,
    distortion: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, intrinsic, distortion)
    observed = np.asarray(image_points, dtype=float).reshape(-1, 2)
    projected = projected.reshape(-1, 2)
    return float(np.mean(np.linalg.norm(projected - observed, axis=1)))


def _camera_center_world(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(rvec)
    return (-rotation.T @ np.asarray(tvec, dtype=float).reshape(3, 1)).reshape(3)


def save_calibrations(
    calibrations: list[CameraCalibration],
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    if not calibrations:
        raise ValueError("Refusing to save an empty calibration set")
    camera_ids = [camera.camera_id for camera in calibrations]
    if len(camera_ids) != len(set(camera_ids)):
        raise ValueError("Calibration camera IDs must be unique")
    for calibration in calibrations:
        _validate_calibration(calibration)
    payload = {
        "schema_version": 2,
        "metadata": dict(metadata or {}),
        "cameras": [camera.to_json_dict() for camera in calibrations],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    temporary.replace(path)

def load_calibration_bundle(path: str | Path) -> CalibrationBundle:
    with Path(path).open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = json.load(file)
    calibrations = {
        item["camera_id"]: CameraCalibration.from_json_dict(item)
        for item in raw.get("cameras", [])
    }
    if not calibrations:
        raise ValueError(f"Calibration file contains no cameras: {path}")
    for calibration in calibrations.values():
        _validate_calibration(calibration)
    return CalibrationBundle(calibrations=calibrations, metadata=dict(raw.get("metadata", {})))


def camera_centres_in_analysis(bundle: CalibrationBundle) -> np.ndarray:
    """Where the cameras stand [camera, xyz], in the coordinates of the 3D pose."""
    centres = [
        _camera_center_world(calibration.rotation_vector, calibration.translation_vector)
        for calibration in bundle.calibrations.values()
    ]
    return transform_points(np.asarray(centres, dtype=float).reshape(-1, 3), require_source_to_analysis(bundle.metadata))


def _validate_calibration(calibration: CameraCalibration) -> None:
    arrays = {
        "intrinsic_matrix": (calibration.intrinsic_matrix, (3, 3)),
        "rotation_vector": (calibration.rotation_vector, (3,)),
        "translation_vector": (calibration.translation_vector, (3,)),
        "projection_matrix": (calibration.projection_matrix, (3, 4)),
    }
    for name, (raw, expected_shape) in arrays.items():
        value = np.asarray(raw, dtype=float).reshape(expected_shape) if np.asarray(raw).size == int(np.prod(expected_shape)) else np.asarray(raw)
        if value.shape != expected_shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{calibration.camera_id}.{name} must be finite with shape {expected_shape}")
    if calibration.image_size[0] <= 0 or calibration.image_size[1] <= 0:
        raise ValueError(f"{calibration.camera_id}.image_size must be positive")
    if abs(float(np.linalg.det(np.asarray(calibration.intrinsic_matrix, dtype=float)))) < 1e-12:
        raise ValueError(f"{calibration.camera_id}.intrinsic_matrix is singular")

def calibration_report(calibrations: list[CameraCalibration]) -> dict[str, Any]:
    errors = np.asarray(
        [cam.reprojection_error_px for cam in calibrations if cam.reprojection_error_px is not None],
        dtype=float,
    )
    mean_error = float(np.nanmean(errors)) if errors.size and np.any(np.isfinite(errors)) else None
    return {
        "camera_count": len(calibrations),
        "mean_reprojection_error_px": mean_error,
        "cameras": [
            {
                "camera_id": cam.camera_id,
                "image_size": cam.image_size,
                "reprojection_error_px": cam.reprojection_error_px,
            }
            for cam in calibrations
        ],
    }
