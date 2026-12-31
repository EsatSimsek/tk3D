from __future__ import annotations

from pathlib import Path

import numpy as np

COCO_BODY_EDGES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]

COCO_FOOT_EDGES = [
    (15, 17),
    (15, 18),
    (15, 19),
    (17, 18),
    (16, 20),
    (16, 21),
    (16, 22),
    (20, 21),
]

_HAND_CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)


def _hand_edges(offset: int, body_wrist: int) -> list[tuple[int, int]]:
    edges = [(body_wrist, offset)]
    for chain in _HAND_CHAINS:
        edges.extend((offset + start, offset + end) for start, end in zip(chain, chain[1:]))
    return edges


COCO_HAND_EDGES = _hand_edges(91, 9) + _hand_edges(112, 10)
COCO_WHOLEBODY_EDGES = COCO_BODY_EDGES + COCO_FOOT_EDGES + COCO_HAND_EDGES


def write_3d_skeleton_video(
    keypoints_3d_world: np.ndarray,
    path: str | Path,
    fps: float = 30.0,
    size: tuple[int, int] = (1280, 720),
    edges: list[tuple[int, int]] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if keypoints_3d_world.size == 0:
        _write_blank_video(target, size=size, fps=fps)
        return

    edges = edges or COCO_WHOLEBODY_EDGES
    _write_frames_to_video(_iter_matplotlib_frames(keypoints_3d_world, size, edges), target, fps=fps, size=size)


# Frames are drawn in chunks on several cores and written as they arrive, in order.
RENDER_CHUNK_FRAMES = 24


def _iter_matplotlib_frames(keypoints_3d_world: np.ndarray, size: tuple[int, int], edges: list[tuple[int, int]]):
    from concurrent.futures import ProcessPoolExecutor

    from src.triangulation import default_worker_count

    render_points = _center_body_for_render(keypoints_3d_world)
    limits = _axis_limits(render_points)
    starts = range(0, len(render_points), RENDER_CHUNK_FRAMES)
    jobs = [(render_points[start:start + RENDER_CHUNK_FRAMES], start, limits, size, edges) for start in starts]
    workers = default_worker_count()
    if workers == 1 or len(jobs) < 3:
        for job in jobs:
            yield from _render_chunk(*job)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # A bounded window keeps memory flat: only a few chunks wait to be written.
        pending = [pool.submit(_render_chunk, *job) for job in jobs[:workers * 2]]
        for index in range(len(jobs)):
            frames = pending[index].result()
            pending[index] = None
            if index + workers * 2 < len(jobs):
                pending.append(pool.submit(_render_chunk, *jobs[index + workers * 2]))
            yield from frames


def _write_blank_video(path: Path, size: tuple[int, int] = (1280, 720), fps: float = 30.0) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    writer.write(frame)
    writer.release()


def _write_frames_to_video(frames: list[np.ndarray], path: Path, fps: float, size: tuple[int, int]) -> None:
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    try:
        for frame in frames:
            if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                frame = cv2.resize(frame, size)
            writer.write(frame)
    finally:
        writer.release()


def _render_chunk(
    render_points: np.ndarray, first_index: int, limits: dict[str, tuple[float, float]],
    size: tuple[int, int], edges: list[tuple[int, int]],
) -> list[np.ndarray]:
    import cv2
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    frames: list[np.ndarray] = []
    width, height = size
    dpi = 100
    for frame_idx, keypoints in enumerate(render_points, start=first_index):
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#f7f7f7")
        fig.patch.set_facecolor("#ffffff")
        _draw_3d_pose(ax, keypoints, edges)
        ax.set_xlim(*limits["x"])
        ax.set_ylim(*limits["y"])
        ax.set_zlim(*limits["z"])
        ax.set_xlabel("X body")
        ax.set_ylabel("Y body")
        ax.set_zlabel("Z body")
        ax.set_title(f"TK3D 3D human skeleton - frame {frame_idx}")
        ax.view_init(elev=18, azim=-65)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        frames.append(bgr)
        plt.close(fig)
    return frames


def _draw_3d_pose(ax: object, keypoints: np.ndarray, edges: list[tuple[int, int]]) -> None:
    valid = np.all(np.isfinite(keypoints), axis=1)
    if np.any(valid):
        xyz = keypoints[valid]
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=18, c="#0f766e", depthshade=True)
    for start, end in edges:
        if start >= keypoints.shape[0] or end >= keypoints.shape[0]:
            continue
        if not valid[start] or not valid[end]:
            continue
        segment = keypoints[[start, end]]
        ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color="#1d4ed8", linewidth=2)


def _center_body_for_render(keypoints_3d_world: np.ndarray) -> np.ndarray:
    """Return a human-centered copy for visualization only.

    WholeBody triangulation can contain noisy face/hand outliers. The exported
    JSON/CSV keeps the original world coordinates; the video render centers on
    stable COCO body joints so the person is visible instead of becoming a dot
    in a huge world-coordinate box.
    """

    points = np.asarray(keypoints_3d_world, dtype=float).copy()
    if points.ndim != 3 or points.shape[1] == 0:
        return points

    body_count = min(points.shape[1], 17)
    body = points[:, :body_count, :]
    centered = np.full_like(points, np.nan, dtype=float)

    anchor_indices = [idx for idx in (5, 6, 11, 12) if idx < body_count]
    for frame_idx in range(points.shape[0]):
        anchors = body[frame_idx, anchor_indices] if anchor_indices else body[frame_idx]
        valid_anchors = anchors[np.all(np.isfinite(anchors), axis=1)]
        if valid_anchors.size:
            center = np.nanmean(valid_anchors, axis=0)
        else:
            valid_body = body[frame_idx][np.all(np.isfinite(body[frame_idx]), axis=1)]
            if not valid_body.size:
                continue
            center = np.nanmedian(valid_body, axis=0)
        centered[frame_idx] = points[frame_idx] - center

    return centered


def _axis_limits(keypoints_3d_world: np.ndarray) -> dict[str, tuple[float, float]]:
    finite = keypoints_3d_world[np.all(np.isfinite(keypoints_3d_world), axis=-1)]
    if finite.size == 0:
        return {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (0.0, 2.0)}
    mins = np.nanpercentile(finite, 5, axis=0)
    maxs = np.nanpercentile(finite, 95, axis=0)
    centers = (mins + maxs) / 2.0
    # TK3D analysis coordinates are meters. A 0.5 m minimum keeps a human
    # visible without expanding a normal skeleton into a 50 m scene.
    spans = np.maximum(maxs - mins, 0.5)
    spans = np.full(3, float(np.max(spans) * 1.25))
    return {
        "x": (float(centers[0] - spans[0] / 2), float(centers[0] + spans[0] / 2)),
        "y": (float(centers[1] - spans[1] / 2), float(centers[1] + spans[1] / 2)),
        "z": (float(centers[2] - spans[2] / 2), float(centers[2] + spans[2] / 2)),
    }
