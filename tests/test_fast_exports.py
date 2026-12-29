"""The faster exports must write what the row-by-row code wrote."""
from __future__ import annotations

import numpy as np

from src import exporter, visualization_3d
from src.data_structures import PersonPose2D


def _rows_3d(points, frames, times):
    return [{"frame_idx": int(frames[i]), "joint_idx": j, "x_m": points[i, j, 0], "y_m": points[i, j, 1], "z_m": points[i, j, 2],
             "timestamp_sec": float(times[i])} for i in range(len(points)) for j in range(points.shape[1])]


def test_column_csv_matches_the_row_csv(tmp_path) -> None:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(4, 133, 3))
    points[1, 5] = np.nan
    points[2, 7, 1] = np.inf
    frames, times = np.array([3, 4, 6, 9]), np.array([0.05, 0.0666, 0.1, 0.15])
    exporter.export_keypoints3d_csv(points, tmp_path / "new.csv", frames, times)
    exporter._write_csv(_rows_3d(points, frames, times), tmp_path / "old.csv")
    assert (tmp_path / "new.csv").read_bytes() == (tmp_path / "old.csv").read_bytes()

    poses = {f: {camera: PersonPose2D(camera, f, rng.normal(size=(133, 2)) * 300, rng.random(133).astype(np.float32),
                                      rng.random(133) > 0.2, person_id=1) for camera in ("a", "b")} for f in (0, 2)}
    exporter.export_keypoints2d_csv(poses, tmp_path / "new2d.csv")
    rows = [{"frame_idx": f, "camera_id": c, "person_id": 1, "joint_idx": j, "x": p.keypoints_xy[j, 0], "y": p.keypoints_xy[j, 1],
             "score": p.scores[j], "valid": bool(p.valid_mask[j])} for f, by in poses.items() for c, p in by.items() for j in range(133)]
    exporter._write_csv(rows, tmp_path / "old2d.csv")
    assert (tmp_path / "new2d.csv").read_bytes() == (tmp_path / "old2d.csv").read_bytes()


def test_skeleton_video_frames_drawn_on_several_cores_are_identical(monkeypatch) -> None:
    monkeypatch.setattr(visualization_3d, "RENDER_CHUNK_FRAMES", 2)
    points = np.random.default_rng(1).normal(size=(7, 133, 3)) * 0.3
    edges = visualization_3d.COCO_WHOLEBODY_EDGES
    together, alone = [], []
    for workers, frames in (("2", together), ("1", alone)):
        monkeypatch.setenv("TK3D_WORKERS", workers)
        frames.extend(visualization_3d._iter_matplotlib_frames(points, (320, 240), edges))
    assert len(together) == len(alone) == 7
    assert all(np.array_equal(first, second) for first, second in zip(together, alone, strict=True))
