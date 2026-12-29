from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.poomsae_scoring.error_video import render_decision_evidence_video
from src.poomsae_scoring.rule_events import EVENT_KINDS


@pytest.mark.parametrize(("names", "image_rows"), [("ab", 1), ("abcd", 2)])
def test_annotated_video_preserves_source_timeline_and_inserts_reading_pause(
    tmp_path: Path, names: str, image_rows: int
) -> None:
    fps, frame_count = 2.0, 3
    cameras = {f"camera_{name}": tmp_path / f"camera_{name}.avi" for name in names}
    for index, path in enumerate(cameras.values()):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 180))
        assert writer.isOpened()
        for frame_index in range(frame_count):
            frame = np.full((180, 320, 3), 25 + 20 * index + frame_index, dtype=np.uint8)
            writer.write(frame)
        writer.release()

    keypoints = tmp_path / "keypoints.csv"
    with keypoints.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["frame_idx", "camera_id", "person_id", "joint_idx", "x", "y", "score", "valid"],
        )
        writer.writeheader()
        for camera_id in cameras:
            for joint_index, point in zip((5, 7, 9), ((100, 50), (130, 90), (180, 80)), strict=True):
                writer.writerow(
                    {
                        "frame_idx": 1,
                        "camera_id": camera_id,
                        "person_id": 1,
                        "joint_idx": joint_index,
                        "x": point[0],
                        "y": point[1],
                        "score": 0.95,
                        "valid": True,
                    }
                )
    events = {
        "status": "decision_evidence_events",
        "frame_count": frame_count,
        "fps": fps,
        "measurement_space": "tk3d_world_3d",
        "camera_overlay_space": "observed_vitpose_2d_visual_trace_only",
        "camera_overlay_warning": "3D decision; 2D visual trace.",
        "events": [
            {
                "event_id": "E1",
                "event_kind": EVENT_KINDS["candidate"],
                "movement_id": "M01",
                "movement_name": "Movement one",
                "metric_id": "executing_elbow_deg",
                "description": "Elbow source range.",
                "decision_status": "diagnostic_review_candidate",
                "display_label": "Hata adayı · puan yok",
                "display_color": "red",
                "deduction_points": None,
                "measurement": {
                    "value": 130.0,
                    "unit": "deg",
                    "interval_95": [125.0, 135.0],
                    "rule_operator": "range",
                    "rule_limits": [90.0, 120.0],
                },
                "evidence_window": {"start_frame": 1, "anchor_frame": 1, "end_frame": 1},
                "visual_geometry": {
                    "joint_indices": [5, 7, 9],
                },
            }
        ],
    }
    output = tmp_path / "annotated.mp4"

    report = render_decision_evidence_video(
        camera_videos=cameras,
        keypoints_2d_csv=keypoints,
        evidence_events=events,
        output_path=output,
    )

    assert output.is_file() and output.stat().st_size > 0
    assert report["source_frame_count"] == frame_count
    assert report["frame_count"] == 9
    assert report["source_duration_sec"] == 1.5
    assert report["duration_sec"] == 4.5
    assert report["freeze_pause_count"] == 1
    assert report["freeze_seconds_per_pause"] == 3.0
    assert report["inserted_freeze_frame_count"] == 6
    assert report["freeze_anchor_source_frames"] == [1]
    assert report["source_timeline_preserved"] is True
    assert report["output_timeline_extended_for_readability"] is True
    assert report["evidence_frame_count"] == 1
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 9
    capture.set(cv2.CAP_PROP_POS_FRAMES, 1)
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape == (540 * image_rows + 540, 1920, 3)
    for top in range(0, 540 * image_rows, 540):
        # (130, 90) of the 320 x 180 video on the 960 x 540 pane
        elbow = frame[top + 260 : top + 280, 380:400].astype(int)
        assert np.any((elbow[:, :, 2] > 130) & (elbow[:, :, 2] > elbow[:, :, 1] + 35))


def test_a_picture_keeps_its_shape_in_its_pane() -> None:
    from src.poomsae_scoring.error_video import _screen_point
    from src.poomsae_scoring.video_cards import fit_picture

    landscape = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    pane, scale, offset = fit_picture(landscape, 960, 540)
    np.testing.assert_array_equal(pane, cv2.resize(landscape, (960, 540), interpolation=cv2.INTER_AREA))
    assert (scale, offset) == ((0.75, 0.75), (0, 0))

    upright = np.full((1920, 1080, 3), 60, dtype=np.uint8)
    cv2.circle(upright, (700, 400), 60, (255, 255, 255), -1)
    pane, scale, offset = fit_picture(upright, 960, 540)
    assert pane.shape == (540, 960, 3) and scale[0] == pytest.approx(scale[1], rel=0.01)
    rows, columns = np.nonzero(pane[:, :, 0] > 200)
    assert abs(np.ptp(rows) - np.ptp(columns)) <= 1
    # A measured point is drawn on the same place of the body.
    x, y = _screen_point((700.0, 400.0, 0.9), scale, offset)
    assert abs(x - columns.mean()) <= 1 and abs(y - rows.mean()) <= 1
    assert (pane[:, :offset[0]] == 24).all() and (pane[:, 960 - offset[0]:] == 24).all()


@pytest.mark.parametrize("upright", [False, True])
def test_the_pair_preview_keeps_both_pictures_in_shape(tmp_path: Path, upright: bool) -> None:
    from scripts.preview_camera_pair import write_pair_preview

    sizes, pictures = [(640, 360), (360, 640) if upright else (640, 360)], []
    for index, (width, height) in enumerate(sizes):
        image = np.full((height, width, 3), 60, dtype=np.uint8)
        cv2.circle(image, (width // 2, height // 2), 90, (255, 255, 255), -1)
        writer = cv2.VideoWriter(str(tmp_path / f"{index}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height))
        for _frame in range(3):
            writer.write(image)
        writer.release()
        capture = cv2.VideoCapture(str(tmp_path / f"{index}.avi"))
        pictures.append(capture.read()[1])
        capture.release()
    write_pair_preview(tmp_path / "0.avi", tmp_path / "1.avi", tmp_path / "pair.mp4", "a", "b", max_frames=3, tile_width=960)
    capture = cv2.VideoCapture(str(tmp_path / "pair.mp4"))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape == (540, 1920, 3)
    for tile in (frame[60:, :960], frame[60:, 960:]):  # below the names
        rows, columns = np.nonzero(tile[:, :, 0] > 160)
        assert abs(np.ptp(rows) - np.ptp(columns)) <= 4
    if not upright:  # what was written before, pixel for pixel
        from src.poomsae_scoring.video_cards import fit_picture

        for picture in pictures:
            np.testing.assert_array_equal(fit_picture(picture, 960, 540, interpolation=cv2.INTER_LINEAR)[0], cv2.resize(picture, (960, 540)))
