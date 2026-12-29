from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

from src.camera_calibration import load_calibration_bundle
from src.data_structures import CameraView, Session
from src.frame_times import FrameClock
from src.progress import ProgressBar
from src.refusals import Refusal, UnreadableVideo
from src.run_outputs import create_run_output_tree, mark_run_completed, mark_run_failed
from src.start_time_offsets import PoseTrack, VideoClockError, offsets_from_motion, refine_offsets_with_calibration
from src.stored_readings import StoredReadings, content_sha256, source_files
from src.video_io import load_session


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find when each camera started recording from the athlete's hand raise, and write a synchronized session."
    )
    parser.add_argument("--session", required=True, help="Session YAML; its present sync offsets are ignored")
    parser.add_argument(
        "--window",
        nargs=2,
        type=float,
        action="append",
        metavar=("START", "END"),
        help="Seconds of every video to search. Repeat for a second hand raise at the end. Default: 0 60",
    )
    parser.add_argument("--calibration", default=None, help="cameras.json: refine to a fraction of a frame")
    parser.add_argument("--poses", default=None, help="start_time_poses.npz of an earlier run; skips the 2D model")
    parser.add_argument("--reference", default=None, help="Camera whose offset is zero. Default: the first one")
    parser.add_argument("--sample-fps", type=float, default=30.0, help="Frames read per second of video")
    parser.add_argument("--max-offset-sec", type=float, default=30.0)
    parser.add_argument("--model-config", default="config/model_config.yaml")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if args.poses and args.window:
        parser.error("--window belongs to the run that read the videos; it cannot be combined with --poses")
    if not np.isfinite(args.sample_fps) or args.sample_fps <= 0.0:
        parser.error("--sample-fps must be positive")
    windows = [tuple(window) for window in args.window or [(0.0, 60.0)]]
    if any(not 0.0 <= start < end for start, end in windows):
        parser.error("--window needs 0 <= START < END")

    session = load_session(args.session)
    camera_ids = [camera.camera_id for camera in session.cameras]
    reference = args.reference or camera_ids[0]
    if len(camera_ids) < 2 or reference not in camera_ids:
        parser.error("The session needs at least two cameras, and --reference must be one of them")
    calibrations = load_calibration_bundle(args.calibration).calibrations if args.calibration else None
    if calibrations is not None and set(camera_ids) - set(calibrations):
        parser.error(f"--calibration lacks: {', '.join(sorted(set(camera_ids) - set(calibrations)))}")
    parts = load_poses(Path(args.poses), camera_ids) if args.poses else None

    run_id, paths = create_run_output_tree(ROOT / args.output_root, session.session_id, args.run_id)
    try:
        _find_and_save(args, session, windows, parts, calibrations, reference, paths)
    except (Exception, SystemExit) as exc:
        mark_run_failed(paths["root"], session.session_id, run_id, str(exc))
        if isinstance(exc, ValueError):
            raise SystemExit(f"No session was written: {exc}") from exc
        raise
    mark_run_completed(paths["root"], session.session_id, run_id)
    print(f"run id: {run_id}")


def _find_and_save(
    args, session: Session, windows, parts, calibrations, reference: str, paths: dict[str, Path]
) -> None:
    camera_ids = [camera.camera_id for camera in session.cameras]
    if parts is None:
        parts = read_poses(session, windows, args.sample_fps, ROOT / args.model_config)
        save_poses(paths["json"] / "start_time_poses.npz", parts)

    results = [offsets_of_part(tracks, calibrations, reference, args.max_offset_sec) for tracks in parts]
    offsets = {name: float(np.mean([result["offsets_sec"][name] for result in results])) for name in camera_ids}
    drift_ms = {
        name: float(np.ptp([result["offsets_sec"][name] for result in results]) * 1000.0) for name in camera_ids
    }
    report = {
        "reference_camera": reference,
        "offsets_sec": offsets,
        "refined_with_calibration": all(result["refined"] for result in results),
        "difference_between_parts_ms": drift_ms if len(results) > 1 else None,
        "parts": results,
        "note": "Checked for agreement between cameras; not compared with a hardware clock.",
    }
    (paths["json"] / "start_time_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    synced_path = paths["root"] / "session_synced.yaml"
    synced_path.write_text(synced_session(session, Path(args.session), offsets), encoding="utf-8")

    for name in camera_ids:
        print(f"{name}: {offsets[name]:+.4f} s")
    for number, result in enumerate(results, start=1):
        print(f"part {number}: basis {result['motion']['basis']}, refined with calibration: {result['refined']}")
        if result["refinement_error"]:
            print(f"  WARNING refinement not used: {result['refinement_error']}")
    if len(results) > 1:
        print(f"largest change between the parts: {max(drift_ms.values()):.1f} ms")
    print(f"saved: {synced_path}")


def offsets_of_part(tracks: dict[str, PoseTrack], calibrations, reference: str, max_offset_sec: float) -> dict:
    offsets, motion = offsets_from_motion(tracks, reference, max_offset_sec)
    result = {"offsets_sec": offsets, "refined": False, "refinement_error": None, "motion": motion, "geometry": None}
    if calibrations is not None:
        try:
            refined, geometry = refine_offsets_with_calibration(tracks, calibrations, offsets, reference)
            result |= {"offsets_sec": refined, "refined": True, "geometry": geometry}
        except VideoClockError:  # no single offset can be right for such a video
            raise
        except ValueError as exc:
            result["refinement_error"] = str(exc)
    return result


def read_poses(
    session: Session, windows: list[tuple[float, float]], sample_fps: float, model_config: Path,
    offsets_sec: dict[str, float] | None = None, stored: StoredReadings | None = None,
    check: Callable[[str, PoseTrack], None] | None = None,
) -> list[dict[str, PoseTrack]]:  # fmt: skip
    """Body points of every camera in every window: seconds of each video, or common time with ``offsets_sec``.

    ``stored`` keeps what was read and gives it back when nothing it depends on has changed. ``check`` sees
    every camera as soon as it is read, so that an unusable video ends the work before the next one is read.
    """
    from src.reframed_pose2d import estimator_from_config

    model = _model_settings(model_config) if stored else {}
    sources = source_files("scripts.find_start_offsets", "src.reframed_pose2d") if stored else []
    parts: list[dict[str, PoseTrack]] = []
    for window in windows:
        # A fresh person tracker for every part: the athlete may stand elsewhere by then. It keeps its state
        # per camera, so a camera taken from the store changes nothing for the others.
        estimator = lru_cache(maxsize=1)(lambda: estimator_from_config(model_config, sample_fps))
        tracks = {}
        for camera in session.cameras:
            shift = offsets_sec[camera.camera_id] if offsets_sec else 0.0
            start, end = max(window[0] - shift, 0.0), window[1] - shift

            def read(camera=camera, start=start, end=end) -> dict[str, np.ndarray]:
                return _read_camera(estimator(), camera, start, end, sample_fps)

            settings = {"start_sec": start, "end_sec": end, "sample_fps": sample_fps, "model": model}
            arrays = stored.get("poses", camera.video_path, settings, sources, read) if stored else read()
            track = tracks[camera.camera_id] = PoseTrack(arrays["times"], arrays["points"], arrays["scores"])
            if check is not None:
                check(camera.camera_id, track)
        parts.append(tracks)
    return parts


def _read_camera(estimator, camera: CameraView, start: float, end: float, sample_fps: float) -> dict[str, np.ndarray]:
    times, points, scores = [], [], []
    progress = ProgressBar(f"{camera.camera_id} {start:g}-{end:g} s", max(int((end - start) * sample_fps), 1))
    for frame_index, seconds, frame in _frames(camera.video_path, start, end, sample_fps):
        pose = estimator.predict(frame, camera_id=camera.camera_id, frame_idx=frame_index)
        times.append(seconds)
        points.append(pose.keypoints_xy[:17])
        scores.append(pose.scores[:17])
        if len(times) % 30 == 0:
            progress.print(len(times))
    progress.done()
    if len(times) < 10:
        raise Refusal(
            "seconds_not_in_video", f"{camera.camera_id}: the video has no frames between {start:g} and {end:g} s",
            name=camera.camera_id, start_sec=start, end_sec=end,
        )
    return {"times": np.array(times), "points": np.array(points, float), "scores": np.array(scores, float)}


def _model_settings(model_config: Path) -> dict:
    """Everything of the 2D model that the body points depend on: its settings and the content of its files."""
    from src.person_tracking import rfdetr_checkpoint_path

    config = yaml.safe_load(model_config.read_text(encoding="utf-8"))
    pose, detector = config["pose2d"], config.get("person_detector") or {}
    files = [ROOT / pose["config_path"], ROOT / pose["checkpoint_path"]]
    if detector.get("enabled"):
        files.append(rfdetr_checkpoint_path(detector.get("model_variant", "small")))
    contents = {file.name: content_sha256(file) if file.is_file() else None for file in files}
    return {"pose2d": pose, "person_detector": detector, "files": contents}


def _frames(video_path: Path, start: float, end: float, sample_fps: float):
    """Decoded frames of one part; skipped frames are only stepped over, so frame numbers stay exact."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        clock = FrameClock(capture)
        next_sec = start
        frame_index = 0
        while capture.grab():
            seconds = clock.seconds()
            if seconds > end:
                break
            if seconds >= next_sec - 0.25 / sample_fps:
                next_sec = max(next_sec + 1.0 / sample_fps, seconds)
                ok, frame = capture.retrieve()
                if ok:
                    yield frame_index, seconds, frame
            frame_index += 1
    finally:
        capture.release()


def save_poses(path: Path, parts: list[dict[str, PoseTrack]]) -> None:
    arrays = {}
    for number, tracks in enumerate(parts):
        for name, track in tracks.items():
            arrays[f"{number}|{name}|times"] = track.times_sec
            arrays[f"{number}|{name}|points"] = track.keypoints_xy
            arrays[f"{number}|{name}|scores"] = track.scores
    np.savez_compressed(path, **arrays)


def load_poses(path: Path, camera_ids: list[str]) -> list[dict[str, PoseTrack]]:
    with np.load(path) as stored:
        count = 1 + max(int(key.split("|")[0]) for key in stored.files)
        missing = [name for name in camera_ids if f"0|{name}|times" not in stored.files]
        if missing:
            raise SystemExit(f"{path} has no poses for: {', '.join(missing)}")
        return [
            {
                name: PoseTrack(*(stored[f"{number}|{name}|{field}"] for field in ("times", "points", "scores")))
                for name in camera_ids
            }
            for number in range(count)
        ]


def synced_session(session: Session, source: Path, offsets: dict[str, float]) -> str:
    """The same session with absolute video paths and the measured offsets."""
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    for item, camera in zip(raw["cameras"], session.cameras, strict=True):
        item["video_path"] = camera.video_path.as_posix()
        if camera.calibration_video_path is not None:
            item["calibration_video_path"] = camera.calibration_video_path.as_posix()
    raw["sync"] = {"method": "athlete_movement", "offsets_sec": {k: round(v, 6) for k, v in offsets.items()}}
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
