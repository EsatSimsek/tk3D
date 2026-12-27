"""One command from a folder of phone videos to calibrated cameras and clips of the poomsae that run together.

Nothing is typed in or corrected by hand: the program finds when each phone started, where it
stood and where the floor is. Every step has its own check. When one fails, no session and no
cameras.json are written, and the reason is given together with what to film again.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.calibrate_cameras import calibrate_session, write_calibration
from scripts.find_start_offsets import load_poses, offsets_of_part, read_poses, save_poses, synced_session
from src.calibration_refinement import calibration_consistency_report, consistency_limits
from src.camera_calibration import video_fps
from src.config_validation import validate_calibration_config
from src.data_structures import CameraCalibration
from src.frame_times import video_frame_times
from src.performance_window import find_performance
from src.run_outputs import create_run_output_tree, mark_run_completed, mark_run_failed
from src.start_time_offsets import (
    CameraMovedError,
    VideoClockError,
    check_later_movement,
    poses_at_common_times,
    refine_offsets_with_calibration,
    suspected_cameras,
)
from src.synchronized_clips import DiskFullError, write_synchronized_clips
from src.video_io import load_session

ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
# Boards are read twice a second: two or three times at every place where the board is held.
BOARDS_PER_SEC = 2.0
# Standing still is looked for in two phones, this many images a second.
STILL_FPS = 5.0
# The last seconds of the poomsae are read from every phone once more: a phone that moved and a clock that ran
# away after the boards show there. On 45 recordings this rate raised no false alarm; 10 a second raised two.
CHECK_FPS = 15.0
CHECKED_SEC = 15.0

ADVICE = {
    "start": "Bütün telefonlar kayda girdikten sonra sporcu bir elini hızla başının üstüne kaldırıp indirmeli; bu sırada "
    "bütün telefonlar onu görmeli ve görüntüde başka kimse olmamalı. El, her videonun kendi {begin:.0f}-{end:.0f}. saniyeleri içinde "
    "kalkmalı: ilk telefonu başlattıktan sonra en geç {end:.0f} saniye içinde son telefonu da başlatın ve eli kaldırın. Daha geç kalktıysa "
    "yeniden çekmeden, daha uzun bir süreyle deneyin: --window 0 {longer:.0f}",
    "calibration": "Tahtayı her telefona yakından 15-20 farklı eğimde gösterin. Sonra her komşu telefon çiftinin birlikte "
    "gördüğü 8-10 yerde 2 saniye sabit tutun; sonda yerde 3 ayrı yere 5 saniye bırakın.",
    "check": "Kayıt sırasında bir telefon oynamış ya da el kaldırma yavaş kalmış olabilir. Telefonları sabitleyip hızlı bir el "
    "kaldırmayı ve tahtayı aynı kayıtta yeniden çekin.",
    "clock": "Videolardan birinin içindeki zaman bilgisi yanlış. Telefondaki asıl dosyayı USB kablosuyla ya da dosya olarak aktarın; "
    "WhatsApp'tan geçmiş, düzenlenmiş, kırpılmış veya başka biçime çevrilmiş video kullanmayın.",
    "moved": "Bir telefon tahta gösterildikten sonra oynamış görünüyor. Telefonları sabitleyin, tahtadan sonra dokunmayın ve hepsini "
    "aynı kayıtta yeniden çekin.",
    "late_clock": "Başlama farkı el kaldırmadan poomsae'ye kadar değişmiş: videolardan birinin zaman bilgisi yanlış. Telefondaki asıl "
    "dosyayı USB kablosuyla ya da dosya olarak aktarın; WhatsApp'tan geçmiş ya da düzenlenmiş video kullanmayın. Dosyalar zaten asılsa "
    "telefon tahtadan sonra yana yatmış olabilir; telefonları sabitleyip yeniden çekin.",
    "later": "Poomsae'nin son saniyelerinde telefonlar birbiriyle karşılaştırılamadı. Bütün telefonlar sporcuyu baştan ayağa görmeli. "
    "--performance verdiyseniz saniyelerin poomsae'yi gösterdiğini denetleyin ({reference} videosunun saniyeleri).",
    "disk": "Kayıtta sorun yok, yeniden çekmeyin. Bilgisayarda yer açıp komutu yeniden çalıştırın; bu koşunun "
    "json\\start_time_poses.npz dosyasını --poses ile verirseniz ilk adım yinelenmez.",
    "performance": "Tahta kaldırıldıktan sonra sporcu hazır duruşunda 3 saniye, son hareketten sonra da 3 saniye hiç kıpırdamadan "
    "durmalı; bütün telefonlar onu baştan ayağa görmeli. Yeniden çekmeden denemek için poomsae'nin başladığı ve bittiği saniyeleri "
    "--performance BAŞLANGIÇ BİTİŞ ile verin ({reference} videosunun saniyeleri).",
}


class StepFailed(Exception):
    def __init__(self, step: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.step = step
        self.suspects = getattr(cause, "suspects", ())


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronize and calibrate the phone videos of one folder.")
    parser.add_argument("--videos", required=True, help="Folder with one video per phone; file names become camera names")
    parser.add_argument("--square-size-m", required=True, type=float, help="Measured side of one board square in metres")
    parser.add_argument("--pattern", nargs=2, type=int, default=(9, 6), metavar=("COLS", "ROWS"), help="Inner corners")
    parser.add_argument("--window", nargs=2, type=float, default=(0.0, 60.0), metavar=("START", "END"),
                        help="Seconds of every video in which the hand is raised")
    parser.add_argument("--performance", nargs=2, type=float, default=None, metavar=("START", "END"),
                        help="Seconds of the first phone's video that hold the poomsae. Default: found by the program")
    parser.add_argument("--poses", default=None, help="start_time_poses.npz of an earlier run; skips the 2D model")
    parser.add_argument("--model-config", default="config/model_config.yaml")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # a console without Turkish letters must not stop the work
        sys.stdout.reconfigure(errors="replace")
    if not 0.005 <= args.square_size_m <= 0.5:
        parser.error("--square-size-m is in metres, for example 0.08 for 8 cm")
    if not 0.0 <= args.window[0] < args.window[1]:
        parser.error("--window needs 0 <= START < END")
    if args.performance and not 0.0 <= args.performance[0] < args.performance[1]:
        parser.error("--performance needs 0 <= START < END")
    folder = Path(args.videos).resolve()
    try:
        raw_session = session_of_folder(folder)
    except ValueError as exc:
        parser.error(str(exc))

    run_id, paths = create_run_output_tree(ROOT / args.output_root, raw_session["session_id"], args.run_id)
    try:
        _align(args, raw_session, paths)
    except StepFailed as exc:
        mark_run_failed(paths["root"], raw_session["session_id"], run_id, str(exc))
        suspects = f"\nŞüpheli telefon: {' ya da '.join(exc.suspects)}" if exc.suspects else ""
        begin, end = args.window
        advice = ADVICE[exc.step].format(
            reference=raw_session["cameras"][0]["camera_id"], begin=begin, end=end, longer=2.0 * end
        )
        raise SystemExit(f"\nHİZALAMA YAPILAMADI.\nNeden: {exc}{suspects}\nNe yapmalı: {advice}") from exc
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        mark_run_failed(paths["root"], raw_session["session_id"], run_id, str(exc))
        raise
    mark_run_completed(paths["root"], raw_session["session_id"], run_id)


def session_of_folder(folder: Path) -> dict:
    """A session with every video of the folder; one video holds hand raise, boards and performance."""
    videos = sorted(path for path in folder.glob("*") if path.suffix.lower() in VIDEO_SUFFIXES)
    if len(videos) < 2:
        raise ValueError(f"{folder} holds {len(videos)} video(s); one video per phone and at least two phones are needed")
    names = [_safe_name(path.stem) for path in videos]
    if len(set(names)) != len(names):
        raise ValueError(f"Rename the videos so that their names differ in plain letters and digits: {', '.join(names)}")
    return {
        "session_id": _safe_name(folder.name),
        "task_name": "taegeuk_1_jang",
        "fps": None,
        "cameras": [
            {"camera_id": name, "video_path": path.as_posix(), "calibration_video_path": path.as_posix()}
            for name, path in zip(names, videos, strict=True)
        ],
    }


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.-")[:80] or "video"


def _align(args, raw_session: dict, paths: dict[str, Path]) -> None:
    draft = paths["json"] / "session_draft.yaml"
    draft.write_text(yaml.safe_dump(raw_session, sort_keys=False, allow_unicode=True), encoding="utf-8")
    session = load_session(draft)
    names = [camera.camera_id for camera in session.cameras]
    reference = names[0]
    print(f"Telefonlar: {', '.join(names)}", flush=True)

    print("[1/5] Başlama farkları el hareketinden bulunuyor", flush=True)
    if args.poses:
        tracks = load_poses(Path(args.poses), names)[0]
    else:
        parts = read_poses(session, [tuple(args.window)], 30.0, ROOT / args.model_config)
        save_poses(paths["json"] / "start_time_poses.npz", parts)
        tracks = parts[0]
    try:
        # Two phones that show the same hand raise cannot have started further apart than the part that was read.
        longest_sec = max(float(track.times_sec[-1] - track.times_sec[0]) for track in tracks.values())
        found = offsets_of_part(tracks, None, reference, longest_sec)
    except ValueError as exc:
        raise StepFailed("start", exc) from exc
    report = {"reference_camera": reference, "start_from_movement": found, "calibration": None, "start_refined": None}
    report_path = paths["json"] / "alignment_report.json"
    _write_report(report_path, report)

    print("[2/5] Kameraların yeri, lensi ve yer düzlemi tahtadan bulunuyor", flush=True)
    draft.write_text(synced_session(session, draft, found["offsets_sec"]), encoding="utf-8")
    session = load_session(draft)
    config = _calibration_config(args, session, reference)
    try:
        calibration = calibrate_session(session, config, find_floor=True)
    except (ValueError, FileNotFoundError) as exc:
        raise StepFailed("calibration", exc) from exc
    report["calibration"] = calibration.report
    _write_report(report_path, report)

    print("[3/5] Zaman ve yer birbiriyle denetleniyor", flush=True)
    cameras = {camera.camera_id: camera for camera in calibration.cameras}
    try:
        offsets, geometry = refine_offsets_with_calibration(tracks, cameras, found["offsets_sec"], reference)
    except ValueError as exc:
        raise StepFailed("clock" if isinstance(exc, VideoClockError) else "check", exc) from exc
    report["start_refined"] = {"offsets_sec": offsets, "geometry": geometry}
    report["note"] = "The cameras agree with each other; this is not a comparison with an outside measurement."
    _write_report(report_path, report)

    print("[4/5] Poomsae kısmı bulunuyor ve bütün telefonlarda yeniden denetleniyor", flush=True)
    window, report["performance"] = _performance(args, session, offsets, calibration.report["last_board_sec"], paths)
    _write_report(report_path, report)
    report["later_check"], warning = _check_performance(args, session, offsets, reference, cameras, window, paths)
    _write_report(report_path, report)

    print("[5/5] Bütün telefonlardan aynı anda başlayan videolar yazılıyor", flush=True)
    try:
        clips_session, report["clips"] = write_synchronized_clips(session, offsets, window, paths["root"] / "source")
    except ValueError as exc:
        raise StepFailed("disk" if isinstance(exc, DiskFullError) else "performance", exc) from exc
    _write_report(report_path, report)

    cameras_path, _ = write_calibration(
        paths["calibration"], config, calibration.cameras, "multiview_common_reference",
        calibration.report, calibration.source_to_analysis, [],
    )  # fmt: skip
    session_path = paths["root"] / "session_synced.yaml"
    session_path.write_text(synced_session(session, draft, offsets), encoding="utf-8")

    floor = calibration.report["floor"]
    print("\nHİZALAMA TAMAM")
    for name in names:
        lens = cameras[name].reprojection_error_px
        print(f"  {name}: başlama farkı {offsets[name]:+.4f} sn, lens hatası {lens:.2f} piksel")
    print(f"  kameraların birbiriyle uyumu: {calibration.report['multiview_rms_px']:.2f} piksel")
    print(f"  zaman çelişkisi: en çok {geometry['largest_disagreement_ms']:.1f} ms")
    print(f"  yer: {floor['boards']} tahta, aralarında en çok {floor['height_difference_mm']:.0f} mm yükseklik farkı")
    centres = {name: _centre_above_floor(cameras[name], calibration.source_to_analysis) for name in names}
    print("Mezurayla karşılaştırın (tahtanın kare ölçüsü yanlış girildiyse yalnız burada belli olur):")
    for name in names:
        print(f"  {name}: yerden yüksekliği {centres[name][2]:.2f} m, {reference} ile arası "
              f"{np.linalg.norm(centres[name] - centres[reference]):.2f} m")
    clips = report["clips"]
    print(f"Poomsae: {reference} videosunun {clips['start_sec']:.1f}-{clips['end_sec']:.1f}. saniyeleri "
          f"({clips['frame_count']} kare, {clips['size_bytes'] / 1e9:.1f} GB). Yanlışsa --performance ile verin.")
    profile = f"{session.session_id}_{paths['root'].name}"[-80:].lstrip("_.-").replace(".", "_")
    python = ".\\.venv312\\Scripts\\python.exe"
    if warning:
        print(warning)
    print("Sıradaki komutlar (profil, sonra 3B ve kurallar; ayak boyunu metreyle yazın):")
    print(f'{python} scripts\\create_poomsae_profile.py --session "{clips_session}" --profile-id {profile} --foot-length-m 0.27')
    print(f'{python} -m scripts.run_poomsae_scoring --profile {profile} --process-video --calibration "{cameras_path}"')


def _performance(args, session, offsets: dict[str, float], board_gone_sec: float, paths) -> tuple[tuple[float, float], dict]:
    if args.performance:
        return tuple(args.performance), {"basis": "given", "last_board_sec": board_gone_sec}
    pair = replace(session, cameras=session.cameras[:2])
    shifts = [offsets[camera.camera_id] for camera in pair.cameras]
    ends = [
        float(video_frame_times(camera.video_path)[-1]) + shift for camera, shift in zip(pair.cameras, shifts, strict=True)
    ]
    try:
        if min(ends) - board_gone_sec < 5.0:
            raise ValueError(f"The board was still seen at {board_gone_sec:.1f} s, at the end of the recording")
        part = max(board_gone_sec - max(shifts), 0.0), min(ends) - min(shifts)
        tracks = read_poses(pair, [part], STILL_FPS, ROOT / args.model_config)
        save_poses(paths["json"] / "performance_poses.npz", tracks)
        window, periods = find_performance(tracks[0], offsets, board_gone_sec)
    except ValueError as exc:
        raise StepFailed("performance", exc) from exc
    return window, {"basis": "standing_still", "last_board_sec": board_gone_sec, "standing_still_sec": periods}


def _check_performance(
    args, session, offsets: dict[str, float], reference: str, cameras: dict[str, CameraCalibration],
    window: tuple[float, float], paths,
) -> tuple[dict, str | None]:  # fmt: skip
    """Whether phones and clocks are at the end of the poomsae what they were at the hand raise and the boards."""
    part = max(window[0], window[1] - CHECKED_SEC), window[1]
    tracks = read_poses(session, [part], CHECK_FPS, ROOT / args.model_config, offsets_sec=offsets)
    save_poses(paths["json"] / "later_check_poses.npz", tracks)
    try:
        report = check_later_movement(tracks[0], cameras, offsets, reference)
    except VideoClockError as exc:
        raise StepFailed("late_clock", exc) from exc
    except CameraMovedError as exc:
        raise StepFailed("moved", exc) from exc
    except ValueError as exc:
        raise StepFailed("later", exc) from exc
    # The 3D step refuses a smaller shift than the check above. It reads more joints, so this only foretells it.
    limits = consistency_limits(yaml.safe_load((ROOT / args.model_config).read_text(encoding="utf-8")))
    consistency = calibration_consistency_report(poses_at_common_times(tracks[0], offsets), cameras, **limits)
    report |= {"checked_sec": part, "calibration_consistency": consistency}
    shifted = {tuple(pair["cameras"]): abs(pair["signed_median_px"]) for pair in consistency["pairs"] if not pair["passed"]}
    if not shifted:
        return report, None
    listing = ", ".join(f"{first}-{second} {px:.1f} piksel" for (first, second), px in shifted.items())
    return report, (
        f"UYARI: Telefonlar poomsae'nin sonunda tahtadaki yerlerine tam uymuyor ({listing}; sınır "
        f"{limits['max_abs_signed_median_px']:g}). Şüpheli telefon: {' ya da '.join(suspected_cameras(shifted))}. "
        "Birkaç santimetre oynamış olabilir; 3B adımı bu kaydı reddedebilir."
    )


def _centre_above_floor(camera: CameraCalibration, source_to_analysis: np.ndarray) -> np.ndarray:
    centre = -cv2.Rodrigues(camera.rotation_vector)[0].T @ camera.translation_vector
    return (source_to_analysis @ np.r_[centre, 1.0])[:3]


def _calibration_config(args, session, reference: str) -> dict:
    slowest = min(video_fps(camera.video_path) for camera in session.cameras)
    return validate_calibration_config(
        {
            "checkerboard": {
                "pattern_size": list(args.pattern),
                "square_size_m": args.square_size_m,
                "min_valid_frames": 12,
                "frame_stride": max(int(round(slowest / BOARDS_PER_SEC)), 1),
            },
            "calibration": {"flags": {}, "reprojection_error_warn_px": 1.5},
            "extrinsics": {"world_origin_camera": reference, "floor_board_times_sec": []},
        }
    )


def _write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
