"""One command from a folder of phone videos to calibrated cameras and clips of the poomsae that run together.

Nothing is typed in or corrected by hand: the program finds when each phone started, where it
stood and where the floor is. Every step has its own check. When one fails, no session and no
cameras.json are written, and the reason is given together with what to film again.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.calibrate_cameras import calibrate_session, write_calibration
from scripts.find_start_offsets import offsets_of_part, read_poses, save_poses, synced_session
from src.board_reading import collect_checkerboard_detections, first_board_sec, video_fps
from src.calibration_refinement import calibration_consistency_report, consistency_limits
from src.config_validation import validate_calibration_config
from src.data_structures import CameraCalibration
from src.frame_times import missing_tail_sec, read_recording
from src.model_runtime import HOW_TO_GET_MODEL_SOURCE, ModelSourceMissingError
from src.performance_window import find_performance
from src.phone_recordings import (
    common_spans,
    ends,
    given_performance,
    refuse_continued_videos,
    refuse_copies,
    shared_performance,
)
from src.refusals import Refusal, UnreadableVideo, in_turkish
from src.run_outputs import create_run_output_tree, mark_run_completed, mark_run_failed
from src.start_time_offsets import (
    CameraMovedError,
    VideoClockError,
    check_later_movement,
    poses_at_common_times,
    refine_offsets_with_calibration,
    require_visible_athlete,
    suspected_cameras,
)
from src.stored_readings import StoredReadings, source_files
from src.synchronized_clips import (
    KEEP_FREE_BYTES,
    UNFINISHED_SUFFIX,
    ClipNotWrittenError,
    DiskFullError,
    VideoHeader,
    clip_bytes,
    video_header,
    write_synchronized_clips,
)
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
# The boards must be gone at least this long before a phone stops, or no poomsae can be in its video.
MIN_AFTER_BOARD_SEC = 5.0
# Speeds measured on the RTX 4060 laptop with 1080p videos, only for the time told at the beginning: images a second
# of the 2D model, of one phone's plain reading and of its clip, and seconds per search for a board, held and on the floor.
MODEL_SPEED, READING_SPEED, CLIP_SPEED = 3.3, 200.0, 10.0
BOARD_SEC, FLOOR_BOARD_SEC = 0.33, 1.7

ADVICE = {
    "start": "Bütün telefonlar kayda girdikten sonra sporcu bir elini hızla başının üstüne kaldırıp indirmeli; bu sırada "
    "bütün telefonlar onu görmeli ve görüntüde başka kimse olmamalı. El, her videonun kendi {begin:.0f}-{end:.0f}. saniyeleri içinde "
    "kalkmalı: ilk telefonu başlattıktan sonra en geç {end:.0f} saniye içinde son telefonu da başlatın ve eli kaldırın. Daha geç kalktıysa "
    "yeniden çekmeden, daha uzun bir süreyle deneyin: --window 0 {longer:.0f}",
    "video": "Bu video açılamıyor ya da eksik kopyalanmış. Telefondaki asıl dosyayı USB kablosuyla yeniden aktarın ve komutu yeniden "
    "çalıştırın.",
    "copy": "Kopyayı klasörden çıkarın; her telefondan yalnız bir video kalsın. Asıl videoyu silmeyin.",
    "split": "Program bölünmüş kaydı birleştirmez; telefon başına tek ve kesintisiz bir video gerekir. Aynı telefonla iki kez çektiyseniz "
    "klasörde yalnız iyi olan kaydı bırakın. Telefon uzun kaydı kendisi bölüyorsa 1080p seçin, kaydı kısa tutup yeniden çekin.",
    "short": "Sporcunun duruşunda sorun yok; bu telefonun videosu erken bitiyor. Önce videonun tamamının aktarıldığını denetleyin. Tamamsa "
    "telefon pil, dolu bellek ya da arama yüzünden durmuştur: yeniden çekin ve bütün telefonları son duruştan sonra durdurun. Yeniden "
    "çekmeden denemek için o videoyu klasörden çıkarın; en az iki telefon kalmalı. (Saniyeler {reference} videosunundur.)",
    "given": "Bütün telefonlarda bulunan saniyeleri verin; poomsae'nin bir bölümü eksik kalacaksa yeniden çekin. (Saniyeler {reference} "
    "videosunundur.)",
    "no_board": "Klasöre doğru videoyu koyduğunuzu ve tahtanın iç köşe sayısını denetleyin (--pattern; bir sıradaki kare sayısının bir "
    "eksiğidir). İkisi de doğruysa tahtayı bu telefona da gösterip yeniden çekin.",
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
    "model": "Kayıtta sorun yok; kurulum eksik. " + HOW_TO_GET_MODEL_SOURCE,
    "clip": "Kayıtta sorun yok, yeniden çekmeyin. Diskte yer olduğunu ve klasöre yazılabildiğini denetleyip aynı komutu yeniden çalıştırın.",
    "disk": "Kayıtta sorun yok, yeniden çekmeyin. Bilgisayarda yer açıp aynı komutu yeniden çalıştırın.",
    "performance": "Tahta kaldırıldıktan sonra sporcu hazır duruşunda 3 saniye, son hareketten sonra da 3 saniye hiç kıpırdamadan "
    "durmalı; bütün telefonlar onu baştan ayağa görmeli. Yeniden çekmeden denemek için poomsae'nin başladığı ve bittiği saniyeleri "
    "--performance BAŞLANGIÇ BİTİŞ ile verin ({reference} videosunun saniyeleri).",
}


FOLDER_ADVICE = {
    "too_few_videos": "Her telefonun videosunu bu klasöre koyun ve klasör yolunu denetleyin.",
    "names_alike": "Videoları kısa ve ayrı adlarla yeniden adlandırın, örneğin on-sag.mp4.",
}


class StepFailed(Exception):
    """A refusal together with the step it came from, which decides the advice."""

    def __init__(self, step: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.step = step
        self.code = getattr(cause, "reason", type(cause).__name__)
        self.reason = in_turkish(cause)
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
    parser.add_argument("--read-again", action="store_true", help="Do not use what an earlier attempt read from the same videos")
    parser.add_argument("--model-config", default="config/model_config.yaml")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # a console without Turkish letters must not stop the work
        sys.stdout.reconfigure(errors="replace")
    if not 0.005 <= args.square_size_m <= 0.5:
        parser.error("--square-size-m metre cinsindendir, örneğin 7,5 cm için 0.075")
    if not 0.0 <= args.window[0] < args.window[1]:
        parser.error("--window için 0 <= BAŞLANGIÇ < BİTİŞ olmalı")
    if args.performance and not 0.0 <= args.performance[0] < args.performance[1]:
        parser.error("--performance için 0 <= BAŞLANGIÇ < BİTİŞ olmalı")
    folder = Path(args.videos).resolve()
    try:
        raw_session = session_of_folder(folder)
    except Refusal as exc:
        raise SystemExit(f"\nHİZALAMA YAPILAMADI.\nNeden: {in_turkish(exc)}\nNe yapmalı: {FOLDER_ADVICE[exc.reason]}") from exc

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
        again = "Aynı videolarla yeniden denerseniz okunmuş bölümler yeniden okunmaz; --window değişirse yalnız ilk adım baştan okunur."
        raise SystemExit(f"\nHİZALAMA YAPILAMADI.\nNeden: {exc.reason}{suspects}\nNe yapmalı: {advice}\n{again}") from exc
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        mark_run_failed(paths["root"], raw_session["session_id"], run_id, str(exc))
        raise
    mark_run_completed(paths["root"], raw_session["session_id"], run_id)


def session_of_folder(folder: Path) -> dict:
    """A session with every video of the folder; one video holds hand raise, boards and performance."""
    videos = sorted(path for path in folder.glob("*") if path.suffix.lower() in VIDEO_SUFFIXES)
    if len(videos) < 2:
        raise Refusal(
            "too_few_videos", f"{folder} holds {len(videos)} video(s); one video per phone and at least two phones are needed",
            folder=folder, count=len(videos),
        )  # fmt: skip
    names = [_safe_name(path.stem) for path in videos]
    if len(set(names)) != len(names):
        raise Refusal(
            "names_alike", f"Rename the videos so that their names differ in plain letters and digits: {', '.join(names)}",
            names=", ".join(path.name for path in videos),
        )  # fmt: skip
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


CLIP_STEPS = {DiskFullError: "disk", ClipNotWrittenError: "clip", UnreadableVideo: "video"}


class _Steps:
    """Tells which step runs and writes into the report how long each one took, also when it fails."""

    def __init__(self, path: Path, report: dict) -> None:
        self.path, self.report = path, report
        self.report["step_seconds"] = {}
        self.name, self.begun = None, 0.0

    def begin(self, name: str, title: str) -> None:
        self.end()
        self.name, self.begun = name, time.perf_counter()
        print(title, flush=True)

    def end(self) -> None:
        if self.name is not None:
            seconds = time.perf_counter() - self.begun
            self.report["step_seconds"][self.name] = round(seconds, 1)
            print(f"      {seconds / 60.0:.1f} dakika sürdü", flush=True)
        self.name = None
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.report, indent=2, allow_nan=False), encoding="utf-8")


def _align(args, raw_session: dict, paths: dict[str, Path]) -> None:
    # Beside the runs, not inside one: the next attempt is another run.
    stored = StoredReadings(paths["root"].parents[1] / "stored_readings", reuse=not args.read_again)
    report = {
        "reference_camera": raw_session["cameras"][0]["camera_id"], "start_from_movement": None, "calibration": None,
        "start_refined": None, "readings": stored.report,
    }  # fmt: skip
    steps = _Steps(paths["json"] / "alignment_report.json", report)
    try:
        _run_steps(args, raw_session, paths, stored, steps)
    except StepFailed as exc:
        report["refusal"] = {"step": exc.step, "reason": exc.code, "message": str(exc)}
        raise
    finally:
        steps.end()


def _run_steps(args, raw_session: dict, paths: dict[str, Path], stored: StoredReadings, steps: _Steps) -> None:
    draft = paths["json"] / "session_draft.yaml"
    draft.write_text(yaml.safe_dump(raw_session, sort_keys=False, allow_unicode=True), encoding="utf-8")
    session = load_session(draft)
    names = [camera.camera_id for camera in session.cameras]
    reference = names[0]
    report = steps.report
    print(f"Telefonlar: {', '.join(names)}", flush=True)

    steps.begin("videos", "[0/5] Videolar, boş yer ve tahtanın görünüp görünmediği denetleniyor")
    frame_times = _check_videos(args, session, paths["root"], stored)

    steps.begin("start", "[1/5] Başlama farkları el hareketinden bulunuyor")
    try:
        parts = read_poses(
            session, [tuple(args.window)], 30.0, ROOT / args.model_config, stored=stored, check=_refuse_hidden_athlete
        )
    except ModelSourceMissingError as exc:
        raise StepFailed("model", exc) from exc
    except Refusal as exc:
        raise StepFailed("start", exc) from exc
    save_poses(paths["json"] / "start_time_poses.npz", parts)
    tracks = parts[0]
    try:
        # Two phones that show the same hand raise cannot have started further apart than the part that was read.
        longest_sec = max(float(track.times_sec[-1] - track.times_sec[0]) for track in tracks.values())
        found = offsets_of_part(tracks, None, reference, longest_sec)
    except ValueError as exc:
        raise StepFailed("start", exc) from exc
    report["start_from_movement"] = found
    spans = common_spans(frame_times, found["offsets_sec"])
    report["recorded_sec"] = spans
    print(f"      Telefonların durduğu saniye ({reference} videosuna göre): "
          + ", ".join(f"{name} {end:.1f}" for name, (_, end) in spans.items()), flush=True)
    if args.performance:  # known now, and the boards take long
        _given_performance(args, spans)

    steps.begin("calibration", "[2/5] Kameraların yeri, lensi ve yer düzlemi tahtadan bulunuyor")
    draft.write_text(synced_session(session, draft, found["offsets_sec"]), encoding="utf-8")
    session = load_session(draft)
    config = _calibration_config(args, session, reference)
    board_seen = {}

    def check_with_athlete(cameras: list[CameraCalibration], position_report: dict) -> None:
        """Time and place against each other, before the slow search for the floor."""
        if board_seen and not args.performance:
            _refuse_stopped_before_poomsae(spans, max(board_seen.values()))
        report["calibration"] = position_report
        try:
            offsets, geometry = refine_offsets_with_calibration(
                tracks, {camera.camera_id: camera for camera in cameras}, found["offsets_sec"], reference
            )
        except ValueError as exc:
            raise StepFailed("clock" if isinstance(exc, VideoClockError) else "check", exc) from exc
        # As the session file holds them. The solver's last digits change from run to run, and what is read next
        # would then never be the same reading.
        offsets = {name: round(value, 6) for name, value in offsets.items()}
        report["start_refined"] = {"offsets_sec": offsets, "geometry": geometry}
        report["note"] = "The cameras agree with each other; this is not a comparison with an outside measurement."

    try:
        calibration = calibrate_session(
            session, config, find_floor=True, read_detections=_stored_board_reader(stored, board_seen), check_cameras=check_with_athlete
        )
    except (ValueError, FileNotFoundError) as exc:
        raise StepFailed("calibration", exc) from exc
    report["calibration"] = calibration.report
    cameras = {camera.camera_id: camera for camera in calibration.cameras}
    offsets, geometry = report["start_refined"]["offsets_sec"], report["start_refined"]["geometry"]
    print("[3/5] Zaman ve yer birbiriyle denetlendi (yer düzlemi aranmadan önce)", flush=True)

    steps.begin("performance", "[4/5] Poomsae kısmı bulunuyor ve bütün telefonlarda yeniden denetleniyor")
    spans = report["recorded_sec"] = common_spans(frame_times, offsets)
    window, report["performance"] = _performance(args, session, offsets, spans, calibration.report["last_board_sec"], paths, stored)
    steps.save()
    report["later_check"], moved = _check_performance(args, session, offsets, reference, cameras, window, paths, stored)
    warnings = [text for text in (_shorter_rest(report["performance"]["shorter_rest_sec"]), moved) if text]

    steps.begin("clips", "[5/5] Bütün telefonlardan aynı anda başlayan videolar yazılıyor")
    try:
        clips_session, report["clips"] = write_synchronized_clips(
            session, offsets, window, paths["root"] / "source", frame_times
        )
    except ValueError as exc:
        step = next((step for kind, step in CLIP_STEPS.items() if isinstance(exc, kind)), "performance")
        raise StepFailed(step, exc) from exc
    steps.end()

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
    for warning in warnings:
        print(warning)
    print("Sıradaki komutlar (profil, sonra 3B ve kurallar; ayak boyunu metreyle yazın):")
    print(f'{python} scripts\\create_poomsae_profile.py --session "{clips_session}" --profile-id {profile} --foot-length-m 0.27')
    print(f'{python} -m scripts.run_poomsae_scoring --profile {profile} --process-video --calibration "{cameras_path}"')


def _check_videos(args, session, root: Path, stored: StoredReadings) -> dict[str, np.ndarray]:
    """What shows soon that an attempt cannot succeed, before the hour that the rest takes. Returns every phone's image times.

    A phone that never saw the board is found by reading its video as often as the calibration does, which
    needs many such images. The search ends at the first board, so a good recording costs about a minute.
    """
    videos = {camera.camera_id: camera.video_path for camera in session.cameras}
    try:
        refuse_copies(videos)
    except Refusal as exc:
        raise StepFailed("copy", exc) from exc
    headers: dict[str, VideoHeader] = {}
    for camera in session.cameras:
        try:
            headers[camera.camera_id] = video_header(camera.video_path)
            video_fps(camera.video_path)
        except (ValueError, FileNotFoundError) as exc:
            raise StepFailed("video", exc) from exc
    wanted_sec = args.performance[1] - args.performance[0] if args.performance else 60.0
    needed = clip_bytes(headers.values(), wanted_sec * min(header.fps for header in headers.values()))
    free = shutil.disk_usage(root).free
    if free < KEEP_FREE_BYTES:  # the length of the poomsae is not known yet, but this is too little for any
        raise StepFailed("disk", DiskFullError("disk_empty", f"Only {free / 1e9:.1f} GB are free", free_gb=free / 1e9))
    print(
        f"      Yaklaşık {_expected_minutes(args, headers):.0f} dakika sürer (RTX 4060 dizüstünün 1080p hızıyla); "
        "önceki bir denemede okunan bölümler atlanır.\n"
        f"      {wanted_sec:.0f} saniyelik poomsae için en çok {needed / 1e9:.0f} GB yazılır; {free / 1e9:.0f} GB boş.",
        flush=True,
    )
    _show_older_clips(root)
    if free < needed + KEEP_FREE_BYTES:
        print("UYARI: Boş yer yetmeyebilir ve bu en sonda anlaşılır. Şimdi yer açın; komutu durdurmak gerekmez.", flush=True)

    pattern, sources = tuple(args.pattern), source_files("src.board_reading")

    def shows_board(camera) -> bool:
        def read() -> dict[str, np.ndarray]:
            seconds = first_board_sec(camera.calibration_video_path, pattern, 1.0 / BOARDS_PER_SEC)
            return {"seconds": np.array([] if seconds is None else [seconds], float)}

        settings = {"pattern": pattern, "images_per_sec": BOARDS_PER_SEC}
        return len(stored.get("first_board", camera.calibration_video_path, settings, sources, read)["seconds"]) > 0

    def recording(camera) -> dict[str, np.ndarray]:
        return stored.get("recording", camera.video_path, {}, source_files("src.frame_times"), lambda: read_recording(camera.video_path))

    try:
        with ThreadPoolExecutor(max_workers=min(len(headers), 4)) as readers:
            recordings = dict(zip(headers, readers.map(recording, session.cameras), strict=True))
    except (ValueError, FileNotFoundError) as exc:
        raise StepFailed("video", exc) from exc
    frame_times = {name: arrays["times"] for name, arrays in recordings.items()}
    print("      Video uzunlukları: " + ", ".join(f"{name} {times[-1]:.0f} sn" for name, times in frame_times.items()), flush=True)
    for name, times in frame_times.items():
        if (lost := missing_tail_sec(times, headers[name].frame_count, headers[name].fps)) > 1.0:
            print(f"UYARI: {name} videosunun son {lost:.0f} saniyesi okunamıyor; dosya eksik aktarılmış olabilir.", flush=True)
    try:
        refuse_continued_videos(recordings, videos)
    except Refusal as exc:
        raise StepFailed("split", exc) from exc

    with ThreadPoolExecutor(max_workers=min(len(headers), 4)) as readers:
        shown = dict(zip(headers, readers.map(shows_board, session.cameras), strict=True))
    without = [name for name, seen in shown.items() if not seen]
    if without:
        raise StepFailed("no_board", Refusal(
            "no_board", f"No image of the whole video shows a {pattern[0]}x{pattern[1]} board: {', '.join(without)}",
            columns=pattern[0], rows=pattern[1], names=", ".join(without)))  # fmt: skip
    return frame_times


def _show_older_clips(root: Path) -> None:
    """Every attempt leaves gigabytes; which of them are still needed only the user knows, so nothing is deleted here."""
    found = []
    for run in sorted(path for path in root.parent.iterdir() if path != root):
        for name in ("source", "source" + UNFINISHED_SUFFIX):
            size = sum(path.stat().st_size for path in (run / name).glob("*") if path.is_file())
            if size:
                state = run / "run_state.json"
                whole = name == "source" and state.is_file() and json.loads(state.read_text(encoding="utf-8")).get("status") == "completed"
                found.append((run / name, size, "tamamlanmış hizalama" if whole else "yarıda kalmış deneme, silinebilir"))
    if found:
        print(f"      Önceki denemelerin kesilmiş videoları {sum(size for _, size, _ in found) / 1e9:.1f} GB tutuyor; program silmez:")
        for path, size, kind in found:
            print(f"        {path}  {size / 1e9:.1f} GB ({kind})")


def _expected_minutes(args, headers: dict[str, VideoHeader]) -> float:
    longest = max(headers.values(), key=lambda header: header.seconds)
    window = max(min(args.window[1], longest.seconds) - args.window[0], 0.0)
    images = len(headers) * window * 30.0
    images += len(headers) * CHECKED_SEC * CHECK_FPS
    if not args.performance:  # after the boards, about the last quarter of a recording
        images += 2 * longest.seconds / 4.0 * STILL_FPS
    boards = longest.seconds * (BOARDS_PER_SEC * BOARD_SEC + FLOOR_BOARD_SEC) + 4 * longest.frame_count / READING_SPEED
    clip_sec = args.performance[1] - args.performance[0] if args.performance else min(60.0, longest.seconds)
    clips = clip_sec * min(header.fps for header in headers.values()) / CLIP_SPEED
    return (images / MODEL_SPEED + boards + clips) / 60.0


def _refuse_hidden_athlete(name: str, track) -> None:
    try:
        require_visible_athlete(name, track)
    except ValueError as exc:
        raise StepFailed("start", exc) from exc


def _stored_board_reader(stored: StoredReadings, seen_sec: dict[str, float]):
    """``collect_checkerboard_detections`` that asks the stored readings first; ``seen_sec`` gets each video's last board."""
    sources = source_files("src.board_reading")

    def detections(video_path, **settings) -> tuple[dict[int, tuple[float, np.ndarray]], tuple[int, int]]:
        def read() -> dict[str, np.ndarray]:
            found, size = collect_checkerboard_detections(video_path, **settings)
            return {
                "instants": np.array(list(found), dtype=np.int64),
                "seconds": np.array([seconds for seconds, _ in found.values()], float),
                "corners": np.array([corners for _, corners in found.values()]),
                "size": np.array(size),
            }

        arrays = stored.get("boards", Path(video_path), settings, sources, read)
        if len(arrays["seconds"]):
            seen_sec[str(video_path)] = float(arrays["seconds"].max())
        rows = zip(arrays["instants"], arrays["seconds"], arrays["corners"], strict=True)
        return {int(i): (float(seconds), corners) for i, seconds, corners in rows}, tuple(int(v) for v in arrays["size"])

    return detections


def _given_performance(args, spans: dict[str, tuple[float, float]]) -> tuple[float, float]:
    try:
        return given_performance(tuple(args.performance), spans)
    except Refusal as exc:
        raise StepFailed("given", exc) from exc


def _refuse_stopped_before_poomsae(spans: dict[str, tuple[float, float]], board_sec: float) -> None:
    short = [name for name, (_, end) in spans.items() if end - board_sec < MIN_AFTER_BOARD_SEC]
    if len(short) == len(spans):  # nobody took the board away
        raise StepFailed("performance", Refusal(
            "board_in_view", f"The board was still seen at {board_sec:.1f} s, at the end of the recording", board_sec=board_sec))  # fmt: skip
    if short:
        raise StepFailed("short", Refusal(
            "phone_stopped_before_poomsae", f"Stopped before the poomsae: {', '.join(short)}",
            phones=ends(short, spans), board_sec=board_sec))  # fmt: skip


def _performance(
    args, session, offsets: dict[str, float], spans: dict[str, tuple[float, float]], board_gone_sec: float, paths, stored: StoredReadings
) -> tuple[tuple[float, float], dict]:
    if args.performance:
        window = _given_performance(args, spans)
        return window, {"basis": "given", "last_board_sec": board_gone_sec, "shorter_rest_sec": {}}
    _refuse_stopped_before_poomsae(spans, board_gone_sec)

    def search(names: list[str]) -> tuple[tuple[float, float], list[tuple[float, float]]]:
        pair = replace(session, cameras=[camera for camera in session.cameras if camera.camera_id in names])
        shifts = [offsets[name] for name in names]
        part = max(board_gone_sec - max(shifts), 0.0), min(spans[name][1] for name in names) - min(shifts)
        tracks = read_poses(pair, [part], STILL_FPS, ROOT / args.model_config, stored=stored)
        save_poses(paths["json"] / "performance_poses.npz", tracks)
        return find_performance(tracks[0], offsets, board_gone_sec)

    names = [camera.camera_id for camera in session.cameras]
    pair = names[:2]
    try:
        window, periods = search(pair)
    except Refusal as exc:
        # One of the two may have stopped too early. Two that went on longer then tell where the poomsae ended.
        longest = sorted(names, key=lambda name: -spans[name][1])[:2]
        short_end, long_end = (min(spans[name][1] for name in some) for some in (pair, longest))
        if long_end - short_end > 1.0:
            try:
                window, periods = search(sorted(longest, key=names.index))
            except Refusal:
                raise StepFailed("performance", exc) from exc
        elif exc.values["times"] == 1 and (longer := max(end for _, end in spans.values()) - short_end) > 1.0:
            short = [name for name in names if spans[name][1] <= short_end + 1.0]
            raise StepFailed("short", Refusal(
                "phone_stopped_during_search", f"The end of the poomsae is not in the video of: {', '.join(short)}",
                phones=ends(short, spans), longer_sec=longer)) from exc  # fmt: skip
        else:
            raise StepFailed("performance", exc) from exc
    try:
        window, shorter = shared_performance(window, (periods[0][1], periods[-1][0]), spans)
    except Refusal as exc:
        raise StepFailed("short", exc) from exc
    return window, {
        "basis": "standing_still", "last_board_sec": board_gone_sec, "standing_still_sec": periods, "shorter_rest_sec": shorter,
    }  # fmt: skip


def _shorter_rest(shorter_sec: dict[str, float]) -> str | None:
    if not shorter_sec:
        return None
    listing = ", ".join(f"{name} {seconds:.1f} sn" for name, seconds in shorter_sec.items())
    return (
        f"UYARI: Baştaki ya da sondaki duruş bütün telefonlarda tam değil ({listing} eksik); videolar o kadar kısa kesildi. "
        "Hareketlerin hepsi görünüyor. Bir daha telefonları son duruştan birkaç saniye sonra durdurun."
    )


def _check_performance(
    args, session, offsets: dict[str, float], reference: str, cameras: dict[str, CameraCalibration],
    window: tuple[float, float], paths, stored: StoredReadings,
) -> tuple[dict, str | None]:  # fmt: skip
    """Whether phones and clocks are at the end of the poomsae what they were at the hand raise and the boards."""
    part = max(window[0], window[1] - CHECKED_SEC), window[1]
    try:
        tracks = read_poses(session, [part], CHECK_FPS, ROOT / args.model_config, offsets_sec=offsets, stored=stored)
    except Refusal as exc:
        raise StepFailed("later", exc) from exc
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
    shifted = {tuple(pair["cameras"]): pair for pair in consistency["pairs"] if not pair["passed"]}
    if not shifted:
        return report, None
    listing = ", ".join(
        f"{first}-{second} {abs(pair['signed_median_px']):.1f} piksel, sınır {pair['limit_px']:.1f}"
        for (first, second), pair in shifted.items()
    )
    return report, (
        f"UYARI: Telefonlar poomsae'nin sonunda tahtadaki yerlerine tam uymuyor ({listing}). "
        f"Şüpheli telefon: {' ya da '.join(suspected_cameras(shifted))}. "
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


if __name__ == "__main__":
    main()
