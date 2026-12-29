from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import board_reading
from src import camera_calibration as cc

PATTERN = (9, 6)
SQUARE_M = 0.08
# Four different phones: image size, focal length in pixels, lens distortion, frame rate, start in seconds.
PHONES = {
    "p1": ((1920, 1080), 1450.0, (0.10, -0.22, 0.0005, -0.0004, 0.0), 60.0, 0.0),
    "p2": ((1920, 1080), 1620.0, (0.05, -0.10, 0.0, 0.0008, 0.0), 59.94, 0.313),
    "p3": ((1280, 720), 1010.0, (-0.06, 0.05, -0.0006, 0.0, 0.0), 60.0, 0.847),
    "p4": ((3840, 2160), 3050.0, (0.14, -0.35, 0.0003, 0.0003, 0.1), 30.0, 1.206),
}
BOARD = cc.checkerboard_object_points(PATTERN, SQUARE_M)
BOARD_CENTRE = BOARD.mean(axis=0)


def _intrinsic(name: str) -> np.ndarray:
    (width, height), focal, _, _, _ = PHONES[name]
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def _standing_at(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """World to camera for a phone 5 m from the athlete's place, looking at it."""
    angle = np.radians(angle_deg)
    centre = np.array([5.0 * np.sin(angle), -1.3, -5.0 * np.cos(angle)])
    forward = np.array([0.0, -1.0, 0.0]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    return rotation, -rotation @ centre


def _project(name: str, rotation: np.ndarray, translation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    points, _ = cv2.projectPoints(
        BOARD, cv2.Rodrigues(rotation)[0], translation, _intrinsic(name), np.array(PHONES[name][2])
    )
    return (points + rng.normal(0.0, 0.1, points.shape)).astype(np.float32)


def _recorded_views(
    angles: dict[str, float], groups: list[tuple[str, ...]], carried: set[int] = frozenset(), views_per_group: int = 6
) -> dict[str, dict[int, tuple[float, np.ndarray]]]:
    """Close views of every phone alone, then boards that only the phones of one group see."""
    rng = np.random.default_rng(7)
    views: dict[str, dict[int, tuple[float, np.ndarray]]] = {name: {} for name in angles}
    instant = 0
    for name in angles:
        (width, _), focal, _, _, _ = PHONES[name]
        for _ in range(12):
            depth = 0.8 * focal / (0.6 * width)
            tilt = cv2.Rodrigues(np.radians(rng.uniform(-30.0, 30.0, 3)))[0]
            middle = np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.05, 0.05), depth])
            views[name][instant] = (instant / 6.0, _project(name, tilt, middle - tilt @ BOARD_CENTRE, rng))
            instant += 1
    shared_index = 0
    for _ in range(views_per_group):
        for group in groups:
            facing = np.degrees(np.angle(sum(np.exp(1j * np.radians(angles[name])) for name in group)))
            turn = cv2.Rodrigues(np.array([0.0, np.radians(-facing + rng.uniform(-10.0, 10.0)), 0.0]))[0]
            tilt = cv2.Rodrigues(np.radians([rng.uniform(-20.0, 20.0), 0.0, rng.uniform(-15.0, 15.0)]))[0]
            place = np.array([rng.uniform(-0.9, 0.9), rng.uniform(-1.5, -0.8), rng.uniform(-0.9, 0.9)])
            for name in group:
                moved = place + (rng.normal(0.0, 0.15, 3) if shared_index in carried else 0.0)
                rotation, translation = _standing_at(angles[name])
                board = rotation @ turn @ tilt
                shift = rotation @ (moved - turn @ tilt @ BOARD_CENTRE) + translation
                views[name][instant] = (instant / 6.0, _project(name, board, shift, rng))
            shared_index += 1
            instant += 1
    return views


def _calibrate(monkeypatch: pytest.MonkeyPatch, views: dict, **kwargs) -> cc.MultiviewCalibration:
    monkeypatch.setattr(cc, "video_fps", lambda name: PHONES[name][3])
    monkeypatch.setattr(
        cc, "collect_checkerboard_detections", lambda video_path, **_: (views[video_path], PHONES[video_path][0])
    )
    return cc.calibrate_multiview_cameras({name: name for name in views}, {}, PATTERN, SQUARE_M, **kwargs)


def _position_errors_mm(calibrations: list, angles: dict[str, float], reference: str) -> list[float]:
    first_rotation, first_translation = _standing_at(angles[reference])
    errors = []
    for calibration in calibrations:
        rotation, translation = _standing_at(angles[calibration.camera_id])
        true_centre = first_rotation @ (-rotation.T @ translation) + first_translation
        centre = cc._camera_center_world(calibration.rotation_vector, calibration.translation_vector)
        errors.append(float(np.linalg.norm(centre - true_centre) * 1000.0))
    return errors


AROUND = {"p1": -135.0, "p2": -45.0, "p3": 45.0, "p4": 135.0}


def test_phones_around_the_athlete_are_linked_by_boards_only_two_of_them_see(monkeypatch) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])

    result = _calibrate(monkeypatch, views, reference_camera_id="p2")

    calibrations, report = result.cameras, result.report
    assert result.source_to_analysis is None

    assert [calibration.camera_id for calibration in calibrations] == list(views)
    assert [calibration.image_size for calibration in calibrations] == [PHONES[name][0] for name in views]
    assert np.allclose(calibrations[1].translation_vector, 0.0)
    assert max(_position_errors_mm(calibrations, AROUND, "p2")) < 15.0
    for calibration in calibrations:
        assert calibration.intrinsic_matrix[0, 0] == pytest.approx(PHONES[calibration.camera_id][1], rel=0.005)
    assert report["shared_views_by_pair"]["p2-p1"] == 6
    assert report["shared_views_by_pair"]["p1-p4"] == 0


def test_boards_caught_while_carried_do_not_move_the_cameras(monkeypatch) -> None:
    pairs = [("p1", "p2"), ("p2", "p3"), ("p3", "p4"), ("p4", "p1")]
    views = _recorded_views(AROUND, pairs, carried={1, 6, 11, 16}, views_per_group=6)

    result = _calibrate(monkeypatch, views)

    assert result.report["rejected_board_views"] >= 4
    assert max(_position_errors_mm(result.cameras, AROUND, "p1")) < 15.0


def test_a_phone_that_shares_no_board_is_named(monkeypatch) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3")])

    with pytest.raises(ValueError, match="Not linked to p1 .*: p4"):
        _calibrate(monkeypatch, views)


def test_contradictory_positions_are_refused(monkeypatch) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")], carried=set(range(18)))
    monkeypatch.setattr(cc, "_inconsistent_instants", lambda *_: set())

    with pytest.raises(ValueError, match="disagree|could not be solved"):
        _calibrate(monkeypatch, views)


def _add_floor_boards(views: dict, places: list[tuple[float, float, float]], lifted_edge_deg: float = 0.0) -> list[float]:
    """Boards lying on the floor (y = 0) at (x, z, turn); the last one may lie on something."""
    rng = np.random.default_rng(3)
    first = 6 + max(max(found) for found in views.values())
    times = []
    for number, (x, z, turn_deg) in enumerate(places):
        flat = cv2.Rodrigues(np.array([0.0, np.radians(turn_deg), 0.0]))[0] @ cv2.Rodrigues(np.array([np.pi / 2, 0, 0]))[0]
        if number == len(places) - 1:
            flat = cv2.Rodrigues(np.radians([lifted_edge_deg, 0.0, 0.0]))[0] @ flat
        instant = first + 6 * number
        for name, found in views.items():
            rotation, translation = _standing_at(AROUND[name])
            shift = rotation @ (np.array([x, 0.0, z]) - flat @ BOARD_CENTRE) + translation
            found[instant] = (instant / 6.0, _project(name, rotation @ flat, shift, rng))
        times.append(instant / 6.0)
    return times


FLOOR_PLACES = [(0.0, 0.0, 20.0), (-0.8, 0.6, -35.0), (0.7, -0.7, 75.0)]


@pytest.mark.parametrize("reference", ["p1", "p3"])
def test_boards_on_the_floor_give_the_up_direction_and_height(monkeypatch, reference) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])
    times = _add_floor_boards(views, FLOOR_PLACES)

    result = _calibrate(monkeypatch, views, reference_camera_id=reference, floor_times_sec=times)

    transform = result.source_to_analysis
    reference_rotation, _ = _standing_at(AROUND[reference])
    true_up = reference_rotation @ np.array([0.0, -1.0, 0.0])
    assert np.degrees(np.arccos(transform[2, :3] @ true_up)) < 0.2
    assert np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3))
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1.0)
    # The reference camera looks along +y, and every phone stands 1.3 m above the floor.
    assert transform[0, 2] == pytest.approx(0.0, abs=1e-9)
    assert transform[1, 2] > 0.0
    for camera in result.cameras:
        centre = cc._camera_center_world(camera.rotation_vector, camera.translation_vector)
        assert (transform @ [*centre, 1.0])[2] == pytest.approx(1.3, abs=0.02)
    assert result.report["floor"]["boards"] == 3


def test_a_floor_board_that_does_not_lie_flat_is_refused(monkeypatch) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])
    times = _add_floor_boards(views, FLOOR_PLACES, lifted_edge_deg=12.0)

    with pytest.raises(ValueError, match="do not lie in one plane"):
        _calibrate(monkeypatch, views, floor_times_sec=times)


def test_a_floor_time_without_a_board_is_named(monkeypatch) -> None:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])

    with pytest.raises(ValueError, match="floor board at 500.00s is seen by 0"):
        _calibrate(monkeypatch, views, floor_times_sec=[500.0])


def _resting_boards(views: dict, places: list[tuple[float, float, float]], height_m: float = 0.0, seconds: int = 3) -> tuple[dict, list]:
    """Floor scan: one reading per second of boards that rest flat at every place."""
    rng = np.random.default_rng(5)
    scan = {name: {} for name in views}
    first = 200
    spans = []
    for x, z, turn_deg in places:
        flat = cv2.Rodrigues(np.array([0.0, np.radians(turn_deg), 0.0]))[0] @ cv2.Rodrigues(np.array([np.pi / 2, 0, 0]))[0]
        for instant in range(first, first + seconds):
            for name in views:
                rotation, translation = _standing_at(AROUND[name])
                shift = rotation @ (np.array([x, -height_m, z]) - flat @ BOARD_CENTRE) + translation
                scan[name][instant] = (float(instant), _project(name, rotation @ flat, shift, rng))
        spans.append((first, first + seconds - 1))
        first += seconds + 3
    return scan, spans


def _calibrate_and_find_floor(monkeypatch, scan: dict) -> cc.MultiviewCalibration:
    views = _recorded_views(AROUND, [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])
    monkeypatch.setattr(cc, "video_fps", lambda name: PHONES[name][3])
    monkeypatch.setattr(
        cc,
        "collect_checkerboard_detections",
        lambda video_path, floor_times_sec, **_: (
            (scan if floor_times_sec is None else views)[video_path], PHONES[video_path][0]
        ),
    )
    return cc.calibrate_multiview_cameras({name: name for name in views}, {}, PATTERN, SQUARE_M, find_floor=True)


def test_the_floor_is_found_without_being_told_when_the_board_lay_on_it(monkeypatch) -> None:
    scan, spans = _resting_boards(AROUND, FLOOR_PLACES)
    # Boards still being carried, one of them held flat and still at waist height.
    held, _ = _resting_boards(AROUND, [(0.3, 0.2, 10.0)], height_m=0.9)
    for name in scan:
        scan[name] |= {instant - 50: (seconds - 50.0, corners) for instant, (seconds, corners) in held[name].items()}
    found = []
    search = cc.find_floor_board_times
    monkeypatch.setattr(cc, "find_floor_board_times", lambda *args: found.extend(search(*args)) or found)

    result = _calibrate_and_find_floor(monkeypatch, scan)

    assert len(found) == 3
    assert all(start <= seconds <= end for seconds, (start, end) in zip(found, spans, strict=True))
    assert result.report["last_board_sec"] == spans[-1][1]
    true_up = _standing_at(AROUND["p1"])[0] @ np.array([0.0, -1.0, 0.0])
    assert np.degrees(np.arccos(result.source_to_analysis[2, :3] @ true_up)) < 0.2
    assert result.report["floor"]["reference_camera_height_m"] == pytest.approx(1.3, abs=0.02)


def test_one_flat_board_alone_is_not_taken_for_the_floor(monkeypatch) -> None:
    scan, _ = _resting_boards(AROUND, FLOOR_PLACES[:1])
    with pytest.raises(ValueError, match="rested flat at 1 place"):
        _calibrate_and_find_floor(monkeypatch, scan)


def test_boards_on_a_table_are_not_the_floor_when_another_board_was_lower(monkeypatch) -> None:
    scan, _ = _resting_boards(AROUND, FLOOR_PLACES[:2], height_m=0.75)
    lower, _ = _resting_boards(AROUND, FLOOR_PLACES[2:], height_m=0.2)
    for name in scan:
        scan[name] |= {instant + 50: (seconds + 50.0, corners) for instant, (seconds, corners) in lower[name].items()}
    with pytest.raises(ValueError, match="The floor was not found"):
        _calibrate_and_find_floor(monkeypatch, scan)


def _board_image(square_px: int, quarter_turns: int = 0) -> np.ndarray:
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    image = np.full(((rows + 2) * 24, (cols + 2) * 24), 235, np.uint8)
    for row in range(rows):
        for col in range(cols):
            if (row + col) % 2 == 0:
                image[(row + 1) * 24 : (row + 2) * 24, (col + 1) * 24 : (col + 2) * 24] = 25
    size = (image.shape[1] * square_px // 24, image.shape[0] * square_px // 24)
    small = np.rot90(cv2.resize(image, size, interpolation=cv2.INTER_AREA), quarter_turns)
    canvas = np.full((480, 640), 120, np.uint8)
    canvas[100 : 100 + small.shape[0], 150 : 150 + small.shape[1]] = small
    return canvas


def test_small_distant_squares_keep_their_own_corners() -> None:
    corners = board_reading.detect_checkerboard(_board_image(10), PATTERN).reshape(6, 9, 2)

    expected = np.stack(np.meshgrid(np.arange(9), np.arange(6)), axis=-1) * 10.0 + [150 + 19.5, 100 + 19.5]
    assert np.abs(corners - expected).max() < 0.5


def test_a_board_seen_at_a_low_angle_on_the_floor_is_found() -> None:
    upright = _board_image(24)[100:316, 150:438]
    flat = np.full((480, 640), 120, np.uint8)
    flat[200:236, 150:438] = cv2.resize(upright, (288, 36), interpolation=cv2.INTER_AREA)

    corners = board_reading.detect_floor_board(flat, PATTERN)

    assert board_reading.detect_checkerboard(flat, PATTERN) is None
    expected = np.stack(np.meshgrid(np.arange(9) * 24.0, np.arange(6) * 4.0), axis=-1) + [150 + 47.5, 200 + 7.5]
    assert np.abs(corners.reshape(6, 9, 2) - expected).max() < 0.5


def test_upside_down_board_is_numbered_from_the_same_square() -> None:
    upright = board_reading.detect_checkerboard(_board_image(16), PATTERN).reshape(-1, 2)
    upside_down = board_reading.detect_checkerboard(_board_image(16, quarter_turns=2), PATTERN).reshape(-1, 2)

    assert upright[0, 0] < upright[-1, 0]
    assert upside_down[0, 0] > upside_down[-1, 0]


def test_every_phone_is_read_at_the_same_instants(monkeypatch) -> None:
    def frames(name: str, stride: int = 1):
        _, _, _, fps, _ = PHONES[name]
        for index in range(int(4 * fps)):
            yield index, index / fps, np.zeros((4, 4, 3), np.uint8)

    monkeypatch.setattr(board_reading, "iter_video_frames", frames)
    monkeypatch.setattr(board_reading, "video_fps", lambda name: PHONES[name][3])
    monkeypatch.setattr(board_reading, "detect_checkerboard", lambda gray, pattern: np.zeros((54, 1, 2), np.float32))
    interval = 10 / 30.0

    views = {
        name: board_reading.collect_checkerboard_detections(name, PATTERN, interval, start_sec=phone[4])[0]
        for name, phone in PHONES.items()
    }

    shared = set.intersection(*(set(found) for found in views.values()))
    assert len(shared) >= 7
    for name, found in views.items():
        for instant, (seconds, _) in found.items():
            assert abs(seconds - instant * interval) <= 0.5 / PHONES[name][3] + 1e-9
    assert cc.shared_board_instants(views) == sorted(
        instant for instant in set().union(*views.values()) if sum(instant in found for found in views.values()) >= 2
    )
    assert len(cc.shared_board_instants(views, sync_tolerance_sec=1e-6)) < len(cc.shared_board_instants(views))


def test_a_long_board_recording_is_solved_with_an_even_share_of_every_camera_pair() -> None:
    views = 600
    seen = np.zeros((4, views), dtype=bool)
    seen[0, :300] = seen[1, :400] = True
    seen[2, 300:] = seen[3, 400:] = True
    seen[3, [5, 295]] = True  # two phones that hardly ever see the board together

    chosen = cc._spread_over_pairs(seen, limit=120, minimum=3)

    assert len(chosen) <= 120 and np.all(np.diff(chosen) > 0)
    assert {0, 5, 295, 599} <= set(chosen)
    for first, second in ((0, 1), (1, 2), (2, 3)):
        assert np.count_nonzero(seen[first, chosen] & seen[second, chosen]) >= 20
    assert len(cc._spread_over_pairs(seen[:, :120], limit=120, minimum=3)) == 120
