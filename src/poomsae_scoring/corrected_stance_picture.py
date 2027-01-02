"""Pictures of a corrected stance example: on the video frame, from the side and from above.

Blue solid lines are the measured pose, orange dashed ones the computed example, so colour is
never the only difference. Each picture says that the dashed body is computed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon

from src.camera_calibration import CalibrationBundle, camera_centres_in_analysis
from src.coordinate_system import require_source_to_analysis, transform_points
from src.crossview_pose2d_feedback import project_source_point_distorted
from src.data_structures import COCO_BODY_JOINTS
from src.poomsae_scoring.corrected_stance import HIPS, LEG, LOWER_BODY, OTHER, SHOULDERS, SIDES, SOLE, UP, CorrectedStance

MEASURED, EXAMPLE, QUIET = "#1f5fa8", "#c94f00", "#4d5b61"
DASHES = (0, (3.0, 1.6))
HEAD = tuple(COCO_BODY_JOINTS[name] for name in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"))
ARMS = {side: tuple(COCO_BODY_JOINTS[f"{side}_{part}"] for part in ("shoulder", "elbow", "wrist")) for side in OTHER}
LINES = (SHOULDERS, HIPS, *((ARMS[side][0], LEG[side][0]) for side in OTHER),
         *(pair for side in OTHER for chain in (ARMS[side], LEG[side]) for pair in zip(chain, chain[1:], strict=False)))
SHOWN = sorted({joint for line in LINES for joint in line} | LOWER_BODY | set(HEAD))
PANEL_INCHES = (4.8, 6.0)
AREA = (0.02, 0.075, 0.96, 0.855)  # of the panel: left, bottom, width, height
AREA_SHAPE = PANEL_INCHES[0] * AREA[2] / (PANEL_INCHES[1] * AREA[3])
TITLES = {"frame": "Videoda", "side": "Yandan", "above": "Üstten, ayaklar"}


def draw_corrected_stance(
    stance: CorrectedStance, folder: Path, calibration: CalibrationBundle | None, read_frame: Callable[[str, int], np.ndarray | None],
) -> list[dict[str, str]]:
    """Write the pictures of one drawn example. Without a calibration there is none on the video frame."""
    name = f"{stance.report['movement_id']}_{stance.report['rule_id']}"
    figures = {"side": _from_the_side(stance), "above": _from_above(stance)}
    camera = None if calibration is None else _side_camera(stance, calibration)
    if calibration is not None and camera is not None:
        image = read_frame(camera, int(stance.report["frame"]))
        if image is not None:
            figures = {"frame": _on_the_frame(stance, image, calibration, camera), **figures}
    folder.mkdir(parents=True, exist_ok=True)
    pictures = []
    for view, figure in figures.items():
        path = folder / f"{name}_{view}.{'jpg' if view == 'frame' else 'png'}"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")
        figure.savefig(path)
        pictures.append({"view": view, "title": TITLES[view], "file": path.name})
    return pictures


def _side_camera(stance: CorrectedStance, calibration: CalibrationBundle) -> str | None:
    """The camera that looks most across the movement direction."""
    body = np.nanmean(stance.measured[list(HIPS)], axis=0)
    views = {}
    for camera, centre in zip(calibration.calibrations, camera_centres_in_analysis(calibration), strict=True):
        look = (body - centre) * [1.0, 1.0, 0.0]
        views[camera] = abs(float(look @ stance.forward)) / max(float(np.linalg.norm(look)), 1e-9)
    return min(views, key=views.__getitem__) if views else None


# --- the three views --------------------------------------------------------------


def _panel(title: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=PANEL_INCHES, dpi=100, facecolor="white")
    axes = figure.add_axes(AREA)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)
    figure.text(0.5, 0.985, title, ha="center", va="top", fontsize=17, weight="bold", color="#1c2529")
    figure.text(0.5, 0.015, "Kesik çizgi: hesaplanmış örnek, ölçüm değil", ha="center", va="bottom", fontsize=13, color=EXAMPLE)
    return figure, axes


def _on_the_frame(stance: CorrectedStance, image: np.ndarray, calibration: CalibrationBundle, camera: str) -> Figure:
    chosen = calibration.calibrations[camera]
    to_source = np.linalg.inv(require_source_to_analysis(calibration.metadata))
    size = np.asarray([image.shape[1] / chosen.image_size[0], image.shape[0] / chosen.image_size[1]])

    def place(body: np.ndarray) -> np.ndarray:
        placed = np.full((len(body), 2), np.nan)
        placed[SHOWN] = [project_source_point_distorted(point, chosen) * size for point in transform_points(body[SHOWN], to_source)]
        return placed

    figure, axes = _panel(TITLES["frame"])
    both = np.vstack([place(stance.measured), place(stance.example)])
    both = both[np.isfinite(both).all(axis=1)]
    low, high = both.min(axis=0), both.max(axis=0)
    pad = 0.07 * float(high[1] - low[1])
    axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="bilinear", aspect="auto")
    _bodies(axes, stance, place, head=False)
    _view(axes, low - pad, high + pad)
    axes.invert_yaxis()
    axes.set_facecolor("#1c2529")  # where the picture ends
    return figure


def _from_the_side(stance: CorrectedStance) -> Figure:
    place = _centimetres(stance, lambda body, origin: np.stack([(body - origin) @ stance.forward, (body - origin) @ UP], axis=1))
    figure, axes = _panel(TITLES["side"])
    _bodies(axes, stance, place, head=True)
    axes.axhline(0.0, color=QUIET, lw=1.2, zorder=1)
    both = np.vstack([place(stance.measured)[SHOWN], place(stance.example)[SHOWN]])
    _view(axes, np.nanmin(both, axis=0) - (14.0, 8.0), np.nanmax(both, axis=0) + (14.0, 16.0))
    axes.annotate("", (0.66, 0.985), (0.34, 0.985), xycoords="axes fraction", arrowprops={"arrowstyle": "-|>", "color": QUIET, "lw": 1.6})
    return figure


def _from_above(stance: CorrectedStance) -> Figure:
    """The movement goes up; the length is read between the lines."""
    report = stance.report
    right = np.cross(stance.forward, UP)
    place = _centimetres(stance, lambda body, origin: np.stack([(body - origin) @ right, (body - origin) @ stance.forward], axis=1))
    figure, axes = _panel(TITLES["above"])
    measured, example, front = place(stance.measured), place(stance.example), report["front_foot"]
    for side in OTHER:
        axes.add_patch(Polygon(measured[list(SOLE[side])], closed=True, fc=MEASURED, ec=MEASURED, lw=2.0, alpha=0.85, zorder=5))
    axes.add_patch(Polygon(example[list(SOLE[front])], closed=True, fc="none", ec=EXAMPLE, ls="--", hatch="////", lw=2.4, zorder=6))
    foot = 100.0 * report["foot_length_m"]
    lines = [value * foot for value in report["limits_foot_lengths"]]
    target = report["target_foot_lengths"] * foot
    soles = np.vstack([measured[sorted(LOWER_BODY)], example[sorted(LOWER_BODY)]])
    low = soles.min(axis=0) - (20.0, 12.0)
    _view(axes, low, np.maximum(soles.max(axis=0), (-np.inf, target if report["limit_is_error_picture"] else lines[1])) + (34.0, 16.0))
    far, top = axes.get_xlim()[1] - 1.0, axes.get_ylim()[1]
    marks = [(0.0, "arkadaki başparmak" if report["limit_is_error_picture"] else "arkadaki topuk", ":", QUIET)]
    if report["limit_is_error_picture"]:
        marks += [(target, f"{_number(report['target_foot_lengths'])} ayak boyu (kaynak)", "-.", "black")]
        marks += [(line, f"{_number(value)} (hata resmi)", ":", "black")
                  for line, value in zip(lines, report["limits_foot_lengths"], strict=True) if line < top]
    else:
        marks += [(line, f"{_number(value)} ayak boyu", "-.", "black") for line, value in zip(lines, report["limits_foot_lengths"], strict=True)]
        axes.axhspan(*lines, color="black", alpha=0.07, zorder=0)
    for height, words, style, color in marks:
        axes.axhline(height, color=color, lw=1.5, ls=style, zorder=2)
        axes.text(far, height + 0.8, words, ha="right", va="bottom", fontsize=13, color=color, zorder=9)
    toe, moved = measured[SOLE[front][1]], example[SOLE[front][1]]
    beside = float(np.vstack([measured, example])[list(SOLE[front]), 0].min()) - 7.0  # the words of the lines stand on the right
    axes.annotate("", (beside, moved[1]), (beside, toe[1]), arrowprops={"arrowstyle": "-|>", "color": EXAMPLE, "lw": 2.4}, zorder=7)
    middle = (toe[1] + moved[1]) / 2.0
    axes.text(beside - 1.5, middle, f"{abs(100.0 * report['foot_shift_m']):.0f} cm", color=EXAMPLE, fontsize=17, weight="bold", ha="right", va="bottom", zorder=9)
    axes.text(beside - 1.5, middle - 0.5, f"± {100.0 * report['foot_shift_allowance_m']:.0f} cm", color=EXAMPLE, fontsize=13,
              ha="right", va="top", zorder=9, bbox={"fc": "white", "ec": "none", "pad": 0.8})
    for side, words in ((front, "ön"), (OTHER[front], "arka")):
        heel = measured[SOLE[side][0]]
        axes.text(heel[0], heel[1] - 2.0, f"{words} ({SIDES[side]})", ha="center", va="top", fontsize=13, color=MEASURED, zorder=9,
                  bbox={"fc": "white", "ec": "none", "pad": 0.8})
    return figure


# --- drawing helpers --------------------------------------------------------------


def _number(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def _centimetres(stance: CorrectedStance, flatten: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Centimetres from the point of the rear foot the rule measures from, on the floor."""
    rear = OTHER[stance.report["front_foot"]]
    point = stance.measured[SOLE[rear][1 if stance.report["limit_is_error_picture"] else 0]]
    floor = float(stance.measured[[joint for side in OTHER for joint in SOLE[side]], 2].min()) - 0.01
    origin = np.asarray([point[0], point[1], floor])
    return lambda body: 100.0 * flatten(body, origin)


def _view(axes: Axes, low: np.ndarray, high: np.ndarray) -> None:
    """Show at least this rectangle, with one length the same in both directions."""
    middle, size = (low + high) / 2.0, high - low
    height = max(float(size[1]), float(size[0]) / AREA_SHAPE)
    axes.set_xlim(middle[0] - height * AREA_SHAPE / 2.0, middle[0] + height * AREA_SHAPE / 2.0)
    axes.set_ylim(middle[1] - height / 2.0, middle[1] + height / 2.0)


def _bodies(axes: Axes, stance: CorrectedStance, place: Callable[[np.ndarray], np.ndarray], *, head: bool) -> None:
    """The measured body, and over it whatever the example moved; the front leg is drawn strongest."""
    measured, example = place(stance.measured), place(stance.example)
    moved = np.linalg.norm(stance.example - stance.measured, axis=1) > 0.004
    front = {*LEG[stance.report["front_foot"]][1:], *SOLE[stance.report["front_foot"]]}

    def line(points: np.ndarray, pair: tuple[int, int], width: float, **style: Any) -> None:
        if np.isfinite(points[list(pair)]).all():
            around = [effects.Stroke(linewidth=width + 2.2, foreground="white", alpha=0.9), effects.Normal()]
            axes.plot(*points[list(pair)].T, lw=width, path_effects=around, **style)

    for pair in LINES:
        line(measured, pair, 3.0, color=MEASURED, zorder=5, solid_capstyle="round")
        if moved[list(pair)].any():
            strong = bool(front & set(pair))
            line(example, pair, 3.6 if strong else 1.8, color=EXAMPLE, ls=DASHES, zorder=7 if strong else 4)
    for side in OTHER:
        sole = list(SOLE[side])
        if np.isfinite(measured[sole]).all():
            axes.add_patch(Polygon(measured[sole], closed=True, fc=MEASURED, ec=MEASURED, alpha=0.85, lw=2.0, zorder=5))
        if moved[sole].any() and np.isfinite(example[sole]).all():
            axes.add_patch(Polygon(example[sole], closed=True, fc="none", ec=EXAMPLE, ls="--", lw=2.4, zorder=8))
    knee_and_ankle = LEG[stance.report["front_foot"]][1:]
    axes.plot(*example[list(knee_and_ankle)].T, "s", color="white", mec=EXAMPLE, ms=7.0, mew=2.0, zorder=8)
    if head and np.isfinite(stance.measured[list(HEAD)]).all():
        for points, color, style, width in ((measured, MEASURED, "-", 2.4), (example, EXAMPLE, DASHES, 1.6)):
            axes.add_patch(Circle(points[list(HEAD)].mean(axis=0), 10.0, fc="none", ec=color, ls=style, lw=width, zorder=4))
