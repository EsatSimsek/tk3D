"""A synthetic Taegeuk 1 athlete for the rule tests, corrected to what the sources describe.

The athlete of the segmentation bench is crude (bent wrists, no re-chambered kick,
stances of the wrong length). ``Ideal`` corrects it, and its editing methods let a test
put in one error at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.poomsae_scoring.direction_reference import load_direction_reference_config
from src.poomsae_scoring import (
    derive_athlete_local_direction_reference,
    load_poomsae_spec,
)
from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline, detect_automatic_segments
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance
from src.poomsae_scoring.technique_rules import evaluate_technique_rules

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
PROFILE_PATH = ROOT / "config" / "scoring" / "engineering" / "athlete_direction_reference_v1.yaml"
UP = np.asarray([0.0, 0.0, 1.0])
OTHER = {"left": "right", "right": "left"}
SIGN = {"left": -1.0, "right": 1.0}
ARM = {"left": (5, 7, 9, 91), "right": (6, 8, 10, 112)}  # shoulder, elbow, wrist, first hand point
LEG = {"left": (11, 13, 15), "right": (12, 14, 16)}
FOOT = {"left": (15, 17, 18, 19), "right": (16, 20, 21, 22)}  # ankle, big toe, small toe, heel
BROWS = slice(40, 50)
UPPER_BODY = [*range(11), *range(23, 133)]


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def turn(vectors: np.ndarray, degrees: float, axis: np.ndarray) -> np.ndarray:
    """Rodrigues rotation about one axis per row."""
    angle = np.radians(degrees)
    along = np.sum(vectors * axis, axis=-1, keepdims=True) * axis
    return vectors * np.cos(angle) + np.cross(axis, vectors) * np.sin(angle) + along * (1.0 - np.cos(angle))


class Ideal:
    """A segmented synthetic Taegeuk 1 that does what the sources describe."""

    def __init__(self, scenario: Scenario = Scenario("ideal", seed=3)) -> None:
        self.spec = load_poomsae_spec(SPEC_PATH)
        self.movements = {item["movement_id"]: item for item in self.spec["movements"]}
        data = generate_performance(self.spec["movements"], scenario)
        self.points, self.fps = data["points"], data["fps"]
        detected = detect_automatic_segments(
            self.points, fps=self.fps, movements=self.spec["movements"], quality=data["quality"]
        )
        self.timeline = build_segmentation_timeline(
            {**detected, "frame_count": data["frame_count"], "fps": self.fps}, self.spec, timeline_id="ideal",
            source_binding={"session_id": "synthetic", "run_id": "synthetic",
                            "pose_file": "outputs/synthetic/pose.json", "pose_file_sha256": "a" * 64},
        )
        self.segments = {item["movement_id"]: item for item in self.timeline["segments"]}
        self.foot = float(np.median(np.linalg.norm(self.points[:, 17] - self.points[:, 19], axis=1)))
        self._correct()

    # --- frames and sides ---

    def ready(self) -> slice:
        return slice(0, self.segments["M01"]["start_frame"])

    def window(self, movement: str, radius: int = 12) -> slice:
        segment = self.segments[movement]
        centre = segment["anchors"]["fixation"]
        return slice(max(segment["start_frame"], centre - radius), min(segment["end_frame"], centre + radius) + 1)

    def whole(self, movement: str) -> slice:
        return slice(self.segments[movement]["start_frame"], self.segments[movement]["end_frame"] + 1)

    def kick(self, movement: str) -> tuple[int, int, int]:
        anchors = self.segments[movement]["anchors"]
        return anchors["kick_execution"], anchors["kick_apex"], anchors["landing"]

    def lead(self, movement: str) -> str:
        return self.movements[movement]["stance"].split("_", 1)[0]

    def active(self, movement: str) -> str:
        return next(i["side"] for i in self.movements[movement]["techniques"] if i["technique_id"] != "ap_chagi")

    # --- editing in the athlete's own frame (right, forward, up) ---

    @staticmethod
    def axes(points: np.ndarray, window: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        right = unit((points[window, 12] - points[window, 11]) * [1.0, 1.0, 0.0])
        centre = (points[window, 11] + points[window, 12]) / 2.0 * [1.0, 1.0, 0.0]
        return right, np.cross(UP, right), centre

    def place(self, points: np.ndarray, window: slice, joint: int, side: str, outward: float, forward: float, height: float) -> None:
        right, ahead, centre = self.axes(points, window)
        points[window, joint] = centre + SIGN[side] * outward * right + forward * ahead + height * UP

    def arm(self, points: np.ndarray, window: slice, side: str, elbow: tuple, wrist: tuple, **hand: float) -> None:
        self.place(points, window, ARM[side][1], side, *elbow)
        self.place(points, window, ARM[side][2], side, *wrist)
        self.hand(points, window, side, **hand)

    @staticmethod
    def hand(points: np.ndarray, window: slice, side: str, bend: float = 0.0, roll: float = 0.0) -> None:
        """A palm-down hand in line with the forearm, then bent at the wrist or rolled."""
        _, elbow, wrist, first = ARM[side]
        axis = unit(points[window, wrist] - points[window, elbow])
        across = np.cross(UP, axis)
        flat = np.linalg.norm(across, axis=1) < 1e-3
        across[flat] = [1.0, 0.0, 0.0]
        across = turn(unit(across), roll, axis)
        axis = turn(axis, bend, across)
        for local in range(21):
            finger = max(0, (local - 1) // 4)  # 0 thumb, 1 index ... 4 little finger
            reach = 0.0 if local == 0 else 0.04 if finger == 0 else 0.09
            spread = 0.0 if local == 0 else 0.045 if finger == 0 else 0.05 - 0.02 * finger
            points[window, first + local] = points[window, wrist] + reach * axis + SIGN[side] * spread * across

    def pull(self, points: np.ndarray, movement: str, forward: float) -> None:
        """Leave the pulling wrist this far ahead of its hip."""
        window, side = self.window(movement), OTHER[self.active(movement)]
        _, ahead, _ = self.axes(points, window)
        wrist, hip = ARM[side][2], LEG[side][0]
        now = np.sum((points[window, wrist] - points[window, hip]) * ahead, axis=1, keepdims=True)
        points[window, wrist] += ahead * (forward - now)
        self.hand(points, window, side)

    def move_foot(self, points: np.ndarray, window: slice, side: str, forward: float = 0.0, outward: float = 0.0) -> None:
        right, ahead, _ = self.axes(points, window)
        for joint in FOOT[side]:
            points[window, joint] += forward * ahead + SIGN[side] * outward * right

    @staticmethod
    def turn_foot(points: np.ndarray, window: slice, side: str, outward: float) -> None:
        ankle, *rest = FOOT[side]
        for joint in rest:
            offset = points[window, joint] - points[window, ankle]
            points[window, joint] = points[window, ankle] + turn(offset, -SIGN[side] * outward, np.broadcast_to(UP, offset.shape))

    def bend_knee(self, points: np.ndarray, window: slice, side: str, forward: float) -> None:
        hip, knee, ankle = LEG[side]
        _, ahead, _ = self.axes(points, window)
        points[window, knee] = (points[window, hip] + points[window, ankle]) / 2.0 + forward * ahead

    @staticmethod
    def fold_leg(points: np.ndarray, window: slice, side: str, angle: float) -> None:
        """Keep the thigh and bring the shank to this knee angle, below it."""
        hip, knee, ankle = LEG[side]
        thigh = unit(points[window, hip] - points[window, knee])
        below = unit(-UP - np.sum(-UP * thigh, axis=1, keepdims=True) * thigh)
        shank = np.linalg.norm(points[window, ankle] - points[window, knee], axis=1, keepdims=True)
        target = points[window, knee] + shank * (np.cos(np.radians(angle)) * thigh + np.sin(np.radians(angle)) * below)
        delta = target - points[window, ankle]
        for joint in FOOT[side]:
            points[window, joint] += delta

    @staticmethod
    def turn_head(points: np.ndarray, window: slice, degrees: float) -> None:
        centre = (points[window, 3] + points[window, 4]) / 2.0
        for joint in (*range(5), *range(23, 91)):
            offset = points[window, joint] - centre
            points[window, joint] = centre + turn(offset, degrees, np.broadcast_to(UP, offset.shape))

    @staticmethod
    def lower_head(points: np.ndarray, window: slice, degrees: float) -> None:
        right, _, _ = Ideal.axes(points, window)
        centre = (points[window, 3] + points[window, 4]) / 2.0
        for joint in (*range(5), *range(23, 91)):
            points[window, joint] = centre + turn(points[window, joint] - centre, -degrees, right)

    @staticmethod
    def lean(points: np.ndarray, window: slice, forward: float) -> None:
        right, _, _ = Ideal.axes(points, window)
        centre = (points[window, 11] + points[window, 12]) / 2.0
        for joint in UPPER_BODY:
            points[window, joint] = centre + turn(points[window, joint] - centre, -forward, right)

    @staticmethod
    def swap(points: np.ndarray, window: slice, pairs: tuple[tuple[int, int], ...]) -> None:
        for first, second in pairs:
            points[window, first], points[window, second] = points[window, second].copy(), points[window, first].copy()

    # --- the described form ---

    def _correct(self) -> None:
        points = self.points
        for side in ("left", "right"):
            self.hand(points, slice(0, len(points)), side)
        for movement, item in self.movements.items():
            whole, window, side = self.whole(movement), self.window(movement), self.active(movement)
            technique = next(i["technique_id"] for i in item["techniques"] if i["technique_id"] != "ap_chagi")
            if movement in {"M05", "M11", "M17"}:  # the bench ends this turn's hand 13 frames too late
                own = np.arange(whole.start, whole.stop)
                for joint in FOOT["left"] + FOOT["right"]:
                    points[own, joint] = points[np.maximum(own - 13, whole.start), joint].copy()
            lead = self.lead(movement)
            rear = OTHER[lead]
            at, right, ahead = self.segments[movement]["anchors"]["fixation"], *self.axes(points, window)[:2]
            right, ahead = right[0], ahead[0]
            toe, heel = FOOT[lead][1], FOOT[lead][3]
            gubi = item["stance"].endswith("ap_gubi")
            # Walking stance: big toes two feet apart. Forward stance: 4.25 feet, rear heel to front toe.
            start = points[at, FOOT[rear][3 if gubi else 1]]
            length = (4.25 if gubi else 2.0) * self.foot
            forward = length - float(np.dot(points[at, toe] - start, ahead))
            gap = float(np.dot(points[at, heel] - points[at, FOOT[rear][3]], right)) * SIGN[lead]
            kicks = "ap_chagi" in {i["technique_id"] for i in item["techniques"]}
            standing = slice(self.kick(movement)[2], whole.stop) if kicks else whole  # the kick keeps its path
            self.move_foot(points, standing, lead, forward, (0.75 if gubi else 0.4) * self.foot - gap)
            for leg in ("left", "right"):
                self.bend_knee(points, standing, leg, 0.02)
            if technique == "momtong_an_makki":
                self.arm(points, window, side, (0.20, 0.22, 1.25), (0.02, 0.40, 1.38))
            elif technique == "eolgul_makki":
                right_, ahead_, _ = self.axes(points, window)
                brow = np.median(points[window, BROWS], axis=1)
                points[window, ARM[side][2]] = brow + 0.12 * ahead_ + 0.06 * UP
                points[window, ARM[side][1]] = brow + 0.12 * ahead_ + 0.01 * UP + SIGN[side] * 0.25 * right_
                self.hand(points, window, side)
            elif technique == "arae_makki":
                self.arm(points, window, side, (0.20, 0.20, 1.12), (0.17, 0.36, 0.90))
        for movement in ("M14", "M16"):
            self._front_kick(movement)

    def _front_kick(self, movement: str) -> None:
        """Knee up, leg out, knee folded again, with real bones (the bench shortens them to 7 cm)."""
        start, apex, landing = self.kick(movement)
        side, frames = self.lead(movement), np.arange(start, landing)
        hip, knee, ankle = LEG[side]
        right, ahead, _ = self.axes(self.points, slice(start, landing))
        thigh = np.interp(frames, [start, apex - 5, apex + 8, landing], [-85.0, 15.0, 15.0, -60.0])
        bend = np.interp(frames, [start, apex - 5, apex - 1, apex + 1, apex + 8, landing], [170.0, 60.0, 178.0, 178.0, 55.0, 150.0])
        shank = thigh - 180.0 + bend

        def along(degrees: np.ndarray) -> np.ndarray:
            angle = np.radians(degrees)[:, None]
            return np.cos(angle) * ahead + np.sin(angle) * UP

        self.points[frames, knee] = self.points[frames, hip] + 0.43 * along(thigh)
        self.points[frames, ankle] = self.points[frames, knee] + 0.43 * along(shank)
        instep = along(shank + 30.0)  # the instep straight, the toes pulled back
        _, big, small, heel = FOOT[side]
        self.points[frames, big] = self.points[frames, ankle] + 0.15 * instep
        self.points[frames, small] = self.points[frames, big] + SIGN[side] * 0.05 * right
        self.points[frames, heel] = self.points[frames, ankle] - 0.06 * instep

    def report(self, catalogue: dict, points: np.ndarray | None = None, cameras: np.ndarray | None = None) -> dict:
        points = self.points if points is None else points
        shape = points.shape[:2]
        pose = {
            "keypoints_3d_world": points,
            "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2),
            "reprojection_error": np.ones(shape),
        }
        envelope = derive_athlete_local_direction_reference(
            pose, self.spec, self.timeline, load_direction_reference_config(PROFILE_PATH)
        )
        assert envelope["status"] == "derived", envelope["reason"]
        return evaluate_technique_rules(
            pose, self.spec, self.timeline, catalogue, direction_reference=envelope["reference"],
            foot_length_m=self.foot, camera_centres=cameras,
        )

    def evaluate(
        self, catalogue: dict, points: np.ndarray | None = None, cameras: np.ndarray | None = None,
    ) -> dict[tuple[str, str], dict]:
        report = self.report(catalogue, points, cameras)
        return {
            (section["movement_id"], result["rule_id"]): result
            for section in report["sections"] for result in section["results"]
        }
