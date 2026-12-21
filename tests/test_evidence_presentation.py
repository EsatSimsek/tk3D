"""Presentation-only contracts for decision evidence events, cards, video labels and HTML rows.

Every fixture here is synthetic; none of these values is a measurement or a threshold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data_structures import COCO_LEFT_HAND_OFFSET, COCO_RIGHT_HAND_OFFSET
from src.poomsae_scoring import (
    build_run_history,
    load_movement_timeline,
    load_poomsae_spec,
)
from src.poomsae_scoring import decision_evidence as de
from src.poomsae_scoring import error_video, video_cards
from src.poomsae_scoring.review_report import _wholebody_metric_cell
from src.poomsae_scoring.video_cards import _card, draw_pause_banner


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
TIMELINE_PATH = ROOT / "config" / "scoring" / "timelines" / "poomsae1_zed2i_rgbd_rerun_20260802_draft.yaml"
ARM = [5, 6, 7, 8, 9, 10, 11, 12]
LEFT_HAND = list(range(COCO_LEFT_HAND_OFFSET, COCO_RIGHT_HAND_OFFSET))
RIGHT_HAND = list(range(COCO_RIGHT_HAND_OFFSET, 133))
EYES = list(range(23 + 36, 23 + 48))
LEGS = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
# Same shape as the technical report's movement_contracts entry for M01 (left ap-seogi,
# left arae-makki): active arm left, reaction arm right, lead leg left, rear leg right.
M01_CONTRACT = {
    "movement_id": "M01", "active_arm": "left", "chamber_or_reaction_arm": "right",
    "lead_leg": "left", "rear_or_support_leg": "right", "kicking_leg": None,
    "expected_moving_foot": "left", "expected_pivot_or_support_foot": "right",
}


@pytest.fixture(scope="module")
def spec_timeline():
    spec = load_poomsae_spec(SPEC_PATH)
    return spec, load_movement_timeline(TIMELINE_PATH, spec)


def _decisions(timeline: dict, numeric: list | None = None) -> dict:
    return {
        "status": "source_bound_accuracy_decisions",
        "timeline_id": timeline["timeline_id"],
        "numeric_decisions": numeric or [],
        "categorical_decisions": [],
    }


def _rule(metric_id: str, family: str, unit: str, landmarks: list[int], **extra) -> dict:
    rule = {
        "rule_id": f"SYN-{metric_id}",
        "metric_id": metric_id,
        "rule_family": family,
        # Placeholders exactly as the v3 profile emits them today.
        "label": metric_id.replace("_", " "),
        "description": f"Temporary WholeBody-133 technical-accuracy diagnostic for {metric_id}.",
        "unit": unit,
        "required_landmarks": landmarks,
        "evaluation_phase": "phase_specific_or_fixation",
    }
    rule.update(extra)
    return rule


def _candidate(metric_id: str, family: str, unit: str | None, value, threshold=None, **extra) -> dict:
    candidate = {
        "movement_id": "M01",
        "rule_id": f"SYN-{metric_id}",
        "metric_id": metric_id,
        "criterion_id": f"technical_accuracy.{family}.{metric_id}",
        "rule_family": family,
        "phase_or_window": "phase_specific_or_fixation",
        "value": value,
        "unit": unit,
        "threshold": threshold,
        "uncertainty": None,
        "decision_status": "review_candidate_not_deduction",
        "score_effect": None,
        "deduction_points": None,
        "evidence": {
            "start_frame": 140, "end_frame": 229, "fixation_frame": 218,
            "window": {"name": "fixation_anchor", "start_frame": 213, "end_frame": 223},
        },
    }
    candidate.update(extra)
    return candidate


def _technical(timeline: dict, candidates: list[dict], rules: list[dict]) -> dict:
    return {
        "status": "technical_accuracy_diagnostics_only",
        "movement_timeline_id": timeline["timeline_id"],
        "candidate_events": candidates,
        "rule_inventory": rules,
        "movement_contracts": [M01_CONTRACT],
    }




# 1. Derived titles, descriptions, joints and geometry kinds -----------------------------







# 2. Units ----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "unit,label",
    [("arm_length", "kol boyu"), ("leg_length", "bacak boyu"), ("shoulder_width", "omuz genişliği"),
     ("torso_length", "gövde boyu"), ("body_scale/sec", "vücut ölçeği/saniye"), ("state", "durum"),
     ("reason_code", "neden kodu"), ("deg", "derece"), ("fist_width", "yumruk genişliği")],
)
def test_every_report_unit_has_a_turkish_label(unit: str, label: str) -> None:
    assert de.unit_label(unit) == label




# 3. HTML rows ------------------------------------------------------------------------



def test_wholebody_metric_cell_formats_booleans_and_abs_max() -> None:
    cell = _wholebody_metric_cell({
        "metric_id": "synthetic_flag", "value": True, "unit": "bool", "screening_status": "review_candidate",
        "screening_rule": {"operator": "bool_false", "expected_boolean": False}, "measurement_evidence": {},
    })
    assert "Evet" in cell and "1.00" not in cell and "Hayır" in cell
    cell = _wholebody_metric_cell({
        "metric_id": "synthetic_roll", "value": -14.0, "unit": "deg", "screening_status": "review_candidate",
        "screening_rule": {"operator": "abs_max", "value": 12.0}, "measurement_evidence": {},
    })
    assert "mutlak değer en fazla 12.00 derece" in cell and "-14.00 derece" in cell


# 4. Video overlay label ----------------------------------------------------------------

def test_joint_angle_overlay_label_comes_from_the_event(monkeypatch) -> None:
    import numpy as np

    captured: list[str] = []
    monkeypatch.setattr(error_video, "_label", lambda image, point, text, color, **_: captured.append(text))
    event = {
        "event_id": "E", "user_explanation": {"title": "El bileği radyal sapma"},
        "visual_geometry": {"kind": "joint_angle", "joint_indices": [7, 9, 100], "vertex_joint_index": 9},
    }
    observations = {("cam", 0, index): (10.0 * index, 20.0, 0.9) for index in (7, 9, 100)}
    error_video._draw_geometry(np.zeros((540, 960, 3), np.uint8), event, "cam", 0, observations,
                               (1.0, 1.0), (0, 0, 255), 1)
    assert captured == ["[1] EL BILEGI RADYAL SAPMA"]
    assert all("DIRSEK" not in text for text in captured)


def test_new_geometry_kinds_draw_on_the_camera_pane() -> None:
    import numpy as np

    observations = {("cam", 0, index): (100.0 + 40 * index, 200.0, 0.9) for index in (5, 6, 11, 12)}
    for visual in (
        {"kind": "segment_direction", "joint_indices": [5, 6], "segments": [{"name": "s", "from": [5], "to": [6]}]},
        {"kind": "pair_distance", "joint_indices": [11, 12], "pair": {"from": [11], "to": [12]}},
        {"kind": "point_stability", "joint_indices": [5, 6]},
    ):
        pane = np.zeros((540, 960, 3), np.uint8)
        error_video._draw_geometry(pane, {"event_id": "E", "visual_geometry": visual}, "cam", 0,
                                   observations, (1.0, 1.0), (0, 0, 255), 1)
        assert pane.any(), visual["kind"]


# 5. Phase-approval note ----------------------------------------------------------------



# 6. Robustness and the candidate's own window -------------------------------------------









# 7. Smaller items ------------------------------------------------------------------------

def test_timeline_unverified_events_sort_before_blue_diagnostics() -> None:
    window = {"start_frame": 0, "anchor_frame": 0, "end_frame": 0}
    events = [
        {"event_id": "A-DIAG", "event_kind": "wholebody_diagnostic_review_candidate",
         "decision_status": "diagnostic_review_candidate", "evidence_window": window},
        {"event_id": "B-CAT", "event_kind": "categorical_observation",
         "decision_status": "timeline_unverified", "evidence_window": window},
    ]
    indexed, _, _ = error_video._index_events(events, 1)
    assert [event["event_id"] for event in indexed[0]] == ["B-CAT", "A-DIAG"]


def test_run_history_never_uses_an_unfinished_run_as_baseline() -> None:
    def summary(run_id: str) -> dict:
        return {
            "schema_version": 1, "workflow": "tk3d_source_bound_poomsae_scoring_v1",
            "status": "partial_sequence_decisions_generated", "mode": "score_verified_pose",
            "profile_id": "profile", "run": {"run_id": run_id, "root": f"C:/runs/{run_id}"},
            "coverage": {"selected_scope_id": "scope"}, "results": {"rule_scoring_ready": False},
            "bindings": {"pose": {"sha256": "a" * 64}},
        }

    report = build_run_history(summary("current"), [
        {"summary": summary("completed-old"), "modified_at_utc": "2026-01-01T00:00:00+00:00",
         "run_state_status": "completed"},
        {"summary": summary("failed-new"), "modified_at_utc": "2026-02-01T00:00:00+00:00",
         "run_state_status": "failed"},
        {"summary": summary("legacy"), "modified_at_utc": "2025-01-01T00:00:00+00:00"},
    ])
    assert report["summary"]["baseline_run_id"] == "completed-old"
    assert report["summary"]["skipped_unfinished_run_count"] == 1


def test_review_page_does_not_interpolate_event_ids_into_css_selectors() -> None:
    import inspect

    from src.poomsae_scoring import review_report

    source = inspect.getsource(review_report)
    assert '[data-review-event="${' not in source
    assert "item.dataset.reviewEvent === eventId" in source


def test_overlay_labels_stay_below_the_camera_title_strip_and_inside_the_frame() -> None:
    import numpy as np

    from src.poomsae_scoring import error_video

    image = np.zeros((200, 300, 3), dtype=np.uint8)
    error_video._label(image, (290, 5), "BAS EGIM (PITCH) GOVDEYE GORE", (255, 255, 255))
    rows, cols = np.nonzero(image.max(axis=2))
    assert rows.min() > error_video._TITLE_STRIP_HEIGHT
    assert cols.max() < image.shape[1]


def test_the_pause_notice_never_covers_the_camera_pictures() -> None:
    """The athlete's head is at the top of the picture, where the notice used to be."""
    for cameras in (2, 3):
        canvas = np.full((1080, 960 * cameras, 3), 90, dtype=np.uint8)
        draw_pause_banner(canvas, 1.5, 540, review_only=True)
        assert (canvas[:540] == 90).all()
        assert (canvas[540:618] != 90).any() and (canvas[618:] == 90).all()


@pytest.mark.parametrize(("count", "rest"), [(3, None), (5, None), (9, "+5 sonuç HTML raporunda")])
def test_a_check_card_lists_its_results_or_says_how_many_are_left(
    monkeypatch: pytest.MonkeyPatch, count: int, rest: str | None,
) -> None:
    import json

    written: list[str] = []
    original = video_cards._text
    monkeypatch.setattr(
        video_cards, "_text", lambda draw, text, *args, **kwargs: (written.append(str(text)), original(draw, text, *args, **kwargs)),
    )
    items = [f"X-{number:02d} · ölçüm: {number},0 cm" for number in range(count)]
    event = {
        "event_id": f"check-{count}", "display_color": "blue", "display_label": "Sınırda · karar yok, puan yok",
        "measurement": {"value": count}, "deduction_points": None,
        "user_explanation": {"title": "Gözle bakın", "measured": f"{count} sonuç sınırda", "items": items,
                             "result": "Görüntüden kontrol edin."},
    }
    card = _card(json.dumps(event, sort_keys=True, ensure_ascii=False), 1, 928, 436)
    assert card.size == (928, 436)
    shown = [text for text in written if text in items]
    assert shown == (items if rest is None else items[:4])
    assert [text for text in written if text.startswith("+")] == ([] if rest is None else [rest])
    assert "Görüntüden kontrol edin." in written
