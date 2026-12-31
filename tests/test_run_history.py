from __future__ import annotations

from src.poomsae_scoring import build_run_history, build_run_history_html


def _summary(
    run_id: str,
    *,
    pose_sha: str,
    wholebody_measurable: int,
    not_measurable: int,
    rule_ready: bool,
    profile_id: str = "profile",
) -> dict:
    return {
        "schema_version": 1,
        "workflow": "tk3d_source_bound_poomsae_scoring_v1",
        "status": "partial_sequence_decisions_generated",
        "mode": "score_verified_pose",
        "profile_id": profile_id,
        "run": {"run_id": run_id, "root": f"C:/outputs/runs/{run_id}"},
        "coverage": {"selected_scope_id": "current_recording_m01_m06"},
        "results": {
            "wholebody_measurable_metric_count": wholebody_measurable,
            "wholebody_thresholded_metric_count": 100,
            "technique_rule_candidate_group_count": 1,
            "technique_rule_deviation_group_count": 1,
            "technique_rule_boundary_count": 4,
            "technique_rule_not_measurable_count": not_measurable,
            "rule_scoring_ready": rule_ready,
        },
        "bindings": {"pose": {"sha256": pose_sha}},
    }


def test_run_history_flags_only_same_pose_measurement_regressions() -> None:
    baseline = _summary(
        "baseline",
        pose_sha="a" * 64,
        wholebody_measurable=80,
        not_measurable=2,
        rule_ready=True,
    )
    current = _summary(
        "current",
        pose_sha="a" * 64,
        wholebody_measurable=70,
        not_measurable=3,
        rule_ready=False,
    )

    report = build_run_history(
        current,
        [
            {
                "summary": baseline,
                "summary_path": "C:/baseline.json",
                "modified_at_utc": "2026-08-22T00:00:00+00:00",
            }
        ],
    )

    assert report["comparison"]["comparison_kind"] == "same_pose_regression"
    assert {item["code"] for item in report["comparison"]["alerts"]} == {
        "wholebody_measurement_coverage_decreased",
        "technique_rule_not_measurable_count_increased",
        "rule_scoring_readiness_regressed",
    }
    rendered = build_run_history_html(report)
    assert "Koşu geçmişi ve karşılaştırma" in rendered
    assert "WholeBody ölçüm kapsamı" in rendered
    assert "Hata adayı olayı" in rendered
    assert "baseline" in rendered and "current" in rendered


def test_run_history_different_pose_is_context_only_and_incompatible_profile_is_skipped() -> None:
    current = _summary(
        "current",
        pose_sha="a" * 64,
        wholebody_measurable=70,
        not_measurable=3,
        rule_ready=False,
    )
    other_pose = _summary(
        "other-pose",
        pose_sha="b" * 64,
        wholebody_measurable=90,
        not_measurable=1,
        rule_ready=True,
    )
    incompatible = _summary(
        "other-profile",
        pose_sha="a" * 64,
        wholebody_measurable=90,
        not_measurable=1,
        rule_ready=True,
        profile_id="other-profile",
    )

    report = build_run_history(
        current,
        [
            {"summary": incompatible, "modified_at_utc": "2026-08-20T00:00:00+00:00"},
            {"summary": other_pose, "modified_at_utc": "2026-08-21T00:00:00+00:00"},
        ],
    )

    assert report["summary"]["compatible_prior_count"] == 1
    assert report["comparison"]["comparison_kind"] == "different_pose_context_only"
    assert report["comparison"]["alerts"] == []
    # Nothing was compared, so the page must not read as if no step back had been found.
    for page in (build_run_history_html(report), build_run_history_html(build_run_history(current, []))):
        assert "Karşılaştırılmadı" in page and "regresyon uyarısı yok" not in page


def test_a_run_from_before_the_catalogue_is_shown_without_inventing_a_change() -> None:
    current = _summary("current", pose_sha="a" * 64, wholebody_measurable=80, not_measurable=3, rule_ready=False)
    older = _summary("older", pose_sha="a" * 64, wholebody_measurable=80, not_measurable=0, rule_ready=False)
    for key in [key for key in older["results"] if key.startswith("technique_rule_")]:
        del older["results"][key]

    report = build_run_history(current, [{"summary": older, "modified_at_utc": "2026-11-30T00:00:00+00:00"}])

    assert report["comparison"]["metric_deltas"]["technique_rule_candidate_group_count"] is None
    assert report["comparison"]["metric_deltas"]["form_candidate_count"] is None  # not known of an older run, so not 0
    assert "Atlama, tekrar, yanlış hareket" in build_run_history_html(report)
    assert report["comparison"]["alerts"] == []
