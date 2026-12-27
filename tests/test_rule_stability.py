from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import scripts.analyze_rule_stability as stability_script
import src.rule_stability as stability
import src.zed_depth_fusion as fusion
from src.data_structures import COCO_WHOLEBODY_KEYPOINTS, CameraCalibration, PersonPose2D
from src.poomsae_scoring.technique_rules import load_technique_rules
from src.rule_stability import (
    CLUSTERS,
    GROUPS,
    SCORE_BANDS,
    DepthPatchCache,
    build_depth_patch_cache,
    latest_rule_run,
    perturb_raw_pose2d,
    summarize_replicates,
)
from src.zed_depth_fusion import DepthFrame, DepthSource, ZedDepthFusionConfig, fuse_zed_depth_sequence

WIDTH, HEIGHT = 120, 90
FRAMES = np.arange(6)


def _camera() -> CameraCalibration:
    intrinsic = np.asarray([[100.0, 0.0, 60.0], [0.0, 100.0, 45.0], [0.0, 0.0, 1.0]])
    return CameraCalibration(
        camera_id="zed_a",
        image_size=(WIDTH, HEIGHT),
        intrinsic_matrix=intrinsic,
        distortion_coefficients=np.zeros(5),
        rotation_vector=np.zeros(3),
        translation_vector=np.zeros(3),
        projection_matrix=intrinsic @ np.hstack([np.eye(3), np.zeros((3, 1))]),
    )


def _source(tmp_path) -> DepthSource:
    svo = tmp_path / "a.svo2"
    mapping = tmp_path / "a_mapping.json"
    svo.write_bytes(b"")
    mapping.write_text("{}", encoding="utf-8")
    return DepthSource("zed_a", svo, mapping, 0, False)


def _fake_frames(seed: int = 3):
    rng = np.random.default_rng(seed)
    images = {
        int(frame): (
            (3.0 + 0.05 * rng.standard_normal((HEIGHT, WIDTH))).astype(np.float32),
            rng.uniform(0.0, 60.0, (HEIGHT, WIDTH)).astype(np.float32),
        )
        for frame in FRAMES
    }

    def frames(source, frame_indices, config, counts):
        for sample_idx, frame_idx in enumerate(frame_indices):
            counts.requested += 1
            if int(frame_idx) == 2:  # a dropped SVO frame gives no depth
                continue
            counts.retrieved += 1
            counts.depth_output_frames += 1
            depth, confidence = images[int(frame_idx)]
            yield DepthFrame(sample_idx, int(frame_idx), int(frame_idx) + 10, int(frame_idx) + 20, depth, confidence)

    return frames


def _poses(rng: np.random.Generator) -> dict[int, PersonPose2D]:
    poses = {}
    for frame in FRAMES:
        xy = np.full((COCO_WHOLEBODY_KEYPOINTS, 2), np.nan)
        xy[:17] = np.column_stack([rng.uniform(0.0, WIDTH - 1.0, 17), rng.uniform(0.0, HEIGHT - 1.0, 17)])
        xy[0] = (0.4, 0.6)  # at the image corner: the patch is clipped by the image
        xy[1] = (WIDTH - 1.2, HEIGHT - 1.4)
        scores = np.full(COCO_WHOLEBODY_KEYPOINTS, 0.9)
        scores[16] = 0.1  # below the depth score gate
        valid = np.isfinite(xy).all(-1)
        poses[int(frame)] = PersonPose2D("zed_a", int(frame), xy, scores, valid)
    return poses


def _shifted(poses: dict[int, PersonPose2D], shift: np.ndarray) -> dict[int, dict[str, PersonPose2D]]:
    return {
        frame: {"zed_a": PersonPose2D("zed_a", frame, pose.keypoints_xy + shift[frame], pose.scores, pose.valid_mask)}
        for frame, pose in poses.items()
    }


def _cache(tmp_path, monkeypatch, poses, margin_px=6) -> tuple[DepthPatchCache, DepthSource, ZedDepthFusionConfig]:
    source = _source(tmp_path)
    config = ZedDepthFusionConfig(patch_radius_px=3, min_patch_samples=4)
    monkeypatch.setattr(stability, "iter_svo_depth_frames", _fake_frames())
    monkeypatch.setattr(fusion, "iter_svo_depth_frames", _fake_frames())
    monkeypatch.setattr(stability, "load_depth_sources", lambda path: [source])
    context = SimpleNamespace(
        depth_fusion=config, session_path=tmp_path / "session.yaml", calibrations={"zed_a": _camera()},
        camera_ids=("zed_a",), frame_indices=FRAMES, run_root=tmp_path,
    )
    directory = build_depth_patch_cache(context, {"zed_a": list(poses.values())}, tmp_path / "cache", margin_px=margin_px)
    return DepthPatchCache(directory), source, config


def test_depth_patch_cache_gives_the_svo_observations_for_perturbed_keypoints(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(7)
    poses = _poses(rng)
    cache, source, config = _cache(tmp_path, monkeypatch, poses)
    points = np.zeros((FRAMES.size, 17, 3))
    points[..., 2] = 3.0
    accepted = np.ones((FRAMES.size, 17), dtype=bool)
    accepted[3, 5] = False
    shift = rng.uniform(-5.5, 5.5, (FRAMES.size, COCO_WHOLEBODY_KEYPOINTS, 2))
    perturbed = _shifted(poses, shift)
    expected_rows, expected_report = fusion._extract_camera_depth(
        source, FRAMES, points, accepted, perturbed, _camera(), config, 17,
    )
    rows, report = cache.extractor(source, FRAMES, points, accepted, perturbed, _camera(), config, 17)
    assert cache.misses == 0
    assert len(expected_rows) > 40
    assert rows == expected_rows
    assert report == expected_report


def test_depth_patch_cache_counts_a_keypoint_beyond_its_window_as_a_miss(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(8)
    poses = _poses(rng)
    cache, source, config = _cache(tmp_path, monkeypatch, poses, margin_px=2)
    points = np.zeros((FRAMES.size, 17, 3))
    points[..., 2] = 3.0
    accepted = np.ones((FRAMES.size, 17), dtype=bool)
    shift = np.zeros((FRAMES.size, COCO_WHOLEBODY_KEYPOINTS, 2))
    shift[4, 7] = (9.0, 0.0)
    rows, _ = cache.extractor(source, FRAMES, points, accepted, _shifted(poses, shift), _camera(), config, 17)
    assert cache.misses == 1
    assert not any(row["sample_idx"] == 4 and row["joint_idx"] == 7 for row in rows)


def test_depth_fusion_reads_depth_through_an_injected_extractor(tmp_path) -> None:
    source = _source(tmp_path)
    session = tmp_path / "session.yaml"
    session.write_text(yaml.safe_dump({"zed": {"depth_sources": [{
        "camera_id": "zed_a", "svo_path": source.svo_path.name, "timestamp_mapping_report": source.timestamp_mapping_report.name,
    }]}}), encoding="utf-8")
    calls = []

    def extractor(*args):
        calls.append(args[0].camera_id)
        return [], {"status": "complete"}

    points = np.ones((2, 17, 3))
    result = fuse_zed_depth_sequence(
        points, np.ones((2, 17), dtype=bool), np.arange(2), {}, {"zed_a": _camera()}, np.eye(4), session,
        ZedDepthFusionConfig(), camera_depth_extractor=extractor,
    )
    assert calls == ["zed_a"]
    assert np.array_equal(result.keypoints_3d_analysis, points)
    assert result.report["cameras"]["zed_a"] == {"status": "complete"}


def _model(sigma: float, fast: float, tau: float, shared: float) -> dict:
    bands = [
        {"score_low": low, "score_high": min(high, 1.0), "slow_sigma_px": sigma}
        for low, high in zip(SCORE_BANDS[:-1], SCORE_BANDS[1:], strict=True)
    ]
    return {
        "groups": {
            name: {"fast_sigma_px": fast, "bands": bands, "temporal": {"components": [{"weight": 1.0, "tau_frames": tau}]}}
            for name in GROUPS
        },
        "clusters": {name: {"joints": list(joints), "shared_fraction": shared} for name, joints in CLUSTERS.items()},
    }


def _raw(frames: int) -> dict[str, list[PersonPose2D]]:
    xy = np.full((COCO_WHOLEBODY_KEYPOINTS, 2), 100.0)
    xy[50] = np.nan
    valid = np.ones(COCO_WHOLEBODY_KEYPOINTS, dtype=bool)
    valid[60] = False
    return {"cam": [PersonPose2D("cam", index, xy.copy(), np.full(COCO_WHOLEBODY_KEYPOINTS, 0.9), valid.copy())
                    for index in range(frames)]}


def test_perturbation_has_the_measured_size_correlation_and_spares_missing_points() -> None:
    raw = _raw(4000)
    perturbed = perturb_raw_pose2d(raw, _model(sigma=3.0, fast=0.0, tau=10.0, shared=0.6), np.random.default_rng(1))
    noise = np.stack([pose.keypoints_xy for pose in perturbed["cam"]]) - 100.0
    assert np.isnan(noise[:, 50]).all()
    assert np.all(noise[:, 60] == 0.0)
    body = noise[:, 11, 0]
    assert body.std() == pytest.approx(3.0, rel=0.15)
    assert np.corrcoef(body[:-10], body[10:])[0, 1] == pytest.approx(np.exp(-1.0), abs=0.12)
    hand = noise[:, 95, 0], noise[:, 100, 0]
    assert np.corrcoef(*hand)[0, 1] == pytest.approx(0.6, abs=0.12)
    again = perturb_raw_pose2d(raw, _model(3.0, 0.0, 10.0, 0.6), np.random.default_rng(1))
    assert np.array_equal(np.stack([pose.keypoints_xy for pose in again["cam"]]), noise + 100.0, equal_nan=True)


def test_fast_noise_adds_to_slow_noise() -> None:
    perturbed = perturb_raw_pose2d(_raw(4000), _model(sigma=2.0, fast=1.5, tau=5.0, shared=0.0), np.random.default_rng(2))
    noise = np.stack([pose.keypoints_xy for pose in perturbed["cam"]])[:, 11, 1] - 100.0
    assert noise.std() == pytest.approx(2.5, rel=0.15)


def test_temporal_fit_recovers_an_ar1_time_constant() -> None:
    rng = np.random.default_rng(5)
    rho = np.exp(-1.0 / 12.0)
    series = np.zeros((3000, 4, 2))
    for index in range(1, 3000):
        series[index] = rho * series[index - 1] + np.sqrt(1 - rho**2) * rng.standard_normal((4, 2))
    fit = stability._fit_temporal({"a": series}, ("a",), [0, 1, 2, 3])
    lag = sum(item["weight"] * np.exp(-12.0 / item["tau_frames"]) for item in fit["components"])
    assert lag == pytest.approx(np.exp(-1.0), abs=0.08)


def test_band_without_enough_samples_takes_the_largest_lower_score_sigma() -> None:
    bands = [{"slow_sigma_px": None}, {"slow_sigma_px": 6.0}, {"slow_sigma_px": None}, {"slow_sigma_px": 2.0}]
    stability._fill_bands(bands)
    assert [band["slow_sigma_px"] for band in bands] == [6.0, 6.0, 6.0, 2.0]
    assert bands[0]["source"] == "filled_from_group_maximum"
    assert bands[2]["source"] == "filled_from_lower_score"


def _compact(state: str, value: float, events: list[str], fixation: int) -> dict:
    return {
        "results": [
            {"movement_id": "M01", "rule_id": "AS-01", "state": state, "value": value},
            {"movement_id": "M09", "rule_id": "AS-01", "state": "not_in_recording", "value": None},
        ],
        "candidate_groups": events,
        "deviation_groups": [],
        "fixation_frames": {"M01": fixation, "M09": None},
    }


def test_summary_reports_how_often_the_unperturbed_result_survives() -> None:
    baseline = _compact("candidate", 1.2, ["M01:as_01"], 215)
    replicates = [
        _compact("candidate", 1.1, ["M01:as_01"], 215),
        _compact("boundary", 1.3, [], 216),
        _compact("candidate", 1.0, ["M01:as_01"], 214),
        _compact("candidate", 1.25, ["M01:as_01", "M01:g_03"], 215),
    ]
    summary = summarize_replicates(baseline, replicates)
    (row,) = summary["results"]
    assert row["rule_id"] == "AS-01"
    assert row["same_state_fraction"] == 0.75
    assert row["state_counts"] == {"candidate": 3, "boundary": 1}
    assert row["value_median"] == pytest.approx(1.175)
    events = {item["event"]: item for item in summary["events"]}
    assert events["M01:as_01"]["fraction"] == 0.75 and events["M01:as_01"]["in_baseline"]
    assert events["M01:g_03"]["fraction"] == 0.25 and not events["M01:g_03"]["in_baseline"]
    assert summary["fixations"]["M01"]["unchanged_fraction"] == 0.5


CATALOGUE_PATH = Path(__file__).resolve().parents[1] / "config/scoring/technique_rules/taegeuk_1_technique_rules_v1.yaml"


def _rule_run(runs: Path, name: str, updated_at: str, catalogue: dict, *, pose="pose-a", status="completed", label="automatic") -> Path:
    root = runs / name
    (root / "json").mkdir(parents=True)
    (root / "config").mkdir()
    (root / "json" / "technique_rules_report.json").write_text(
        json.dumps({"bindings": {"pose": {"sha256": pose}}}), encoding="utf-8")
    (root / "run_state.json").write_text(json.dumps({"status": status, "updated_at": updated_at}), encoding="utf-8")
    (root / "config" / "movement_timeline.yaml").write_text(yaml.safe_dump({"label_source": label}), encoding="utf-8")
    (root / "config" / "technique_rule_catalogue.yaml").write_text(yaml.safe_dump(catalogue, allow_unicode=True), encoding="utf-8")
    return root


def _with_other_limit(catalogue: dict) -> dict:
    changed = deepcopy(catalogue)
    next(rule for rule in changed["rules"] if rule["id"] == "AS-03")["check"]["limits"] = [35.0]
    return changed


def test_the_newest_rule_run_with_the_current_rules_is_found(tmp_path) -> None:
    raw = yaml.safe_load(CATALOGUE_PATH.read_text(encoding="utf-8"))
    current = load_technique_rules(CATALOGUE_PATH)
    reworded = {**deepcopy(raw), "version": "1.0.0"}
    reworded["rules"][0]["correct"] = "Başka bir anlatım."
    _rule_run(tmp_path, "older", "2026-12-01", raw)
    expected = _rule_run(tmp_path, "reworded", "2026-12-02", reworded)
    # Each of these is newer, but cannot stand for the current rules of this pose.
    _rule_run(tmp_path, "other-limit", "2026-12-03", _with_other_limit(raw))
    _rule_run(tmp_path, "other-pose", "2026-12-04", raw, pose="pose-b")
    _rule_run(tmp_path, "failed", "2026-12-05", raw, status="failed")
    _rule_run(tmp_path, "hand-labelled", "2026-12-06", raw, label="manual")
    _rule_run(tmp_path, "unreadable", "2026-12-07", {"rules": []})
    assert latest_rule_run(tmp_path, "pose-a", current) == expected
    assert latest_rule_run(tmp_path, "pose-c", current) is None


def test_a_named_run_with_other_rules_is_said_and_a_missing_default_stops(tmp_path, monkeypatch, capsys) -> None:
    raw = yaml.safe_load(CATALOGUE_PATH.read_text(encoding="utf-8"))
    runs = tmp_path / "outputs" / "session" / "runs"
    older = _rule_run(runs, "older", "2026-12-01", _with_other_limit(raw))
    monkeypatch.setattr(stability_script, "ROOT", tmp_path)
    monkeypatch.setattr(stability_script, "CATALOGUE", str(CATALOGUE_PATH))
    with pytest.raises(SystemExit, match="No completed rule run"):
        stability_script._select_rules_run(None, "session", "pose-a")

    run, comparison = stability_script._select_rules_run(str(older), "session", "pose-a")
    assert run == older and comparison["same_rules_as_current"] is False
    assert "WARNING" in capsys.readouterr().out

    newest = _rule_run(runs, "newest", "2026-12-02", raw)
    run, comparison = stability_script._select_rules_run(None, "session", "pose-a")
    assert run == newest and comparison["same_rules_as_current"] is True
    assert "WARNING" not in capsys.readouterr().out
