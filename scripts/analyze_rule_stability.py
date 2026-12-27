"""Stability of the technique-rule results under re-drawn 2D keypoint noise.

The analysed run's raw ViTPose 2D keypoints are perturbed with noise measured
from the same recording (size per score band, temporal and spatial correlation),
and its 3D stage and the rule run's chain are replayed. The unperturbed replay
must reproduce both runs exactly before any replicate is drawn. Without
``--rules-run`` the newest completed rule run of the pose that used the current
rule catalogue is replayed; a run with other rules is replayed only when named.

With ``--reframed`` the replicates are not drawn: the pose model reads the same video
again with the crop around the athlete moved, resized or turned a little, and every
rule value is compared with the allowance it was given.

This is a sensitivity analysis, not accuracy: a stable decision can still be wrong.
No result carries points. Runs below normal priority; ZED depth is read once from
the SVO files (GPU) and replayed from a saved patch cache.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_contracts import load_run_bound_main_3d_artifact  # noqa: E402
from src.poomsae_scoring.technique_rules import load_technique_rules  # noqa: E402
from src.reframed_pose2d import FRAMINGS, build_estimator, load_reframed, read_reframed, run_videos  # noqa: E402
from src.rule_stability import (  # noqa: E402
    GROUPS,
    DepthPatchCache,
    build_depth_patch_cache,
    estimate_noise_model,
    latest_rule_run,
    load_raw_pose2d,
    load_replay_context,
    load_rule_chain,
    perturb_raw_pose2d,
    replay_3d,
    run_rule_chain,
    same_rules,
    summarize_allowances,
    summarize_replicates,
)
from src.run_outputs import initialize_run_state, mark_run_completed, mark_run_failed, mark_run_running  # noqa: E402

DEFAULT_POSE_RUN = "outputs/poomsae_1_zed2i_20260731_trimmed/runs/restore-refined-calibration-20261113-01"
CATALOGUE = "config/scoring/technique_rules/taegeuk_1_technique_rules_v1.yaml"
SUMMARY_FIELDS = (
    "mode", "movement_id", "rule_id", "baseline_state", "baseline_value", "replicates", "same_state_fraction",
    "state_counts", "value_p05", "value_median", "value_p95",
)
KEYPOINT_TOLERANCE_M = 1e-6
VALUE_TOLERANCE = 1e-6
_WORKER: dict[str, Any] = {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pose-run", default=DEFAULT_POSE_RUN, help="Run whose 3D stage is replayed.")
    parser.add_argument("--rules-run", help="Run whose rule chain is replayed (default: the newest one with the current catalogue).")
    parser.add_argument("--run-id", required=True, help="New, unique output run id.")
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--noise-scale", type=float, default=1.0, help="Multiplier of the measured noise (1 = as measured).")
    parser.add_argument("--depth-cache", help="Existing depth patch cache of the same pose run (skips the SVO pass).")
    parser.add_argument("--cache-margin-px", type=int, default=24)
    parser.add_argument("--reframed", action="store_true",
                        help="Read the video again in other framings (GPU) instead of drawing noise.")
    parser.add_argument("--readings", help="Existing readings folder of the same pose run (skips the GPU pass of --reframed).")
    args = parser.parse_args()
    if args.readings and not args.reframed:
        raise SystemExit("--readings only applies with --reframed")
    if args.replicates < 0 or args.workers < 1 or args.noise_scale <= 0:
        raise SystemExit("--replicates >= 0, --workers >= 1 and --noise-scale > 0 are required")
    _below_normal_priority()

    pose_run = _resolve(args.pose_run)
    pose_path = pose_run / "json" / "vitpose_session_3d.json"
    pose, _ = load_run_bound_main_3d_artifact(pose_path)
    rules_run, args.rules_run_catalogue = _select_rules_run(args.rules_run, pose["session_id"], _sha256(pose_path))
    rules_report = json.loads((rules_run / "json" / "technique_rules_report.json").read_text(encoding="utf-8"))
    if rules_report["bindings"]["pose"]["sha256"] != _sha256(pose_path):
        raise SystemExit("The rule run was not computed from this pose run's 3D artifact.")
    session_id = pose["session_id"]
    output = ROOT / "outputs" / session_id / "runs" / args.run_id
    if output.exists():
        raise SystemExit(f"Output run already exists; refusing to overwrite: {output}")
    for directory in ("json", "csv", "replicates"):
        (output / directory).mkdir(parents=True)
    initialize_run_state(output, session_id, args.run_id)
    mark_run_running(output, session_id, args.run_id)
    try:
        _run(args, pose_run, rules_run, pose, output)
    except BaseException as exc:
        mark_run_failed(output, session_id, args.run_id, f"{type(exc).__name__}: {exc}")
        raise
    mark_run_completed(output, session_id, args.run_id)
    print(output)


def _select_rules_run(requested: str | None, session_id: str, pose_sha256: str) -> tuple[Path, dict[str, Any]]:
    """The rule run to replay and how its catalogue compares with the current one."""
    current = load_technique_rules(_resolve(CATALOGUE))
    if requested:
        run = _resolve(requested)
    else:
        run = latest_rule_run(ROOT / "outputs" / session_id / "runs", pose_sha256, current)
        if run is None:
            raise SystemExit(
                f"No completed rule run of this pose uses the current rule catalogue ({current['version']}). "
                "Run tk3d-poomsae on it first, or name an older run with --rules-run."
            )
    used = load_technique_rules(run / "config" / "technique_rule_catalogue.yaml")
    comparison = {"rules_run": run.name, "version": used["version"], "current_version": current["version"],
                  "same_rules_as_current": same_rules(used, current)}
    print(f"Rule run: {run.name} (catalogue {used['version']})", flush=True)
    if not comparison["same_rules_as_current"]:
        print(f"WARNING: this run used other rules than the current catalogue ({current['version']}); "
              "the results describe those older rules.", flush=True)
    return run, comparison


def _run(args: argparse.Namespace, pose_run: Path, rules_run: Path, pose: dict[str, Any], output: Path) -> None:
    started = time.perf_counter()
    context = load_replay_context(pose_run, pose)
    _require_same_session(context)
    frames, raw = load_raw_pose2d(pose_run / "csv" / "vitpose_keypoints_2d_raw_flat.csv", context.camera_ids)
    if not np.array_equal(frames, context.frame_indices):
        raise SystemExit("Raw 2D frames do not match the 3D artifact frames.")
    if args.depth_cache:
        cache_dir = _resolve(args.depth_cache)
    else:
        cache_dir = output / "depth_cache"
        print("Reading ZED depth once from the SVO files ...", flush=True)
        build_depth_patch_cache(context, raw_stabilized(context, raw), cache_dir, margin_px=args.cache_margin_px)
    cache_meta = json.loads((cache_dir / "depth_cache.json").read_text(encoding="utf-8"))
    if Path(cache_meta["run_root"]).resolve() != context.run_root:
        raise SystemExit("Depth cache belongs to another pose run.")

    print("Unperturbed replay ...", flush=True)
    replay_started = time.perf_counter()
    clean = replay_3d(context, raw, DepthPatchCache(cache_dir))
    replay_seconds = time.perf_counter() - replay_started
    chain = load_rule_chain(rules_run)
    clean_rules = run_rule_chain(chain, clean.payload)
    verification = _verify(pose, clean, chain, clean_rules)
    verification["replay_seconds"] = replay_seconds
    _write_json(output / "json" / "replay_verification.json", verification)
    if not verification["passed"]:
        raise SystemExit(f"Unperturbed replay does not reproduce the runs: {verification['failures']}")
    np.save(output / "replicates" / "clean_keypoints_3d.npy", clean.keypoints_3d)
    _write_json(output / "replicates" / "r000_clean.json", {"replicate": 0, "noise": None, **clean_rules,
                                                            "diagnostics": clean.diagnostics})

    if args.reframed:
        _run_reframed(args, pose_run, rules_run, pose, output, context, raw, cache_dir, chain, clean_rules, verification, started)
        return
    model = estimate_noise_model(context, raw, clean)
    model["scale"] = args.noise_scale
    _write_json(output / "json" / "noise_model.json", model)
    print(f"Replay reproduced the runs in {replay_seconds:.0f} s; noise model written.", flush=True)

    seeds = np.random.SeedSequence(args.seed).spawn(args.replicates)
    init = (str(pose_run), str(rules_run), str(cache_dir), str(output), model, args.noise_scale)
    replicates, failures = _replay_all(args.workers, init, [(index + 1, seeds[index], None) for index in range(args.replicates)], started)
    _summarize(output, clean_rules, replicates, failures, model, verification, args, time.perf_counter() - started)


def _run_reframed(
    args: argparse.Namespace, pose_run: Path, rules_run: Path, pose: dict[str, Any], output: Path, context: Any,
    raw: dict[str, Any], cache_dir: Path, chain: Any, clean_rules: dict[str, Any], verification: dict[str, Any], started: float,
) -> None:
    readings = _resolve(args.readings) if args.readings else output / "readings"
    if args.readings:
        if json.loads((readings / "readings.json").read_text(encoding="utf-8"))["pose_sha256"] != _sha256(
            pose_run / "json" / "vitpose_session_3d.json"
        ):
            raise SystemExit("The readings belong to another pose run.")
    else:
        print(f"Replay reproduced the runs; reading the video in {len(FRAMINGS)} other framings ...", flush=True)
        read_reframed(build_estimator(pose_run, float(pose["sample_fps"])), run_videos(context.session_path), raw, readings)
        _write_json(readings / "readings.json", {"pose_sha256": _sha256(pose_run / "json" / "vitpose_session_3d.json"),
                                                 "framings": {name: asdict(framing) for name, framing in FRAMINGS.items()}})
        _free_gpu()
    init = (str(pose_run), str(rules_run), str(cache_dir), str(output), {}, 1.0, str(readings))
    replicates, failures = _replay_all(args.workers, init, [(row, None, name) for row, name in enumerate(FRAMINGS, start=1)], started)
    args.replicates = len(FRAMINGS)
    _summarize(output, clean_rules, replicates, failures, None, verification, args, time.perf_counter() - started, chain.official_report)


def _free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _replay_all(
    workers: int, init: tuple[Any, ...], tasks: list[tuple[int, Any, str | None]], started: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    replicates: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=init) as pool:
            futures = [pool.submit(_replicate, *task) for task in tasks]
            for done, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                (replicates if "error" not in result else failures).append(result)
                elapsed = time.perf_counter() - started
                print(f"replicate {done}/{len(tasks)} ({'ok' if 'error' not in result else 'failed'}), "
                      f"{elapsed / 60:.1f} min", flush=True)
    replicates.sort(key=lambda item: item["replicate"])
    return replicates, failures


def raw_stabilized(context: Any, raw: dict[str, Any]) -> dict[str, Any]:
    from src.pose2d_stabilization import stabilize_pose2d_sequence

    return {camera: stabilize_pose2d_sequence(raw[camera], context.stabilization) for camera in context.camera_ids}


def _verify(pose: dict[str, Any], clean: Any, chain: Any, clean_rules: dict[str, Any]) -> dict[str, Any]:
    failures = []
    official = np.asarray(pose["keypoints_3d_world"], dtype=float)
    replayed = clean.keypoints_3d
    same_mask = bool(np.array_equal(np.isfinite(official), np.isfinite(replayed)))
    both = np.isfinite(official) & np.isfinite(replayed)
    max_difference = float(np.max(np.abs(official[both] - replayed[both]))) if both.any() else None
    if not same_mask:
        failures.append("valid_keypoints_differ")
    # Floating-point summation order (thread count) changes the last digits only.
    if max_difference is None or max_difference > KEYPOINT_TOLERANCE_M:
        failures.append("keypoints_differ")
    official_results = {
        (item["movement_id"], item["rule_id"]): (item["state"], item["value"])
        for section in chain.official_report["sections"]
        for item in section["results"]
    }
    replay_results = {
        (item["movement_id"], item["rule_id"]): (item["state"], item["value"])
        for item in clean_rules["fixed_timeline"]["results"]
    }
    differing = sorted(key for key in official_results if official_results[key][0] != replay_results.get(key, (None,))[0])
    value_differences = [
        abs(official_results[key][1] - replay_results[key][1])
        for key in official_results
        if key in replay_results
        and isinstance(official_results[key][1], (int, float)) and isinstance(replay_results[key][1], (int, float))
    ]
    missing_values = sorted(
        key for key in official_results
        if key in replay_results and (official_results[key][1] is None) != (replay_results[key][1] is None)
    )
    max_value_difference = max(value_differences, default=0.0)
    if differing:
        failures.append("rule_states_differ")
    if missing_values or max_value_difference > VALUE_TOLERANCE:
        failures.append("rule_values_differ")
    fixed_segments = [
        (segment["movement_id"], segment["start_frame"], segment["end_frame"], segment.get("anchors"))
        for segment in chain.fixed_timeline.get("segments", [])
    ]
    replay_segments = [
        (segment["movement_id"], segment["start_frame"], segment["end_frame"], segment.get("anchors"))
        for segment in clean_rules["segments"]
    ]
    if fixed_segments != replay_segments:
        failures.append("automatic_timeline_differs")
    if clean_rules["resegmented"]["results"] != clean_rules["fixed_timeline"]["results"]:
        failures.append("resegmented_rule_results_differ")
    if clean.diagnostics["crossview_feedback_target_count"]:
        failures.append("crossview_feedback_targets_need_image_inference")
    return {
        "schema_version": 1,
        "passed": not failures,
        "failures": failures,
        "keypoint_max_abs_difference_m": max_difference,
        "valid_keypoint_mask_identical": same_mask,
        "keypoint_tolerance_m": KEYPOINT_TOLERANCE_M,
        "rule_value_max_abs_difference": max_value_difference,
        "rule_value_tolerance": VALUE_TOLERANCE,
        "differing_rule_states": [list(key) for key in differing[:50]],
        "rule_values_missing_on_one_side": [list(key) for key in missing_values[:50]],
        "rule_result_count": len(official_results),
        "diagnostics": clean.diagnostics,
    }


def _init_worker(
    pose_run: str, rules_run: str, cache_dir: str, output: str, model: dict[str, Any], scale: float, readings: str | None = None,
) -> None:
    _below_normal_priority()
    pose, _ = load_run_bound_main_3d_artifact(Path(pose_run) / "json" / "vitpose_session_3d.json")
    context = load_replay_context(pose_run, pose)
    _, raw = load_raw_pose2d(Path(pose_run) / "csv" / "vitpose_keypoints_2d_raw_flat.csv", context.camera_ids)
    _WORKER.update(
        context=context, raw=raw, cache=DepthPatchCache(cache_dir), chain=load_rule_chain(rules_run),
        output=Path(output), model=model, scale=scale, readings=readings,
        clean=np.load(Path(output) / "replicates" / "clean_keypoints_3d.npy"),
    )


def _replicate(index: int, seed: np.random.SeedSequence | None, framing: str | None = None) -> dict[str, Any]:
    target = _WORKER["output"] / "replicates" / f"r{index:03d}.json"
    try:
        if framing is not None:
            source: dict[str, Any] = {"framing": framing}
            perturbed = load_reframed(Path(_WORKER["readings"]), framing, _WORKER["raw"])
        else:
            source = {"seed_entropy": str(seed.entropy), "seed_spawn_key": list(seed.spawn_key)}
            perturbed = perturb_raw_pose2d(_WORKER["raw"], _WORKER["model"], np.random.default_rng(seed), scale=_WORKER["scale"])
        replay = replay_3d(_WORKER["context"], perturbed, _WORKER["cache"])
        rules = run_rule_chain(_WORKER["chain"], replay.payload)
        result = {
            "replicate": index,
            **source,
            **rules,
            "diagnostics": replay.diagnostics,
            "displacement_cm": _displacement(_WORKER["clean"], replay.keypoints_3d),
        }
    except Exception as exc:  # a failed replicate is reported, never dropped silently
        result = {"replicate": index, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    _write_json(target, result)
    return result


def _displacement(clean: np.ndarray, replay: np.ndarray) -> dict[str, Any]:
    distance = np.linalg.norm(replay - clean, axis=-1) * 100.0
    output = {}
    for name, joints in GROUPS.items():
        values = distance[:, list(joints)]
        values = values[np.isfinite(values)]
        output[name] = {
            "median": float(np.median(values)) if values.size else None,
            "p95": float(np.percentile(values, 95)) if values.size else None,
            "count": int(values.size),
        }
    return output


def _summarize(
    output: Path, clean_rules: dict[str, Any], replicates: list[dict[str, Any]], failures: list[dict[str, Any]],
    model: dict[str, Any] | None, verification: dict[str, Any], args: argparse.Namespace, seconds: float,
    official_report: dict[str, Any] | None = None,
) -> None:
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "sensitivity_analysis_not_accuracy",
        "interpretation": (
            "How often each rule result of this recording stays the same when the 2D keypoints are re-drawn with "
            "noise of the size measured in the recording. A stable result can still be wrong; this is not a "
            "comparison with expert judgement or ground truth. No result carries points."
        ),
        "replicates_requested": args.replicates,
        "replicates_completed": len(replicates),
        "replicates_failed": len(failures),
        "failures": [{"replicate": item["replicate"], "error": item["error"]} for item in failures],
        "seed": args.seed,
        "noise_scale": args.noise_scale,
        "seconds": seconds,
        "rule_catalogue": args.rules_run_catalogue,
        "replay_verification": {key: verification[key] for key in ("passed", "keypoint_max_abs_difference_m")},
        "noise_model": "json/noise_model.json",
        "pipeline_diagnostics": _diagnostic_summary(replicates),
        "displacement_cm": _displacement_summary(replicates),
        "modes": {},
    }
    if model is None:
        summary.update({
            "interpretation": (
                "How the rule results of this recording change when the pose model reads the same video with the crop "
                "around the athlete moved, resized or turned a little. An error that is the same in every framing stays "
                "invisible; this is not a comparison with expert judgement or ground truth. No result carries points."
            ),
            "seed": None, "noise_scale": None, "noise_model": None,
            "framings": [item["framing"] for item in replicates],
            "allowance_check": summarize_allowances(
                official_report, clean_rules["fixed_timeline"], {item["framing"]: item["fixed_timeline"] for item in replicates}),
        })
    rows = []
    for mode in ("fixed_timeline", "resegmented"):
        result = summarize_replicates(clean_rules[mode], [item[mode] for item in replicates])
        summary["modes"][mode] = result
        for row in result["results"]:
            rows.append({**row, "mode": mode, "state_counts": json.dumps(row["state_counts"], ensure_ascii=False)})
    _write_json(output / "json" / "rule_stability_summary.json", summary)
    with (output / "csv" / "rule_stability.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in SUMMARY_FIELDS})


def _diagnostic_summary(replicates: list[dict[str, Any]]) -> dict[str, Any]:
    if not replicates:
        return {}
    diagnostics = [item["diagnostics"] for item in replicates]
    return {
        "depth_final_gate_passed": sum(1 for item in diagnostics if item["depth_final_gate_passed"]),
        "global_optimization_fallback": sum(1 for item in diagnostics if item["global_optimization_fallback"]),
        "crossview_feedback_targets": sum(1 for item in diagnostics if item["crossview_feedback_target_count"]),
        "depth_cache_misses_total": int(sum(item["depth_cache_misses"] or 0 for item in diagnostics)),
        "valid_body_ratio_min": float(min(item["valid_body_ratio"] for item in diagnostics)),
    }


def _displacement_summary(replicates: list[dict[str, Any]]) -> dict[str, Any]:
    if not replicates:
        return {}
    return {
        name: {
            "median_of_medians": float(np.median([item["displacement_cm"][name]["median"] for item in replicates])),
            "median_of_p95": float(np.median([item["displacement_cm"][name]["p95"] for item in replicates])),
        }
        for name in GROUPS
    }


def _require_same_session(context: Any) -> None:
    snapshot = context.run_root / "config" / "session.yaml"
    if context.session_path != snapshot and context.session_path.read_bytes() != snapshot.read_bytes():
        raise SystemExit(f"Session file changed since the pose run: {context.session_path}")


def _below_normal_priority() -> None:
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write("\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()
