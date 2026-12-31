"""Pose-driven movement and phase boundary diagnostics.

The detector is stand-alone: it finds motion episodes in the BODY-17 signal,
chooses the run of episodes whose headings match the PoomsaeSpec directions (so
the number of movements is detected, not given), times every phase from a named
physical event (``movement_phases``), and can write an automatic, provisional
MovementTimeline for the rules. A labelled timeline, when given, is used only for
the comparison report. Nothing here authorizes a score or an automatic deduction.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.frame_windows import frames_at_rate
from src.poomsae_scoring.contracts import (
    ScoringContractError,
    validate_movement_timeline,
    validate_poomsae_spec,
)
from src.poomsae_scoring.sequence_findings import (
    doubtful_movements,
    extra_techniques,
    left_out_movements,
    repeats_of_the_one_before,
    stands_ready,
    wrong_hand_blocks,
)
from src.poomsae_scoring.timeline_review import timeline_review_status
from src.poomsae_scoring.fixation import (
    SEGMENTATION_ENERGY_JOINTS, SEGMENTATION_ENERGY_SIGNAL, SEGMENTATION_MINIMUM_FINITE_JOINTS,
    FixationParameters, build_fixation_timing_diagnostics, evaluate_fixation_candidates, prepare_fixation_signals,
    short_gap_frames,
)
from src.poomsae_scoring.movement_phases import (
    FIRST_MOVEMENT_SEARCH_SEC, align_sequence, atom_cues, centered_median, end_moment_evidence, end_moment_range, movement_start, phase_anchors, raised_foot, _technique_side,
    spec_has_identity_cues, split_atoms,
)


# Atoms closer than this belong to one continuous motion (no pause between them).
CONTINUATION_GAP_SEC = 0.3
AUTOMATIC_SEGMENTATION_STATUS = "automatic_segmentation_diagnostic_only"


def build_automatic_segmentation_diagnostics(
    pose_payload: dict[str, Any],
    poomsae_spec: dict[str, Any],
    reference_timeline: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build scoreless automatic movement/phase proposals and frame rows."""
    spec = validate_poomsae_spec(poomsae_spec)
    timeline = validate_movement_timeline(reference_timeline, spec) if reference_timeline is not None else None
    points = np.asarray(pose_payload.get("keypoints_3d_world"), dtype=float)
    if points.ndim != 3 or points.shape[1:] != (133, 3) or points.shape[0] == 0:
        raise ScoringContractError("automatic segmentation requires keypoints_3d_world[t,133,3]")
    if timeline is not None and points.shape[0] != int(timeline["frame_count"]):
        raise ScoringContractError("pose frame count does not match the reference timeline")
    fps = float(pose_payload.get("sample_fps") or (timeline["fps"] if timeline else 0))
    if not np.isfinite(fps) or fps <= 0 or (timeline is not None and not np.isclose(fps, float(timeline["fps"]), atol=1e-9)):
        raise ScoringContractError("pose FPS does not match the reference timeline")

    # Stand-alone: the whole spec is the scope; how many movements the recording holds
    # is detected, never read from the reference timeline.
    detection = detect_automatic_segments(points, fps=fps, movements=list(spec["movements"]), quality=pose_payload)
    observed_ids = [segment["movement_id"] for segment in detection["segments"]]
    expected_count = len(movements_in_span(
        [movement["movement_id"] for movement in spec["movements"]], observed_ids, detection["selection"].get("start_status")))
    comparison = compare_segments_to_reference(detection["segments"], timeline["segments"] if timeline else [], fps=fps)
    reference_review = timeline_review_status(timeline) if timeline else {"status": "not_supplied", "reason": "unlabelled_recording"}
    comparison["reference_review_status"] = reference_review
    for row in comparison["movements"]:
        row["reference_review_status"] = timeline_review_status(timeline, row["movement_id"])
        for phase_id, phase in row.get("phases", {}).items():
            phase["reference_review_status"] = timeline_review_status(
                timeline, row["movement_id"], phase_id
            )
    frame_rows = _frame_rows(
        detection["motion_energy"],
        detection["smoothed_motion_energy"],
        detection["segments"],
        detection["thresholds"],
        fps,
    )
    for row in frame_rows:
        index = row["frame_index"]
        for name, values in detection["component_signals"].items():
            row[f"fixation_{name}_speed"] = _finite_or_none(values[index])
        candidate = next((item for item in detection["fixation_candidates"] if item["start_frame"] <= index <= item["end_frame"]), None)
        row["fixation_candidate_id"] = candidate["candidate_episode_id"] if candidate else None
        row["fixation_candidate_status"] = candidate["status"] if candidate else None
        row["is_supported_fixation"] = bool(candidate and candidate["fixation_frame"] == index)
    report = {
        "schema_version": 2,
        "frame_count": len(points),
        "fps": fps,
        "status": AUTOMATIC_SEGMENTATION_STATUS,
        "poomsae": {"poomsae_id": spec["poomsae_id"], "version": spec["version"]},
        "movement_timeline_id": timeline["timeline_id"] if timeline else None,
        "reference_review_status": reference_review,
        "accuracy_claim_allowed": False,
        "selected_scope_movement_ids": observed_ids,
        "movement_presence": detection["movement_presence"],
        "recording_start": detection["selection"].get("start_status", "form_start"),
        "ready_before_first_movement": detection["ready_before_first_movement"],
        "sequence_findings": detection["sequence_findings"],
        "detector": {
            "signal": SEGMENTATION_ENERGY_SIGNAL,
            "smoothing": "centered_nanmedian",
            "selection": detection["selection"],
            "parameters": detection["parameters"],
            "thresholds": detection["thresholds"],
            "valid_signal_ratio": detection["valid_signal_ratio"],
            "fixation": detection["fixation_detector"],
        },
        "summary": {
            "expected_movement_count": expected_count,
            "detected_candidate_count": len(detection["candidate_episodes"]),
            "selected_movement_count": len(detection["segments"]),
            "movement_count_match": len(detection["segments"]) == expected_count,
            "end_moment_not_seen_ids": [s["movement_id"] for s in detection["segments"] if s["end_moment"]["status"] == "not_seen"],
            "end_moment_not_clear_ids": [s["movement_id"] for s in detection["segments"] if s["end_moment"]["status"] == "not_clear"],
            "end_moment_uncertain_ids": [
                s["movement_id"] for s in detection["segments"] if s["end_moment"].get("range", {}).get("timing") == "uncertain"],
            "not_found_movement_ids": [key for key, row in detection["movement_presence"].items() if row["status"] == "not_found"],
            "unclear_movement_ids": [key for key, row in detection["movement_presence"].items() if row["status"] == "unclear"],
            "unclear_boundary_ids": [s["movement_id"] for s in detection["segments"] if s["boundary_status"] == "unclear"],
            "start_boundary_mae_frames": comparison["summary"]["start_boundary_mae_frames"],
            "end_boundary_mae_frames": comparison["summary"]["end_boundary_mae_frames"],
            "phase_anchor_mae_frames": comparison["summary"]["phase_anchor_mae_frames"],
            "phase_anchor_max_error_frames": comparison["summary"]["phase_anchor_max_error_frames"],
            "fixation_observed_count": sum(row["status"] == "hold_observed" for row in detection["fixation_candidates"]),
            "fixation_unresolved_count": sum(row["status"] != "hold_observed" for row in detection["fixation_candidates"]),
            "reference_review_status": reference_review,
            "accuracy_claim_allowed": False,
        },
        "candidate_episodes": detection["candidate_episodes"],
        "segments": detection["segments"],
        "fixation_candidates": detection["fixation_candidates"],
        "fixation_timing_diagnostics": detection["fixation_timing_diagnostics"],
        "reference_comparison": comparison,
        "safety_contract": {
            "diagnostic_only": True,
            "confirmed_timeline_replacement_allowed": False,
            "score_claim_allowed": False,
            "automatic_deduction_allowed": False,
            "accuracy_claim_allowed": False,
            "boundary_detection_uses_reference_frames": False,
            "reference_timeline_used_only_for_scope_ids_and_post_detection_comparison": True,
            "manual_labels_used_for_fixation_detection_or_thresholds": False,
            "movement_identity_is_scope_order_hypothesis": True,
        },
        "interpretation": (
            "Sabitleme adayları el, ayak, pelvis ve gövdenin kalite kapılı hareket kanıtından önerilir. "
            "Elle işaretler doğru kabul edilmez ve dedektörü ayarlamak için kullanılmaz. "
            "Hareket kimliği kapsam sırasına dayalı varsayımdır; diğer fazlar yaklaşık önerilerdir. "
            "Bulunamayan hareket yapılmamış olabilir ya da kayıt ondan sonra başlamış olabilir; "
            "emin olunamayan hareket ayrıca işaretlenir. İkisi de videoda kontrol edilir, puan etkisi yoktur. "
            "Girdi zaman çizelgesi değiştirilmez. Kare farkları bu çizelgeyle uyumu gösterir; "
            "onay kaydı eksikse doğrulanmamış taslakla karşılaştırmadır. İnceleme kaydı bulunsa "
            "bile bu tek kayıt karşılaştırması bağımsız doğruluk, puan veya kesinti kanıtı değildir."
        ),
    }
    return report, frame_rows


def movements_in_span(order: list[str], found: list[str], start_status: str | None) -> list[str]:
    """The movements this recording should hold: all of the form up to the last one found.

    A recording that starts in the middle of the form is only asked for the movements
    from its first one on.
    """
    if not found:
        return []
    first = order.index(found[0]) if start_status == "recording_starts_later" else 0
    return order[first:order.index(found[-1]) + 1]


def detect_automatic_segments(
    keypoints_3d: np.ndarray,
    *,
    fps: float,
    movements: list[dict[str, Any]],
    quality: dict[str, Any] | None = None,
    fixation_parameters: FixationParameters | None = None,
) -> dict[str, Any]:
    """Detect a contiguous movement sequence without using reference boundaries."""
    points = np.asarray(keypoints_3d, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (133, 3) or points.shape[0] == 0:
        raise ScoringContractError("keypoints_3d must have shape [t,133,3]")
    if not np.isfinite(fps) or fps <= 0:
        raise ScoringContractError("fps must be finite and positive")
    if not movements:
        raise ScoringContractError("movements must be a non-empty list")
    for movement in movements:
        if not isinstance(movement.get("movement_id"), str) or not movement["movement_id"]:
            raise ScoringContractError("each movement requires movement_id")
        phases = movement.get("phases")
        if not isinstance(phases, list) or not phases:
            raise ScoringContractError("each movement requires an ordered phase list")

    signals = prepare_fixation_signals(points, fps, quality=quality, parameters=fixation_parameters)
    # Episode detection uses the quality-gated BODY-17 energy, never the hold channels.
    energy = signals["segmentation_motion_energy"]
    smoothing_frames = _odd_frames(fps * 0.083, minimum=3)
    smoothed = _rolling_nanmedian(energy, smoothing_frames)
    smoothed[~np.isfinite(energy)] = np.nan
    usable_motion = np.any(np.isfinite(smoothed) & (smoothed > 1e-12))
    high_threshold = _finite_motion_threshold(smoothed) if usable_motion else None
    onset_threshold = high_threshold * 0.5 if high_threshold is not None else None
    # 50 ms. A technique on the spot moves the body little: at 30 fps it is above the threshold for two frames.
    min_active_frames = frames_at_rate(3, fps, minimum=2)
    merge_gap_frames = short_gap_frames(fps)
    active = np.isfinite(smoothed) & (smoothed >= onset_threshold) if onset_threshold is not None else np.zeros(len(points), dtype=bool)
    episodes = _merge_runs(
        _contiguous_runs(active, min_active_frames),
        max_gap_frames=merge_gap_frames,
        valid=np.isfinite(smoothed),
    )
    if onset_threshold is not None:
        episodes = _through_lost_points(episodes, smoothed, onset_threshold, merge_gap_frames)
    # Over-segment at deep internal valleys; the alignment merges atoms back.
    side_speeds = {side: centered_median(signals["hand_observations"][f"{side}_hand"]["body_frame"], smoothing_frames)
                   for side in ("left", "right")}
    hand_speed = np.fmax(side_speeds["left"], side_speeds["right"])
    # Split only when the alignment can merge atoms back by identity; the gap-cluster
    # fallback counts whole episodes.
    atoms = split_atoms(smoothed, episodes, fps, hands=hand_speed) if spec_has_identity_cues(movements) else list(episodes)
    episode_rows = [_episode_row(index, start, end, smoothed, fps) for index, (start, end) in enumerate(atoms)]
    fixation_candidates = evaluate_fixation_candidates(signals, episode_rows)
    evidence_by_id = {row["candidate_episode_id"]: row for row in fixation_candidates}
    # Cues are read on quality-gated points only.
    observed = _quality_masked(points, quality)
    ready_offset = int(round(0.25 * fps))
    cues = []
    for row in episode_rows:
        evidence = evidence_by_id[row["candidate_episode_id"]]
        completion_frame = evidence["technique_completion"]["frame"]
        if completion_frame is None:
            completion_frame = evidence["fixation_frame"] if evidence["fixation_frame"] is not None else row["end_frame"]
        hand_peaks = {}
        for side in ("left", "right"):
            block = side_speeds[side][int(row["start_frame"]):int(row["end_frame"]) + 1]
            hand_peaks[side] = float(np.nanmax(block)) if np.any(np.isfinite(block)) else None
        cue = atom_cues(observed, int(completion_frame), max(0, int(row["start_frame"]) - ready_offset), hand_peaks, fps)
        # Before the form both feet stand side by side and both fists are alike; one foot
        # and one hand in front is the end of a technique. Read where the body is stillest
        # before this motion: the hands leave that pose early.
        search = smoothed[max(0, int(row["peak_frame"]) - int(round(FIRST_MOVEMENT_SEARCH_SEC * fps))):int(row["peak_frame"]) + 1]
        still = int(row["peak_frame"]) - len(search) + 1 + int(np.nanargmin(search))
        before = atom_cues(observed, still, still, fps=fps)
        cue["starts_from_technique"] = before["lead_foot"] is not None and before["active_hand"] is not None
        following = next((other for other in episode_rows if other["start_frame"] > row["end_frame"]), None)
        cue["continues_into_next"] = following is not None and (
            int(following["start_frame"]) - int(row["end_frame"]) <= int(round(CONTINUATION_GAP_SEC * fps)))
        cue["start_frame"] = int(row["start_frame"])
        cue["hold_observed"] = evidence["status"] == "hold_observed"
        cue["raised_foot"] = raised_foot(
            observed, int(cues[-1]["completion_frame"]) if cues else 0, int(completion_frame))
        cue["foot_in_air"] = raised_foot(observed, int(completion_frame), int(completion_frame)) is not None
        cues.append(cue)
    if not episode_rows:
        groups, selection = [], {"status": "no_motion_episode"}
    elif spec_has_identity_cues(movements):
        groups, selection = align_sequence(cues, movements)
    else:
        groups, selection = [], {"status": "spec_without_identity_cues"}
    if not groups:
        # No motion or no identity evidence to align with: the gap-cluster rule.
        fallback_indices, fallback = _select_episode_sequence(episode_rows, len(movements), fps)
        selection = {**fallback, "alignment": selection}
        groups = [(index, index) for index in fallback_indices]
    # The alignment may leave movements out; without it the movements are a prefix.
    performed = [movements[index] for index in selection.get("movement_indices", range(len(groups)))]
    presence = {
        movements[row["movement_index"]]["movement_id"]: {key: row[key] for key in ("status", "margin_to_opposite")}
        for row in selection.get("movement_presence", [])
    }
    unclear_boundaries = {movements[index]["movement_id"] for index in selection.get("unclear_boundary_indices", [])}
    selection["selected_candidate_episode_ids"] = [index for low, high in groups for index in range(low, high + 1)]

    # Movement starts: the onset of the rise out of the stillest frame after the
    # previous technique completion (first movement: a bounded search before its peak).
    def completion_of(atom: int) -> int:
        return int(cues[atom]["completion_frame"])

    starts: list[dict[str, Any]] = []
    for position, (low_atom, _high_atom) in enumerate(groups):
        peak_frame = int(episode_rows[low_atom]["peak_frame"])
        if position == 0:
            # Not bounded by the previous atom: a chambering atom that the alignment
            # left outside the first movement still starts it. The stillest frame of
            # the search window (the ready stance) separates it from stray motion.
            low = max(0, peak_frame - int(round(FIRST_MOVEMENT_SEARCH_SEC * fps)))
        else:
            low = completion_of(groups[position - 1][1])
        found = movement_start(smoothed, min(low, peak_frame - 1), peak_frame, fps)
        if found is None:
            found = {"onset_frame": int(episode_rows[low_atom]["start_frame"]), "method": "motion_episode_start_fallback"}
        if position > 0:
            # Never start before the previous technique has completed.
            found["onset_frame"] = max(int(found["onset_frame"]), completion_of(groups[position - 1][1]) + 1)
        starts.append(found)

    segments: list[dict[str, Any]] = []
    valid_signal_ratio = float(np.mean(np.isfinite(smoothed)))
    cue_checks = selection.get("cue_checks") or []
    for index, (movement, (low_atom, high_atom)) in enumerate(zip(performed, groups, strict=True)):
        start = int(starts[index]["onset_frame"])
        end = int(starts[index + 1]["onset_frame"]) - 1 if index + 1 < len(groups) else points.shape[0] - 1
        first_episode, episode = episode_rows[low_atom], episode_rows[high_atom]
        evidence = evidence_by_id[episode["candidate_episode_id"]]
        completion = evidence["technique_completion"]
        fixation = min(max(completion_of(high_atom), start), end)
        anchors, phase_evidence = phase_anchors(
            signals, observed, movement, start=start, fixation=fixation, end=end, active_end=int(episode["end_frame"]))
        end_moment = end_moment_evidence(
            signals, observed, _technique_side(movement, final=True), start=start, fixation=int(anchors.get("fixation", fixation)), end=end,
            slowdown_observed=completion["status"] == "observed"
            or phase_evidence.get("fixation", {}).get("method") == "technique_completion_after_final_strike")
        if end_moment["status"] == "seen":
            end_moment["range"] = end_moment_range(
                signals, observed, movement, episode_start=int(episode["start_frame"]), episode_end=int(episode["end_frame"]),
                search_end=int(evidence["end_frame"]), start=start, fixation=int(anchors.get("fixation", fixation)), end=end)
        anchor_methods = {phase: row.get("method") for phase, row in phase_evidence.items() if phase in anchors}
        phase_evidence["preparation"] = {**phase_evidence.get("preparation", {}), **{
            key: value for key, value in starts[index].items() if key != "onset_frame"}}
        peak = max(float(row["peak_motion_energy_mps"]) for row in episode_rows[low_atom:high_atom + 1])
        strength = min(max(peak / high_threshold - 1.0, 0.0), 1.0) if high_threshold > 0 else 0.0
        selection_bonus = 1.0 if selection["status"] in {"exact_cluster_match", "cue_consistent_sequence"} else 0.5
        confidence = round(min(0.95, 0.55 + 0.15 * strength + 0.15 * valid_signal_ratio + 0.10 * selection_bonus), 4)
        checks = cue_checks[index] if index < len(cue_checks) else None
        segments.append(
            {
                "sequence_index": movements.index(movement) + 1,
                "movement_id": movement["movement_id"],
                "start_frame": start,
                "end_frame": end,
                "start_time_sec": round(start / fps, 6),
                "end_time_sec": round(end / fps, 6),
                "anchors": anchors,
                "anchor_methods": anchor_methods,
                "phase_evidence": phase_evidence,
                "identity_checks": checks,
                "presence": presence.get(movement["movement_id"]),
                "boundary_status": "unclear" if movement["movement_id"] in unclear_boundaries else "readings_agree",
                "direction_check": None if checks is None else checks["heading"],
                "alignment_status": selection["status"],
                "confidence": confidence,
                "confidence_kind": "uncalibrated_motion_heuristic_not_probability",
                "fixation_status": evidence["status"],
                "technique_completion": completion,
                "end_moment": end_moment,
                "hold": {
                    "status": evidence["status"],
                    "onset_frame": evidence["fixation_frame"],
                    "end_frame": evidence["hold_end_frame"],
                    "duration_sec": evidence["hold_duration_sec"],
                    "onset_after_completion_frames": (
                        None if evidence["fixation_frame"] is None or completion["frame"] is None
                        else int(evidence["fixation_frame"]) - int(completion["frame"])
                    ),
                    "reason": evidence["reason"],
                },
                "label_status": "automatic_diagnostic",
                "motion_episode": {
                    "candidate_episode_ids": list(range(low_atom, high_atom + 1)),
                    "candidate_episode_id": episode["candidate_episode_id"],
                    "active_start_frame": int(first_episode["start_frame"]),
                    "active_end_frame": int(episode["end_frame"]),
                    "peak_motion_energy_mps": peak,
                },
            }
        )

    # The recording may open with another movement; only a ready stance shows which way is forward.
    facing = float(selection.get("start_facing_deg") or 0.0)
    ready_before = bool(segments) and facing == 0.0 and stands_ready(observed, int(segments[0]["start_frame"]), fps)
    findings: list[dict[str, Any]] = []
    if "movement_indices" in selection:
        findings = extra_techniques(cues, groups, performed, movements, segments, observed, facing) + left_out_movements(
            segments, [movement["movement_id"] for movement in movements], observed, ready_before_first=ready_before, fps=fps)
        findings += wrong_hand_blocks(segments, findings, cues, movements)
        findings += repeats_of_the_one_before(segments, findings, cues, movements)
        findings += doubtful_movements(segments, findings, cues, movements)
    return {
        "motion_energy": energy,
        "smoothed_motion_energy": smoothed,
        "thresholds": {
            "high_motion_mps": _finite_or_none(high_threshold),
            "movement_onset_mps": _finite_or_none(onset_threshold),
        },
        "parameters": {
            "signal_joint_indices": list(SEGMENTATION_ENERGY_JOINTS),
            "signal_minimum_finite_joints": SEGMENTATION_MINIMUM_FINITE_JOINTS,
            "smoothing_frames": smoothing_frames,
            "minimum_active_frames": min_active_frames,
            "merge_gap_frames": merge_gap_frames,
        },
        "valid_signal_ratio": round(valid_signal_ratio, 6),
        "candidate_episodes": episode_rows,
        "selection": selection,
        "movement_presence": presence,
        "ready_before_first_movement": ready_before,
        "sequence_findings": sorted(findings, key=lambda item: item["start_frame"]),
        "segments": segments,
        "fixation_candidates": fixation_candidates,
        "fixation_timing_diagnostics": build_fixation_timing_diagnostics(signals, fixation_candidates),
        "component_signals": signals["channels"],
        "fixation_detector": {
            "parameter_origin": "engineering_defaults_not_expert_validated",
            "timing_support_is_statistical_confidence_interval": False,
            **{key: value for key, value in signals.items()
               if key not in {"channels", "raw_channels", "hand_observations", "foot_observations", "segmentation_motion_energy", "times"}},
        },
    }



def _quality_masked(points: np.ndarray, quality: dict[str, Any] | None) -> np.ndarray:
    """Points with unsupported samples removed (reliability mask, when supplied)."""
    mask = None if quality is None else quality.get("reliability_valid_mask")
    if mask is None:
        return points
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != points.shape[:2]:
        raise ScoringContractError("reliability_valid_mask shape does not match keypoints_3d")
    return np.where(mask[:, :, None], points, np.nan)


def compare_segments_to_reference(
    proposed_segments: list[dict[str, Any]],
    reference_segments: list[dict[str, Any]],
    *,
    fps: float,
) -> dict[str, Any]:
    """Compare already-detected proposals to a reference; never alter proposals."""
    proposed_by_id = {segment["movement_id"]: segment for segment in proposed_segments}
    rows: list[dict[str, Any]] = []
    start_errors: list[int] = []
    end_errors: list[int] = []
    anchor_errors: list[int] = []
    fixation_errors: list[int] = []
    for reference in reference_segments:
        movement_id = reference["movement_id"]
        proposed = proposed_by_id.get(movement_id)
        if proposed is None:
            rows.append({"movement_id": movement_id, "status": "not_detected"})
            continue
        start_delta = int(proposed["start_frame"]) - int(reference["start_frame"])
        end_delta = int(proposed["end_frame"]) - int(reference["end_frame"])
        start_errors.append(abs(start_delta))
        end_errors.append(abs(end_delta))
        phase_rows: dict[str, Any] = {}
        for phase_id, reference_frame in reference.get("anchors", {}).items():
            proposed_frame = proposed.get("anchors", {}).get(phase_id)
            if proposed_frame is None:
                phase_rows[phase_id] = {"status": "not_detected"}
                continue
            delta = int(proposed_frame) - int(reference_frame)
            anchor_errors.append(abs(delta))
            if phase_id == "fixation":
                fixation_errors.append(abs(delta))
            phase_rows[phase_id] = {
                "status": "compared",
                "proposed_frame": int(proposed_frame),
                "reference_frame": int(reference_frame),
                "delta_frames": delta,
                "absolute_error_frames": abs(delta),
                "absolute_error_sec": round(abs(delta) / fps, 6),
            }
        rows.append(
            {
                "movement_id": movement_id,
                "status": "compared",
                "start": _boundary_comparison(proposed["start_frame"], reference["start_frame"], fps),
                "end": _boundary_comparison(proposed["end_frame"], reference["end_frame"], fps),
                "phases": phase_rows,
            }
        )
    return {
        "status": "same_pose_reference_comparison",
        "reference_review_status": {
            "status": "unverified",
            "reason": "timeline_review_not_supplied",
        },
        "accuracy_claim_allowed": False,
        "interpretation": (
            "MAE/error alanları verilen iki etiket dizisi arasındaki kare farklarıdır. "
            "Bağımsız ground-truth doğruluğu olarak yorumlanamaz."
        ),
        "summary": {
            "reference_movement_count": len(reference_segments),
            "compared_movement_count": sum(1 for row in rows if row["status"] == "compared"),
            "start_boundary_mae_frames": _mean_or_none(start_errors),
            "end_boundary_mae_frames": _mean_or_none(end_errors),
            "phase_anchor_mae_frames": _mean_or_none(anchor_errors),
            "phase_anchor_max_error_frames": max(anchor_errors) if anchor_errors else None,
            "phase_anchor_mae_sec": (
                None if not anchor_errors else round(float(np.mean(anchor_errors)) / fps, 6)
            ),
            # The fixation anchor is the frame the technical rules read; its agreement
            # with the reference is reported on its own, not mixed with other phases.
            "fixation_compared_count": len(fixation_errors),
            "fixation_anchor_mae_frames": _mean_or_none(fixation_errors),
            "fixation_anchor_max_error_frames": max(fixation_errors) if fixation_errors else None,
        },
        "movements": rows,
    }


def _rolling_nanmedian(values: np.ndarray, window: int) -> np.ndarray:
    radius = window // 2
    padded = np.pad(np.asarray(values, dtype=float), (radius, radius), constant_values=np.nan)
    output = np.full(values.shape, np.nan, dtype=float)
    for index in range(values.size):
        window_values = padded[index : index + window]
        finite = window_values[np.isfinite(window_values)]
        if finite.size:
            output[index] = float(np.median(finite))
    return output


def adaptive_motion_threshold(energy: np.ndarray) -> float:
    finite = np.asarray(energy, dtype=float)
    finite = finite[np.isfinite(finite) & (finite >= 0)]
    if finite.size == 0:
        return float("inf")
    median = float(np.median(finite))
    lower_bound = float(np.percentile(finite, 25))
    upper_bound = float(np.percentile(finite, 75))
    mad = float(np.median(np.abs(finite - median)))
    if mad > 1e-12:
        robust_threshold = median + 2.5 * 1.4826 * mad
        return max(min(robust_threshold, upper_bound), lower_bound)
    mean = float(np.mean(finite))
    std = float(np.std(finite))
    if std > 1e-12:
        return max(min(mean + 0.5 * std, upper_bound), lower_bound, 0.0)
    return median if median > 0.0 else float("inf")


def _finite_motion_threshold(values: np.ndarray) -> float:
    threshold = float(adaptive_motion_threshold(values))
    finite_positive = values[np.isfinite(values) & (values > 1e-12)]
    if finite_positive.size == 0:
        raise ScoringContractError("automatic segmentation has no finite positive motion signal")
    if not np.isfinite(threshold) or threshold <= 1e-12:
        threshold = float(np.percentile(finite_positive, 35))
    return threshold


def _contiguous_runs(mask: np.ndarray, minimum_frames: int) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends, strict=True)
        if end - start + 1 >= minimum_frames
    ]


def _merge_runs(runs: list[tuple[int, int]], *, max_gap_frames: int, valid: np.ndarray) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] - 1 <= max_gap_frames and np.all(valid[merged[-1][1] + 1:start]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _through_lost_points(
    episodes: list[tuple[int, int]], energy: np.ndarray, threshold: float, max_gap_frames: int,
) -> list[tuple[int, int]]:
    """Carry an episode that stops at lost points on to where the motion is seen to end.

    Losing the points is not stopping. The episode runs on through unseen frames, at most
    ``max_gap_frames`` in a row, until a seen frame is slow or the next episode begins.
    """
    result = []
    for index, (start, end) in enumerate(episodes):
        limit = episodes[index + 1][0] if index + 1 < len(episodes) else len(energy)
        last, frame = end, end + 1
        while frame < limit and frame - last <= max_gap_frames:
            if np.isfinite(energy[frame]):
                if energy[frame] < threshold:
                    last = frame - 1
                    break
                last = frame
            frame += 1
        result.append((start, last))
    return result


def _episode_row(index: int, start: int, end: int, energy: np.ndarray, fps: float) -> dict[str, Any]:
    window = energy[start : end + 1]
    peak_offset = int(np.nanargmax(window))
    return {
        "candidate_episode_id": index,
        "start_frame": start,
        "end_frame": end,
        "start_time_sec": round(start / fps, 6),
        "end_time_sec": round(end / fps, 6),
        "duration_sec": round((end - start + 1) / fps, 6),
        "peak_frame": start + peak_offset,
        "peak_motion_energy_mps": round(float(window[peak_offset]), 9),
        "mean_motion_energy_mps": round(float(np.mean(window[np.isfinite(window)])), 9),
    }


def _select_episode_sequence(
    episodes: list[dict[str, Any]],
    expected_count: int,
    fps: float,
) -> tuple[list[int], dict[str, Any]]:
    if not episodes:
        return [], {"status": "no_motion_episode", "selected_candidate_episode_ids": []}
    if len(episodes) < expected_count:
        return [], {"status": "ambiguous_episode_count", "selected_candidate_episode_ids": []}
    if len(episodes) == expected_count:
        status = "exact_episode_count"
        ids = list(range(len(episodes)))
        return ids, {"status": status, "selected_candidate_episode_ids": ids}

    gaps = [
        int(episodes[index]["start_frame"]) - int(episodes[index - 1]["end_frame"]) - 1
        for index in range(1, len(episodes))
    ]
    gap_array = np.asarray(gaps, dtype=float)
    median_gap = float(np.median(gap_array))
    mad_gap = float(np.median(np.abs(gap_array - median_gap)))
    split_gap = max(int(round(fps * 0.75)), int(round(median_gap + 2.0 * 1.4826 * mad_gap)))
    clusters: list[list[int]] = [[0]]
    for index, gap in enumerate(gaps, start=1):
        if gap > split_gap:
            clusters.append([index])
        else:
            clusters[-1].append(index)
    exact = [cluster for cluster in clusters if len(cluster) == expected_count]
    if len(exact) == 1:
        selected = exact[0]
        return selected, {
            "status": "exact_cluster_match",
            "split_gap_frames": split_gap,
            "cluster_sizes": [len(cluster) for cluster in clusters],
            "selected_candidate_episode_ids": selected,
        }

    return [], {
        "status": "ambiguous_episode_count",
        "split_gap_frames": split_gap,
        "cluster_sizes": [len(cluster) for cluster in clusters],
        "selected_candidate_episode_ids": [],
    }


def _frame_rows(
    energy: np.ndarray,
    smoothed: np.ndarray,
    segments: list[dict[str, Any]],
    thresholds: dict[str, float],
    fps: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame_index in range(energy.size):
        segment = next(
            (
                item
                for item in segments
                if int(item["start_frame"]) <= frame_index <= int(item["end_frame"])
            ),
            None,
        )
        rows.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": round(frame_index / fps, 6),
                "body_motion_energy_mps": _finite_or_none(energy[frame_index]),
                "smoothed_motion_energy_mps": _finite_or_none(smoothed[frame_index]),
                "above_onset_threshold": bool(
                    thresholds["movement_onset_mps"] is not None and np.isfinite(smoothed[frame_index])
                    and smoothed[frame_index] >= thresholds["movement_onset_mps"]
                ),
                "above_high_motion_threshold": bool(
                    thresholds["high_motion_mps"] is not None and np.isfinite(smoothed[frame_index])
                    and smoothed[frame_index] >= thresholds["high_motion_mps"]
                ),
                "movement_id": None if segment is None else segment["movement_id"],
                "is_fixation_anchor": bool(
                    segment is not None and frame_index == segment["anchors"].get("fixation")
                ),
            }
        )
    return rows


def _boundary_comparison(proposed: Any, reference: Any, fps: float) -> dict[str, Any]:
    proposed_frame = int(proposed)
    reference_frame = int(reference)
    delta = proposed_frame - reference_frame
    return {
        "proposed_frame": proposed_frame,
        "reference_frame": reference_frame,
        "delta_frames": delta,
        "absolute_error_frames": abs(delta),
        "absolute_error_sec": round(abs(delta) / fps, 6),
    }


def _mean_or_none(values: list[int]) -> float | None:
    return None if not values else round(float(np.mean(values)), 6)


def _finite_or_none(value: float | None) -> float | None:
    return round(float(value), 9) if value is not None and np.isfinite(value) else None


def _odd_frames(value: float, *, minimum: int) -> int:
    frames = max(minimum, int(round(value)))
    return frames if frames % 2 else frames + 1


def build_segmentation_timeline(
    report: dict[str, Any],
    poomsae_spec: dict[str, Any],
    *,
    source_binding: dict[str, Any],
    timeline_id: str,
) -> dict[str, Any]:
    """MovementTimeline from the stand-alone detector, for the rules to read.

    Labels are ``automatic`` and every segment is ``provisional`` (``ambiguous`` when
    its heading contradicts the spec or its place is unclear), so the timeline stays unreviewed: rule results
    remain review candidates and no deduction is authorised.
    """
    spec = validate_poomsae_spec(poomsae_spec)
    detected = report["segments"]
    if not detected:
        raise ScoringContractError("automatic segmentation selected no movement; no timeline can be built")
    expected = [movement["movement_id"] for movement in spec["movements"]]
    observed = [segment["movement_id"] for segment in detected]
    if observed != [item for item in expected if item in observed]:
        raise ScoringContractError("automatic movements must follow the PoomsaeSpec order")
    missing = [item for item in expected if item not in observed]
    last = expected.index(observed[-1])
    not_found = [item for item in missing if expected.index(item) < last]
    reasons = []
    recording_start = report.get("recording_start")
    before = [item for item in not_found if expected.index(item) < expected.index(observed[0])]
    if recording_start == "recording_starts_later" and before:
        reasons.append(f"Kayıt {observed[0]} ile başlıyor.")
        unexplained = not_found[len(before):]
    else:
        unexplained = not_found
    if recording_start == "unclear":
        reasons.append("Kaydın hangi hareketle başladığı belli değil; hareket adlarını videoda kontrol edin.")
    if unexplained:
        reasons.append(f"{observed[-1]} hareketinden önce bulunamayan: {', '.join(unexplained)}.")
    if missing[len(not_found):]:
        reasons.append(f"Kayıt {observed[-1]} hareketinden sonra bitiyor.")
    segments = []
    for segment in detected:
        check = (segment.get("direction_check") or {}).get("status")
        unclear = (segment.get("presence") or {}).get("status") == "unclear"
        misplaced = segment.get("boundary_status") == "unclear"
        end_moment = (segment.get("end_moment") or {}).get("status", "seen")
        reach = (segment.get("end_moment") or {}).get("range") or {}
        segments.append({
            "sequence_index": int(segment["sequence_index"]),
            "movement_id": segment["movement_id"],
            "start_frame": int(segment["start_frame"]),
            "end_frame": int(segment["end_frame"]),
            "anchors": {phase: int(frame) for phase, frame in segment["anchors"].items() if frame is not None},
            "confidence": float(segment["confidence"]),
            "label_status": "ambiguous" if check == "mismatch" or unclear or misplaced or end_moment != "seen" or recording_start == "unclear" else "provisional",
            **({"end_moment": end_moment} if end_moment != "seen" else {}),
            **({"end_moment_range": [int(reach["earliest_frame"]), int(reach["latest_frame"])]} if reach.get("timing") == "uncertain" else {}),
        })
    timeline = {
        "schema_version": 2,
        "timeline_id": timeline_id,
        "poomsae_id": spec["poomsae_id"],
        "poomsae_version": spec["version"],
        "status": "draft",
        "label_source": "automatic",
        "frame_index_space": "sample_index",
        "frame_count": int(report["frame_count"]),
        "fps": float(report["fps"]),
        "source_binding": dict(source_binding),
        "coverage": {
            "recording_scope": "partial_sequence" if missing else "complete_performance",
            "observed_movement_ids": observed,
            "missing_movement_ids": missing,
            "source_end_reason": (
                f"{len(expected)} hareketin {len(observed)} tanesi otomatik bulundu. " + " ".join(reasons)
                if missing else None
            ),
            **({"not_found_movement_ids": not_found} if not_found else {}),
            **({"ready_before_movement_id": observed[0]}
               if report.get("ready_before_first_movement") and observed[0] != expected[0] else {}),
        },
        **({"sequence_findings": report["sequence_findings"]} if report.get("sequence_findings") else {}),
        "segments": segments,
    }
    return validate_movement_timeline(timeline, spec)
