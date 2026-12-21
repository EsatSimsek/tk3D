"""Rule-driven, explainable Poomsae scoring contracts and engines."""

from src.poomsae_scoring.accuracy import evaluate_accuracy
from src.poomsae_scoring.application import PoomsaeAnalysisResult, run_poomsae_analysis
from src.poomsae_scoring.automatic_segmentation import (
    build_automatic_segmentation_diagnostics,
    build_segmentation_timeline,
    compare_segments_to_reference,
    detect_automatic_segments,
)
from src.poomsae_scoring.contracts import (
    ScoringContractError,
    load_movement_timeline,
    load_poomsae_spec,
    load_rule_pack,
    validate_movement_timeline,
    validate_poomsae_spec,
    validate_rule_pack,
)
from src.poomsae_scoring.evidence import build_movement_evidence
from src.poomsae_scoring.presentation import build_presentation_diagnostics
from src.poomsae_scoring.direction_reference import (
    derive_athlete_local_direction_reference,
    load_direction_reference_config,
    validate_athlete_local_direction_reference,
)
from src.poomsae_scoring.readiness import assess_accuracy_readiness
from src.poomsae_scoring.sequence_alignment import (
    align_segments_to_movements,
    build_automatic_movement_timeline,
    build_automatic_timeline_report,
)
from src.poomsae_scoring.review_report import build_review_html
from src.poomsae_scoring.run_history import build_run_history, build_run_history_html
from src.poomsae_scoring.source_intake import (
    inspect_source_intake,
    load_source_intake,
    validate_source_intake,
)
from src.poomsae_scoring.wholebody_diagnostics import (
    build_wholebody_diagnostics,
    load_wholebody_diagnostic_profile,
    validate_wholebody_diagnostic_profile,
)

__all__ = [
    "ScoringContractError",
    "PoomsaeAnalysisResult",
    "align_segments_to_movements",
    "assess_accuracy_readiness",
    "build_automatic_segmentation_diagnostics",
    "build_segmentation_timeline",
    "build_automatic_movement_timeline",
    "build_automatic_timeline_report",
    "build_movement_evidence",
    "build_presentation_diagnostics",
    "derive_athlete_local_direction_reference",
    "load_direction_reference_config",
    "build_review_html",
    "build_run_history",
    "build_run_history_html",
    "build_wholebody_diagnostics",
    "compare_segments_to_reference",
    "detect_automatic_segments",
    "evaluate_accuracy",
    "load_movement_timeline",
    "load_poomsae_spec",
    "load_rule_pack",
    "load_source_intake",
    "load_wholebody_diagnostic_profile",
    "run_poomsae_analysis",
    "inspect_source_intake",
    "validate_movement_timeline",
    "validate_poomsae_spec",
    "validate_rule_pack",
    "validate_source_intake",
    "validate_wholebody_diagnostic_profile",
    "validate_athlete_local_direction_reference",
]
