from __future__ import annotations

import re
import sys

import yaml
import pytest
import torch

from scripts import run_vitpose_multiview_3d
from src import vitpose_plus_runtime
from src.config_validation import _MODEL_SETTINGS, validate_calibration_config, validate_model_config
from src.model_runtime import ModelSourceMissingError, check_model_runtime


def test_model_runtime_reports_missing_files_and_backend(tmp_path) -> None:
    status = check_model_runtime(
        {
            "backend": "definitely_missing_backend_for_tk3d_tests",
            "model_name": "ViTPose-Huge-WholeBody",
            "config_path": "models/vitpose_missing.py",
            "checkpoint_path": "weights/vitpose_missing.pth",
        },
        tmp_path,
    )

    assert status.ready is False
    assert status.backend_available is False
    assert status.config_exists is False
    assert status.checkpoint_exists is False
    assert status.checkpoint_valid is False
    assert status.checkpoint_compatible is False
    assert "config file is missing" in status.message


def test_the_2d_model_says_in_turkish_that_its_source_is_missing(tmp_path, monkeypatch, capsys) -> None:
    with pytest.raises(ModelSourceMissingError, match="bu bilgisayarda yok(.|\\n)*git clone https://github.com/ViTAE-Transformer"):
        vitpose_plus_runtime._load_vit_moe_class(tmp_path)
    status = check_model_runtime({"backend": "tk3d_vitpose_plus"}, tmp_path)
    assert status.ready is False and "bu bilgisayarda yok" in status.message

    def missing(_options) -> None:
        vitpose_plus_runtime._load_vit_moe_class(tmp_path)

    monkeypatch.setattr(run_vitpose_multiview_3d, "run_multiview_pose", missing)
    monkeypatch.setattr(sys, "argv", ["tk3d-multiview", "--session", "session.yaml"])
    with pytest.raises(SystemExit) as stopped:
        run_vitpose_multiview_3d.main()
    assert stopped.value.code == 1
    shown = capsys.readouterr().err
    assert "2B modelin kaynak kodu (external/vitpose)" in shown and "Traceback" not in shown


def test_model_config_rejects_non_wholebody_keypoint_count() -> None:
    with open("config/model_config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["pose2d"]["keypoint_count"] = 17

    with pytest.raises(ValueError, match="133"):
        validate_model_config(config)


def _model_config() -> dict:
    with open("config/model_config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@pytest.mark.parametrize("section", list(_MODEL_SETTINGS))
def test_a_misspelt_setting_is_refused_in_every_section(section) -> None:
    config = _model_config()
    values = config
    for part in filter(None, section.split(".")):
        values = values[part]
    right = _MODEL_SETTINGS[section][-1]
    values[f"{right}x"] = 1
    name = f"{section}.{right}x".lstrip(".")
    with pytest.raises(ValueError, match=re.escape(f"bilinmeyen ayar: {name} ({right} mi demek istediniz?)")):
        validate_model_config(config)


def test_the_known_settings_are_those_of_the_file_and_older_runs_can_still_be_read() -> None:
    config = _model_config()
    optional = {"pose2d": {"adapter_checkpoint_path", "allow_unapproved_adapter"}}
    sections = {"": config, **config, **{f"{name}.{key}": value for name, values in config.items() for key, value in values.items() if isinstance(value, dict)}}
    assert {name: set(values) | optional.get(name, set()) for name, values in sections.items()} == {name: set(known) for name, known in _MODEL_SETTINGS.items()}
    validate_model_config(config | {"pose3d_single_view": {"enabled": False, "backend": "rtmw3d"}})


def test_unapproved_adapter_is_not_runtime_ready(tmp_path) -> None:
    adapter = tmp_path / "adapter.pth"
    torch.save(
        {
            "heatmap_offsets_xy": torch.zeros((133, 2)),
            "metadata": {"production_approved": False},
        },
        adapter,
    )

    status = check_model_runtime(
        {
            "backend": "yaml",
            "model_name": "ViTPose-Huge-WholeBody",
            "config_path": "missing.py",
            "checkpoint_path": "missing.pth",
            "adapter_checkpoint_path": str(adapter),
            "keypoint_count": 133,
        },
        tmp_path,
    )

    assert status.adapter_checkpoint_exists is True
    assert status.adapter_checkpoint_compatible is True
    assert status.adapter_checkpoint_approved is False
    assert "has not passed held-out 3D approval" in status.message


def test_diagnostic_flag_allows_benchmarking_unapproved_adapter(tmp_path) -> None:
    adapter = tmp_path / "adapter.pth"
    torch.save(
        {
            "heatmap_offsets_xy": torch.zeros((133, 2)),
            "metadata": {"production_approved": False},
        },
        adapter,
    )

    status = check_model_runtime(
        {
            "backend": "yaml",
            "model_name": "ViTPose-Huge-WholeBody",
            "config_path": "missing.py",
            "checkpoint_path": "missing.pth",
            "adapter_checkpoint_path": str(adapter),
            "allow_unapproved_adapter": True,
            "keypoint_count": 133,
        },
        tmp_path,
    )

    assert "has not passed held-out 3D approval" not in status.message


def test_model_config_rejects_non_boolean_adapter_override() -> None:
    with open("config/model_config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["pose2d"]["allow_unapproved_adapter"] = "yes"

    with pytest.raises(ValueError, match="must be boolean"):
        validate_model_config(config)


def test_model_config_rejects_invalid_person_detector_threshold() -> None:
    with open("config/model_config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["person_detector"]["threshold"] = 1.5

    with pytest.raises(ValueError, match="person_detector.threshold"):
        validate_model_config(config)


def test_model_config_rejects_unsafe_global_optimization_limits() -> None:
    with open("config/model_config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["global_optimization"]["max_p95_correction_m"] = 0.0

    with pytest.raises(ValueError, match="global_optimization.max_p95_correction_m"):
        validate_model_config(config)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), "nan", "inf", None, True])
@pytest.mark.parametrize(
    "field",
    [
        "pose2d.offline_stabilization.min_outlier_distance_px",
        "person_detector.bbox_motion_scale_ratio",
        "triangulation.max_reprojection_error_px",
        "zed_depth_fusion.max_depth_m",
        "zed_depth_fusion.max_final_median_reprojection_ratio",
        "crossview_2d_feedback.search_radius_px",
        "global_optimization.max_p95_correction_m",
        "global_optimization.max_median_reprojection_degradation_ratio",
        "global_optimization.weights.bone",
        "smoothing.min_outlier_distance_m",
        "reliability.max_temporal_acceleration_mps2",
    ],
)
def test_model_config_rejects_invalid_numeric_safety_settings(field, invalid) -> None:
    with open("config/model_config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    section = config
    *parents, key = field.split(".")
    for parent in parents:
        section = section.setdefault(parent, {})
    section[key] = invalid

    with pytest.raises(ValueError, match=field):
        validate_model_config(config)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), "nan", None, True])
@pytest.mark.parametrize(
    "field", ["checkerboard.square_size_m", "checkerboard.sync_tolerance_sec", "calibration.reprojection_error_warn_px"]
)
def test_calibration_config_rejects_invalid_numeric_settings(field, invalid) -> None:
    config = {
        "checkerboard": {"pattern_size": [9, 6], "square_size_m": 0.025, "min_valid_frames": 5, "frame_stride": 1},
        "calibration": {"reprojection_error_warn_px": 2.0},
    }
    section, key = field.split(".")
    config[section][key] = invalid

    with pytest.raises(ValueError, match=field):
        validate_calibration_config(config)


@pytest.mark.parametrize("invalid", ["12.5", [float("nan")], [True], {"first": 12.5}])
def test_calibration_config_rejects_invalid_floor_times(invalid) -> None:
    config = {
        "checkerboard": {"pattern_size": [9, 6], "square_size_m": 0.025, "min_valid_frames": 5, "frame_stride": 1},
        "calibration": {"reprojection_error_warn_px": 2.0},
        "extrinsics": {"floor_board_times_sec": [12.5, 18.0]},
    }
    validate_calibration_config(config)
    config["extrinsics"]["floor_board_times_sec"] = invalid

    with pytest.raises(ValueError, match="floor_board_times_sec"):
        validate_calibration_config(config)
