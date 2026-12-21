"""Write the analysis profile of a new recording, with the file hashes it is bound to.

Nothing is labelled by hand: the profile uses the automatic segmentation. The rule,
measurement and model files are the ones of an existing profile. Without ``--pose``
the profile can only run with --process-video, which makes the first 3D pose.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifact_io import load_json_object, sha256_file  # noqa: E402
from src.poomsae_scoring.application import DIRECTION_REFERENCE_CONFIG, _load_profile  # noqa: E402
from src.poomsae_scoring.contracts import load_yaml_mapping  # noqa: E402
from src.poomsae_scoring.technique_rules import parse_foot_length  # noqa: E402
from src.video_io import load_session  # noqa: E402

PROFILES = ROOT / "config" / "scoring" / "profiles"
SHARED = (
    "model_config", "rule_pack", "poomsae_spec", "diagnostic_profile", "direction_reference_config",
    "technique_rule_catalogue", "processing",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True, help="Session YAML of the recording.")
    parser.add_argument("--profile-id", required=True, help="Name of the new profile (and of its file).")
    parser.add_argument("--pose", help="vitpose_session_3d.json of a completed run of this session.")
    parser.add_argument(
        "--foot-length-m", type=float, nargs="+", metavar="METRES",
        help="The athlete's foot length: one ruler value or LOW HIGH. Left out: foot-length rules only measure.",
    )
    parser.add_argument("--template", default=str(PROFILES / "poomsae1_trimmed.yaml"), help="Profile whose shared files are used.")
    parser.add_argument("--output-dir", default=str(PROFILES))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.profile_id):
        raise SystemExit("--profile-id may contain only letters, numbers, underscore or hyphen.")
    output = Path(args.output_dir).resolve() / f"{args.profile_id}.yaml"
    if output.exists():
        raise SystemExit(f"Profile already exists; refusing to overwrite: {output}")
    session_path = Path(args.session).resolve()
    session = load_session(session_path)
    if len(session.cameras) < 2:
        raise SystemExit("The analysis needs at least two cameras in the session.")
    template = load_yaml_mapping(Path(args.template), label="template profile")
    profile = {
        "schema_version": 1,
        "timeline_source": "automatic",
        "profile_id": args.profile_id,
        "session": _portable(session_path),
        "output_root": template["output_root"],
        # A template written before AD-077 names the retired v3 profile instead.
        **{key: template.get(key, DIRECTION_REFERENCE_CONFIG) if key == "direction_reference_config" else template[key]
           for key in SHARED},
        "bindings": {"session_sha256": sha256_file(session_path)},
        "videos": [
            {"camera_id": camera.camera_id, "label": camera.camera_id.replace("_", " ").upper(),
             "path": _portable(Path(camera.video_path).resolve())}
            for camera in session.cameras
        ],
    }
    if args.foot_length_m is not None:
        length = parse_foot_length(args.foot_length_m)
        profile["athlete_foot_length_m"] = length[0] if length[0] == length[1] else list(length)
    if args.pose:
        pose_path = Path(args.pose).resolve()
        if load_json_object(pose_path).get("session_id") != session.session_id:
            raise SystemExit("--pose belongs to another session.")
        profile["reference_pose"] = _portable(pose_path)
        profile["bindings"]["reference_pose_sha256"] = sha256_file(pose_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(profile, stream, sort_keys=False, allow_unicode=True)
    _load_profile(output)
    print(f"Profil: {output}")
    if not args.pose:
        print("3B poz henüz yok: ilk çalıştırmada --process-video kullanın.")


def _portable(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    main()
