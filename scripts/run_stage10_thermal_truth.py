"""Run stage 10 lumped-thermal DFN/P2D truth-model validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import yaml

from p2d_soc.thermal import (
    ThermalTruthCase,
    load_stage6_profiles,
    run_thermal_truth_case,
    write_thermal_summary,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage10_thermal_truth.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", default="all")
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--fidelity", default="smoke")
    parser.add_argument("--solver", default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected_profiles(profile: str, profiles: dict) -> list[str]:
    if profile == "all":
        return list(profiles.keys())
    if profile not in profiles:
        raise KeyError(f"Unknown profile {profile!r}")
    return [profile]


def selected_temperatures(value: str, config: dict) -> list[float]:
    if value == "all":
        return [float(item) for item in config["temperatures_c"]]
    return [float(value)]


def write_failure_metadata(
    *,
    case: ThermalTruthCase,
    error: BaseException,
    config: dict,
) -> dict:
    report_dir = REPO_ROOT / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = report_dir / f"{case.token}_metadata.json"
    metadata = {
        "success": False,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "case": {
            "profile": case.profile_name,
            "temperature_c": case.temperature_c,
            "temperature_k": case.temperature_k,
            "fidelity": case.fidelity_name,
            "solver": case.solver_name,
        },
        "error_type": type(error).__name__,
        "error_message": str(error),
        "output_files": {
            "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "profile": case.profile_name,
        "temperature_c": case.temperature_c,
        "temperature_k": case.temperature_k,
        "fidelity": case.fidelity_name,
        "solver": case.solver_name,
        "success": False,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    profiles = load_stage6_profiles(config, REPO_ROOT)
    solver_name = args.solver or str(config["solver"]["default"])

    rows = []
    for profile_name in selected_profiles(args.profile, profiles):
        for temperature_c in selected_temperatures(args.temperature_c, config):
            case = ThermalTruthCase(
                profile_name=profile_name,
                temperature_c=float(temperature_c),
                fidelity_name=str(args.fidelity),
                solver_name=solver_name,
            )
            print(
                "Running stage 10 thermal truth: "
                f"profile={profile_name}, T={temperature_c:.1f} C, "
                f"fidelity={args.fidelity}, solver={solver_name}"
            )
            try:
                row = run_thermal_truth_case(
                    case=case,
                    config=config,
                    profiles=profiles,
                    repo_root=REPO_ROOT,
                )
                rows.append(row)
                print(
                    "Completed: "
                    f"success={row['success']}, "
                    f"aligned={row.get('timebase_aligned')}, "
                    f"Tmax={row.get('temperature_max_k')}"
                )
            except Exception as exc:
                failure = write_failure_metadata(case=case, error=exc, config=config)
                rows.append(failure)
                print(f"Failed: {type(exc).__name__}: {exc}")
                if args.fail_fast:
                    raise

    csv_path, json_path = write_thermal_summary(rows=rows, config=config, repo_root=REPO_ROOT)
    print(
        json.dumps(
            {
                "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": str(json_path.relative_to(REPO_ROOT)),
                "case_count": len(rows),
                "successful_case_count": sum(bool(row.get("success")) for row in rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if all(bool(row.get("success")) for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
