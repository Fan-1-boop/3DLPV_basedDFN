"""Run stage 13 thermal aging-mismatch SOC observer validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import yaml

from p2d_soc.thermal_aging_validation import (
    ThermalAgingCase,
    ThermalAgingScenario,
    build_thermal_aging_scenarios,
    run_case,
    write_summary,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage13_thermal_aging_mismatch.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", default="all")
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--initial-error", default="all")
    parser.add_argument("--capacity-scale", default="all")
    parser.add_argument("--lli-offset", default="all")
    parser.add_argument("--resistance-scale", default="all")
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def selected_profiles(profile: str, stage13_config: dict[str, Any]) -> list[str]:
    configured = list(stage13_config["validation"]["profiles"])
    if profile == "all":
        return configured
    if profile not in configured:
        raise KeyError(f"Profile {profile!r} is not enabled by the Stage 13 config")
    return [profile]


def selected_floats(value: str, configured: list[Any]) -> list[float]:
    if value == "all":
        return [float(item) for item in configured]
    return [float(value)]


def filter_scenarios(
    scenarios: list[ThermalAgingScenario],
    *,
    capacity_scales: list[float],
    lli_offsets: list[float],
    resistance_scales: list[float],
) -> list[ThermalAgingScenario]:
    return [
        scenario
        for scenario in scenarios
        if any(abs(scenario.capacity_scale - item) <= 1.0e-12 for item in capacity_scales)
        and any(abs(scenario.lli_initial_soc_offset - item) <= 1.0e-12 for item in lli_offsets)
        and any(abs(scenario.resistance_scale - item) <= 1.0e-12 for item in resistance_scales)
    ]


def main() -> int:
    args = parse_args()
    stage13_config = load_yaml(args.config)
    stage10_config = load_yaml(resolve(stage13_config["reference"]["stage10_config"]))
    stage6_config = load_yaml(resolve(stage13_config["reference"]["stage6_config"]))
    stage7_config = load_yaml(resolve(stage13_config["reference"]["stage7_config"]))
    profiles = selected_profiles(args.profile, stage13_config)
    temperatures_c = selected_floats(
        args.temperature_c,
        stage13_config["validation"]["temperature_c"],
    )
    initial_errors = selected_floats(
        args.initial_error,
        stage13_config["validation"]["initial_soc_errors"],
    )
    capacity_scales = selected_floats(
        args.capacity_scale,
        stage13_config["truth_model"]["capacity_scale"],
    )
    lli_offsets = selected_floats(
        args.lli_offset,
        stage13_config["truth_model"]["lli_initial_soc_offset"],
    )
    resistance_scales = selected_floats(
        args.resistance_scale,
        stage13_config["truth_model"]["resistance_scale"],
    )
    fidelity = args.fidelity or str(stage13_config["validation"]["fidelity"])
    scenarios = filter_scenarios(
        build_thermal_aging_scenarios(stage13_config),
        capacity_scales=capacity_scales,
        lli_offsets=lli_offsets,
        resistance_scales=resistance_scales,
    )
    rows = []
    for profile_name in profiles:
        for temperature_c in temperatures_c:
            for scenario in scenarios:
                for initial_error in initial_errors:
                    case = ThermalAgingCase(
                        profile_name=profile_name,
                        temperature_c=temperature_c,
                        initial_soc_error=initial_error,
                        scenario=scenario,
                        fidelity_name=fidelity,
                    )
                    print(f"Running stage 13 thermal aging case: {case.case_id}")
                    try:
                        rows.extend(
                            run_case(
                                case=case,
                                stage13_config=stage13_config,
                                stage10_config=stage10_config,
                                stage6_config=stage6_config,
                                stage7_config=stage7_config,
                                repo_root=REPO_ROOT,
                                write_trace=not args.no_trace,
                            )
                        )
                    except Exception as exc:
                        print(
                            f"Failed case {case.case_id}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        if args.fail_fast:
                            raise
                        rows.append(
                            {
                                "case_id": case.case_id,
                                "profile": profile_name,
                                "method": "all",
                                "success": False,
                                "fidelity": fidelity,
                                "truth_temperature_c": float(temperature_c),
                                "scenario_id": scenario.scenario_id,
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                            }
                        )
    csv_path, json_path = write_summary(
        rows=rows,
        stage13_config=stage13_config,
        repo_root=REPO_ROOT,
    )
    print(
        json.dumps(
            {
                "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": str(json_path.relative_to(REPO_ROOT)),
                "row_count": len(rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if all(row.get("success", False) for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
