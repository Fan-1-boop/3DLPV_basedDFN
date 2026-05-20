"""Run Stage 16 thermal LPV + EKF branch benchmarks."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import yaml


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.stage12c_wide_soc_benchmark import (  # noqa: E402
    build_benchmark_cases,
    run_wide_benchmark,
)
from p2d_soc.thermal_aging_validation import (  # noqa: E402
    ThermalAgingCase,
    build_thermal_aging_scenarios,
    run_case,
    write_summary,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage16_thermal_lpv_ekf.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--benchmark",
        choices=["stage12c", "stage13", "both", "tuning"],
        default="stage12c",
    )
    parser.add_argument("--run-set", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--suite", default="all")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--capacity-scale", default="all")
    parser.add_argument("--lli-offset", default="all")
    parser.add_argument("--resistance-scale", default="all")
    parser.add_argument("--initial-error", default="all")
    parser.add_argument("--stage13-smoke", action="store_true")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--force-recalibration", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def build_stage12c_config(stage16_config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(
        load_yaml(resolve(stage16_config["reference"]["stage12c_config"]))
    )
    config["input"].update(stage16_config.get("input", {}))
    output = stage16_config["output"]
    config["output"] = {
        "data_dir": output["stage12c_data_dir"],
        "report_dir": output["stage12c_report_dir"],
        "figure_dir": output["stage12c_figure_dir"],
    }
    config["methods"] = list(stage16_config["methods"]["stage12c"])
    config["thermal_lpv_ekf"] = dict(stage16_config["thermal_lpv_ekf"])
    config["thermal_lpv_ekf_variants"] = copy.deepcopy(
        stage16_config.get("thermal_lpv_ekf_variants", {})
    )
    config["validation"].update(stage16_config.get("validation", {}))
    return config


def build_stage13_config(stage16_config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(
        load_yaml(resolve(stage16_config["reference"]["stage13_config"]))
    )
    config["input"].update(stage16_config.get("input", {}))
    output = stage16_config["output"]
    config["output"] = {
        "data_dir": output["stage13_data_dir"],
        "report_dir": output["stage13_report_dir"],
    }
    config["methods"] = list(stage16_config["methods"]["stage13"])
    config["thermal_lpv_ekf"] = dict(stage16_config["thermal_lpv_ekf"])
    config["thermal_lpv_ekf_variants"] = copy.deepcopy(
        stage16_config.get("thermal_lpv_ekf_variants", {})
    )
    config["validation"].update(stage16_config.get("validation", {}))
    return config


def run_stage12c(args: argparse.Namespace, stage16_config: dict[str, Any]) -> dict[str, Any]:
    config = build_stage12c_config(stage16_config)
    stage10_config = load_yaml(resolve(config["reference"]["stage10_config"]))
    stage7_config = load_yaml(resolve(config["reference"]["stage7_config"]))
    cases = build_benchmark_cases(
        config=config,
        run_set=args.run_set,
        suite=args.suite,
        profile=args.profile,
        temperature_c=args.temperature_c,
        fidelity_override=args.fidelity,
        solver_override=args.solver,
    )
    return run_wide_benchmark(
        cases=cases,
        config=config,
        stage10_config=stage10_config,
        stage7_config=stage7_config,
        repo_root=REPO_ROOT,
        run_set=args.run_set,
        write_trace=not args.no_trace,
        write_figures=not args.no_figures,
        force_recalibration=args.force_recalibration,
        fail_fast=args.fail_fast,
    )


def run_stage13(args: argparse.Namespace, stage16_config: dict[str, Any]) -> dict[str, Any]:
    config = build_stage13_config(stage16_config)
    smoke = stage16_config.get("stage13_smoke", {})
    profile = str(smoke.get("profile", args.profile)) if args.stage13_smoke else args.profile
    temperature_c = (
        str(smoke.get("temperature_c", args.temperature_c))
        if args.stage13_smoke
        else args.temperature_c
    )
    initial_error = (
        str(smoke.get("initial_error", args.initial_error))
        if args.stage13_smoke
        else args.initial_error
    )
    capacity_scale = (
        str(smoke.get("capacity_scale", args.capacity_scale))
        if args.stage13_smoke
        else args.capacity_scale
    )
    lli_offset = (
        str(smoke.get("lli_offset", args.lli_offset))
        if args.stage13_smoke
        else args.lli_offset
    )
    resistance_scale = (
        str(smoke.get("resistance_scale", args.resistance_scale))
        if args.stage13_smoke
        else args.resistance_scale
    )

    stage10_config = load_yaml(resolve(config["reference"]["stage10_config"]))
    stage6_config = load_yaml(resolve(config["reference"]["stage6_config"]))
    stage7_config = load_yaml(resolve(config["reference"]["stage7_config"]))
    profiles = selected_strings(profile, config["validation"]["profiles"])
    temperatures_c = selected_floats(temperature_c, config["validation"]["temperature_c"])
    initial_errors = selected_floats(initial_error, config["validation"]["initial_soc_errors"])
    capacity_scales = selected_floats(
        capacity_scale,
        config["truth_model"]["capacity_scale"],
    )
    lli_offsets = selected_floats(
        lli_offset,
        config["truth_model"]["lli_initial_soc_offset"],
    )
    resistance_scales = selected_floats(
        resistance_scale,
        config["truth_model"]["resistance_scale"],
    )
    fidelity = args.fidelity or str(config["validation"]["fidelity"])
    scenarios = [
        scenario
        for scenario in build_thermal_aging_scenarios(config)
        if any(abs(scenario.capacity_scale - item) <= 1.0e-12 for item in capacity_scales)
        and any(abs(scenario.lli_initial_soc_offset - item) <= 1.0e-12 for item in lli_offsets)
        and any(abs(scenario.resistance_scale - item) <= 1.0e-12 for item in resistance_scales)
    ]
    rows = []
    for profile_name in profiles:
        for temp_c in temperatures_c:
            for scenario in scenarios:
                for init_error in initial_errors:
                    case = ThermalAgingCase(
                        profile_name=profile_name,
                        temperature_c=float(temp_c),
                        initial_soc_error=float(init_error),
                        scenario=scenario,
                        fidelity_name=fidelity,
                    )
                    print(f"Running stage 16/13 thermal aging case: {case.case_id}")
                    try:
                        rows.extend(
                            run_case(
                                case=case,
                                stage13_config=config,
                                stage10_config=stage10_config,
                                stage6_config=stage6_config,
                                stage7_config=stage7_config,
                                repo_root=REPO_ROOT,
                                write_trace=not args.no_trace,
                            )
                        )
                    except Exception as exc:
                        print(
                            f"Failed Stage 16/13 case {case.case_id}: "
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
                                "truth_temperature_c": float(temp_c),
                                "scenario_id": scenario.scenario_id,
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                            }
                        )
    csv_path, json_path = write_summary(
        rows=rows,
        stage13_config=config,
        repo_root=REPO_ROOT,
    )
    return {
        "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
        "summary_json": str(json_path.relative_to(REPO_ROOT)),
        "row_count": len(rows),
        "failed_case_count": int(sum(not bool(row.get("success", False)) for row in rows)),
    }


def run_tuning(args: argparse.Namespace, stage16_config: dict[str, Any]) -> dict[str, Any]:
    tuning = stage16_config["tuning"]
    base_config = build_stage12c_config(stage16_config)
    base_config["methods"] = list(tuning["methods"])
    stage10_config = load_yaml(resolve(base_config["reference"]["stage10_config"]))
    stage7_config = load_yaml(resolve(base_config["reference"]["stage7_config"]))
    run_set = str(tuning.get("run_set", "pilot"))
    cases = build_benchmark_cases(
        config=base_config,
        run_set=run_set,
        suite=str(tuning.get("suite", "fresh_main")),
        profile=str(tuning.get("profile", "all")),
        temperature_c=str(tuning.get("temperature_c", "all")),
        fidelity_override=args.fidelity,
        solver_override=args.solver,
    )
    rows = []
    output_dir = REPO_ROOT / "reports" / "stage16_thermal_lpv_ekf" / "tuning"
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, candidate in enumerate(tuning["candidate_sets"], start=1):
        name = str(candidate["name"])
        method_name = str(candidate.get("method", "thermal_voltage_ekf_observer"))
        candidate_config = copy.deepcopy(base_config)
        candidate_config["methods"] = ["thermal_voltage_observer", method_name]
        candidate_values = {
            key: value
            for key, value in candidate.items()
            if key not in {"name", "method"}
        }
        if method_name == "thermal_voltage_ekf_observer":
            candidate_config["thermal_lpv_ekf"].update(candidate_values)
        else:
            variants = copy.deepcopy(candidate_config.get("thermal_lpv_ekf_variants", {}))
            variant_values = dict(variants.get(method_name, {}))
            variant_values.update(candidate_values)
            variants[method_name] = variant_values
            candidate_config["thermal_lpv_ekf_variants"] = variants
        candidate_config["output"] = {
            "data_dir": f"data/stage16_thermal_lpv_ekf/tuning/{name}",
            "report_dir": f"reports/stage16_thermal_lpv_ekf/tuning/{name}",
            "figure_dir": f"figures/stage16_thermal_lpv_ekf/tuning/{name}",
        }
        print(
            f"Running Stage 16 EKF tuning candidate "
            f"{index}/{len(tuning['candidate_sets'])}: {name}"
        )
        result = run_wide_benchmark(
            cases=cases,
            config=candidate_config,
            stage10_config=stage10_config,
            stage7_config=stage7_config,
            repo_root=REPO_ROOT,
            run_set=run_set,
            write_trace=False,
            write_figures=False,
            force_recalibration=args.force_recalibration,
            fail_fast=args.fail_fast,
        )
        frame = pd.read_csv(REPO_ROOT / result["summary_csv"])
        rows.append(
            score_tuning_candidate(
                name=name,
                method_name=method_name,
                candidate=candidate_config["thermal_lpv_ekf"],
                variant=candidate_config.get("thermal_lpv_ekf_variants", {}).get(
                    method_name,
                    {},
                ),
                frame=frame,
                score_config=tuning.get("score", {}),
            )
        )
    summary = pd.DataFrame(rows).sort_values("score")
    csv_path = output_dir / "summary.csv"
    json_path = output_dir / "summary.json"
    summary.to_csv(csv_path, index=False)
    payload = {
        "candidate_count": int(len(summary)),
        "best_candidate": summary.iloc[0].to_dict() if not summary.empty else {},
        "rows": summary.to_dict("records"),
    }
    sanitized_payload = json_sanitize(payload)
    json_path.write_text(
        json.dumps(sanitized_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
        "summary_json": str(json_path.relative_to(REPO_ROOT)),
        "candidate_count": int(len(summary)),
        "best_candidate": sanitized_payload["best_candidate"],
        "failed_case_count": 0,
    }


def score_tuning_candidate(
    *,
    name: str,
    method_name: str,
    candidate: dict[str, Any],
    variant: dict[str, Any],
    frame: pd.DataFrame,
    score_config: dict[str, Any],
) -> dict[str, Any]:
    thermal = frame[frame["method"] == "thermal_voltage_observer"]
    ekf = frame[frame["method"] == method_name]
    if thermal.empty or ekf.empty:
        raise ValueError(f"Tuning requires thermal and {method_name} rows")
    thermal_soc = float(thermal["soc_rmse"].median())
    thermal_voltage = float(thermal["voltage_rmse_v"].median())
    thermal_warning = int(thermal["warning"].sum())
    ekf_soc = float(ekf["soc_rmse"].median())
    ekf_voltage = float(ekf["voltage_rmse_v"].median())
    ekf_warning = int(ekf["warning"].sum())
    ekf_fallback = int(ekf["ekf_fallback_count"].max())
    ekf_state_limit = int(ekf.get("ekf_state_limit_count", pd.Series([0])).max())
    ekf_bias = float(ekf["ekf_max_abs_voltage_bias_v"].max())
    ekf_temp_bias = float(
        ekf.get("ekf_max_abs_temperature_bias_k", pd.Series([float("nan")])).max()
    )
    soc_ratio = ekf_soc / max(thermal_soc, 1.0e-12)
    voltage_ratio = ekf_voltage / max(thermal_voltage, 1.0e-12)
    score = (
        soc_ratio
        + float(score_config.get("voltage_ratio_weight", 0.35))
        * max(0.0, voltage_ratio - 1.0)
        + float(score_config.get("warning_excess_weight", 0.15))
        * max(0, ekf_warning - thermal_warning)
        + float(score_config.get("fallback_weight", 0.50)) * ekf_fallback
    )
    return {
        "name": name,
        "method": method_name,
        "score": float(score),
        "thermal_median_soc_rmse": thermal_soc,
        "ekf_median_soc_rmse": ekf_soc,
        "soc_ratio": float(soc_ratio),
        "thermal_median_voltage_rmse_v": thermal_voltage,
        "ekf_median_voltage_rmse_v": ekf_voltage,
        "voltage_ratio": float(voltage_ratio),
        "thermal_warning_count": thermal_warning,
        "ekf_warning_count": ekf_warning,
        "ekf_max_fallback_count": ekf_fallback,
        "ekf_max_state_limit_count": ekf_state_limit,
        "ekf_max_abs_voltage_bias_v": ekf_bias,
        "ekf_max_abs_temperature_bias_k": ekf_temp_bias,
        **candidate,
        **{f"variant_{key}": value for key, value in variant.items()},
    }


def selected_strings(value: str, configured: list[Any]) -> list[str]:
    if value == "all":
        return [str(item) for item in configured]
    if value not in [str(item) for item in configured]:
        raise KeyError(f"Value {value!r} is not configured")
    return [value]


def selected_floats(value: str, configured: list[Any]) -> list[float]:
    if value == "all":
        return [float(item) for item in configured]
    selected = float(value)
    configured_values = [float(item) for item in configured]
    if not any(abs(selected - item) <= 1.0e-12 for item in configured_values):
        raise KeyError(f"Value {selected!r} is not configured")
    return [selected]


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_sanitize(item) for item in value]
    if hasattr(value, "item"):
        return json_sanitize(value.item())
    if isinstance(value, float) and (value != value):
        return None
    return value


def main() -> int:
    args = parse_args()
    stage16_config = load_yaml(resolve(args.config))
    results: dict[str, Any] = {}
    if args.benchmark == "tuning":
        results["tuning"] = run_tuning(args, stage16_config)
    if args.benchmark in {"stage12c", "both"}:
        results["stage12c"] = run_stage12c(args, stage16_config)
    if args.benchmark in {"stage13", "both"}:
        results["stage13"] = run_stage13(args, stage16_config)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    failed = any(int(item.get("failed_case_count", 0)) > 0 for item in results.values())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
