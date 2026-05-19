"""Stage 12D thermal SOC observer parameter replay optimization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc
import yaml

from p2d_soc.soc_estimator import LPVSOCObserverConfig, ThermalLPVSOCObserver
from p2d_soc.stage12c_wide_soc_benchmark import (
    build_summaries,
    compute_metrics,
    json_sanitize,
    run_thermal_observer_trace,
)
from p2d_soc.thermal_lpv import load_thermal_lpv_model


PARAMETER_NAMES = [
    "gain",
    "residual_filter_tau_s",
    "max_abs_soc_correction_per_step",
    "current_bias_filter_tau_s",
    "temperature_filter_tau_s",
]

TRACE_USECOLS = [
    "time_s",
    "observer_current_a",
    "measured_voltage_v",
    "observer_temperature_k",
    "true_soc",
    "nominal_soc",
    "open_loop_soc",
]


@dataclass(frozen=True)
class TrialParameters:
    """One Stage 12D observer parameter set."""

    label: str
    gain: float
    residual_filter_tau_s: float
    max_abs_soc_correction_per_step: float
    current_bias_filter_tau_s: float
    temperature_filter_tau_s: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "gain": float(self.gain),
            "residual_filter_tau_s": float(self.residual_filter_tau_s),
            "max_abs_soc_correction_per_step": float(
                self.max_abs_soc_correction_per_step
            ),
            "current_bias_filter_tau_s": float(self.current_bias_filter_tau_s),
            "temperature_filter_tau_s": float(self.temperature_filter_tau_s),
        }


@dataclass
class ReplayCase:
    """A cached Stage 12C trace plus metadata needed for observer replay."""

    case_id: str
    suite: str
    profile: str
    fidelity: str
    truth_temperature_c: float
    observer_temperature_bias_k: float
    voltage_noise_std_v: float
    current_bias_c_rate: float
    capacity_scale: float
    lli_initial_soc_offset: float
    resistance_scale: float
    trace_path: Path
    time_s: np.ndarray
    observer_current_a: np.ndarray
    measured_voltage_v: np.ndarray
    observer_temperature_k: np.ndarray
    true_soc: np.ndarray
    nominal_soc: np.ndarray
    open_loop_soc: np.ndarray

    @property
    def initial_soc_estimate(self) -> float:
        return float(self.open_loop_soc[0])


def run_stage12d(
    *,
    config: dict[str, Any],
    repo_root: Path,
    mode: str,
    run_set: str,
    suite: str,
    profile: str,
    n_trials: int,
    resume: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    """Run baseline replay or the full Stage 12D search."""

    if run_set != "full":
        raise ValueError("Stage 12D currently supports only Stage 12C full traces")
    paths = output_paths(config=config, repo_root=repo_root)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    stage12c_config = read_yaml(repo_root / config["reference"]["stage12c_config"])
    stage12c_summary = read_json(repo_root / config["reference"]["stage12c_summary_json"])
    cases = load_replay_cases(
        config=config,
        repo_root=repo_root,
        summary=stage12c_summary,
        suite_filter=suite,
        profile_filter=profile,
    )
    baseline_reference_rows = thermal_rows_from_summary(
        stage12c_summary,
        suite_filter=suite,
        profile_filter=profile,
    )
    baseline_reference_metrics = aggregate_rows(
        rows=baseline_reference_rows,
        config=config,
        split_name="full",
    )
    full_cases = cases
    tuning_cases = filter_cases(cases, config=config, split_name="tuning")
    validation_cases = filter_cases(cases, config=config, split_name="validation")
    if not tuning_cases:
        tuning_cases = list(full_cases)
    if not validation_cases:
        validation_cases = list(full_cases)

    model = load_thermal_lpv_model(repo_root / config["input"]["thermal_lpv_model_dir"])
    baseline_params = parameters_from_anchor(config["anchors"][0])
    baseline_full_rows = evaluate_parameters(
        cases=full_cases,
        params=baseline_params,
        model=model,
        stage12c_config=stage12c_config,
        stage12d_config=config,
        fail_fast=fail_fast,
    )
    baseline_full_metrics = aggregate_rows(
        rows=baseline_full_rows,
        config=config,
        split_name="full",
    )
    baseline_check = compare_baseline_metrics(
        replay=baseline_full_metrics,
        reference=baseline_reference_metrics,
        config=config,
    )
    write_json(
        paths["report_dir"] / "baseline_replay_summary.json",
        {
            "generated_at": now_text(),
            "baseline_check": baseline_check,
            "reference": baseline_reference_metrics,
            "replay": baseline_full_metrics,
        },
    )
    pd.DataFrame([flatten_metrics("baseline", baseline_full_metrics)]).to_csv(
        paths["report_dir"] / "baseline_replay_summary.csv",
        index=False,
    )
    if fail_fast and not baseline_check["passed"]:
        raise RuntimeError(f"Baseline replay mismatch: {baseline_check}")

    baseline_tuning_metrics = aggregate_rows(
        rows=[row for row in baseline_full_rows if is_tuning_row(row, config)],
        config=config,
        split_name="tuning",
    )
    baseline_validation_metrics = aggregate_rows(
        rows=[row for row in baseline_full_rows if not is_tuning_row(row, config)],
        config=config,
        split_name="validation",
    )

    if mode == "baseline":
        report_path = write_report(
            paths=paths,
            config=config,
            baseline_check=baseline_check,
            trials=[],
            validation=[],
            full_replay=[flatten_metrics("baseline", baseline_full_metrics)],
            selected=[],
            recommendation="baseline_replay_only",
        )
        return {
            "mode": mode,
            "case_count": len(full_cases),
            "baseline_passed": bool(baseline_check["passed"]),
            "baseline_report": relative_path(report_path, repo_root),
            "baseline_summary_json": relative_path(
                paths["report_dir"] / "baseline_replay_summary.json",
                repo_root,
            ),
        }

    trial_records = load_existing_trials(paths["report_dir"]) if resume else []
    seen_labels = {str(record["label"]) for record in trial_records}
    seen_param_keys = {param_key(record) for record in trial_records}
    target_trials = max(int(n_trials), len(config["anchors"]))
    anchor_candidates = [
        parameters_from_anchor(anchor) for anchor in config.get("anchors", [])
    ]
    broad_budget = max(0, target_trials - len(anchor_candidates))
    broad_budget = min(int(config["search"].get("sobol_trials", 128)), broad_budget)
    candidates = anchor_candidates + sobol_candidates(config, broad_budget)
    trial_records = run_candidate_batch(
        candidates=candidates,
        existing_records=trial_records,
        seen_labels=seen_labels,
        seen_param_keys=seen_param_keys,
        model=model,
        cases=tuning_cases,
        stage12c_config=stage12c_config,
        stage12d_config=config,
        baseline_metrics=baseline_tuning_metrics,
        split_name="tuning",
        report_dir=paths["report_dir"],
        fail_fast=fail_fast,
    )

    remaining_budget = max(0, target_trials - len(trial_records))
    if should_run_local_refinement(config, target_trials, remaining_budget):
        local_candidates = local_refinement_candidates(
            records=trial_records,
            config=config,
            needed=remaining_budget,
            seen_param_keys=seen_param_keys,
        )
        trial_records = run_candidate_batch(
            candidates=local_candidates,
            existing_records=trial_records,
            seen_labels=seen_labels,
            seen_param_keys=seen_param_keys,
            model=model,
            cases=tuning_cases,
            stage12c_config=stage12c_config,
            stage12d_config=config,
            baseline_metrics=baseline_tuning_metrics,
            split_name="tuning",
            report_dir=paths["report_dir"],
            fail_fast=fail_fast,
        )

    top_for_validation = select_top_trials(
        trial_records,
        limit=int(config["search"].get("top_validation_count", 20)),
    )
    validation_records = []
    for record in top_for_validation:
        params = parameters_from_record(record)
        rows = evaluate_parameters(
            cases=validation_cases,
            params=params,
            model=model,
            stage12c_config=stage12c_config,
            stage12d_config=config,
            fail_fast=fail_fast,
        )
        metrics = aggregate_rows(rows=rows, config=config, split_name="validation")
        score = score_metrics(
            metrics=metrics,
            baseline=baseline_validation_metrics,
            config=config,
        )
        validation_records.append(
            {
                **flatten_metrics(params.label, metrics),
                **params_values(params),
                "objective": score["objective"],
                "hard_pass": bool(score["hard_pass"]),
                "violations": ";".join(score["violations"]),
            }
        )
    write_table_outputs(
        validation_records,
        paths["report_dir"] / "validation_summary.csv",
        paths["report_dir"] / "validation_summary.json",
    )

    selected_params = select_final_candidates(
        validation_records=validation_records,
        trial_records=trial_records,
        config=config,
    )
    full_records = []
    for role, params in selected_params:
        rows = evaluate_parameters(
            cases=full_cases,
            params=params,
            model=model,
            stage12c_config=stage12c_config,
            stage12d_config=config,
            fail_fast=fail_fast,
        )
        metrics = aggregate_rows(rows=rows, config=config, split_name="full")
        score = score_metrics(
            metrics=metrics,
            baseline=baseline_full_metrics,
            config=config,
        )
        full_records.append(
            {
                "selection_role": role,
                **flatten_metrics(params.label, metrics),
                **params_values(params),
                "objective": score["objective"],
                "hard_pass": bool(score["hard_pass"]),
                "violations": ";".join(score["violations"]),
                "soc_improvement_fraction": improvement_fraction(
                    baseline_full_metrics["median_soc_rmse"],
                    metrics["median_soc_rmse"],
                ),
                "voltage_improvement_fraction": improvement_fraction(
                    baseline_full_metrics["median_voltage_rmse_v"],
                    metrics["median_voltage_rmse_v"],
                ),
            }
        )
    write_table_outputs(
        full_records,
        paths["report_dir"] / "full_replay_summary.csv",
        paths["report_dir"] / "full_replay_summary.json",
    )
    write_table_outputs(
        selected_candidate_rows(validation_records, full_records),
        paths["report_dir"] / "top_candidates.csv",
        paths["report_dir"] / "top_candidates.json",
    )
    write_figures(
        paths=paths,
        trials=trial_records,
        full_records=full_records,
        baseline_full=baseline_full_metrics,
    )
    recommendation = final_recommendation(full_records, config)
    report_path = write_report(
        paths=paths,
        config=config,
        baseline_check=baseline_check,
        trials=trial_records,
        validation=validation_records,
        full_replay=full_records,
        selected=selected_params,
        recommendation=recommendation,
    )
    return {
        "mode": mode,
        "trial_count": len(trial_records),
        "validation_count": len(validation_records),
        "full_replay_count": len(full_records),
        "baseline_passed": bool(baseline_check["passed"]),
        "recommendation": recommendation,
        "trials_csv": relative_path(paths["report_dir"] / "trials.csv", repo_root),
        "optimization_report": relative_path(report_path, repo_root),
    }


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def output_paths(*, config: dict[str, Any], repo_root: Path) -> dict[str, Path]:
    return {
        "report_dir": repo_root / config["output"]["report_dir"],
        "figure_dir": repo_root / config["output"]["figure_dir"],
    }


def relative_path(path: Path, repo_root: Path) -> str:
    return str(path.resolve().relative_to(repo_root.resolve())).replace("\\", "/")


def thermal_rows_from_summary(
    summary: dict[str, Any],
    *,
    suite_filter: str = "all",
    profile_filter: str = "all",
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in summary["rows"]
        if row.get("method") == "thermal_voltage_observer"
        and bool(row.get("success", False))
        and row_matches_filters(row, suite_filter=suite_filter, profile_filter=profile_filter)
    ]
    if not rows:
        raise ValueError("Stage 12C summary has no successful thermal observer rows")
    return rows


def load_replay_cases(
    *,
    config: dict[str, Any],
    repo_root: Path,
    summary: dict[str, Any],
    suite_filter: str,
    profile_filter: str,
) -> list[ReplayCase]:
    cases = []
    for row in thermal_rows_from_summary(
        summary,
        suite_filter=suite_filter,
        profile_filter=profile_filter,
    ):
        trace_rel = row.get("trace_csv")
        if not trace_rel:
            raise ValueError(f"Missing trace_csv for case {row.get('case_id')}")
        trace_path = repo_root / str(trace_rel)
        if not trace_path.exists():
            fallback = repo_root / config["input"]["stage12c_trace_dir"] / trace_path.name
            trace_path = fallback if fallback.exists() else trace_path
        if not trace_path.exists():
            raise FileNotFoundError(f"Missing Stage 12C trace: {trace_path}")
        frame = pd.read_csv(trace_path, usecols=TRACE_USECOLS)
        cases.append(
            ReplayCase(
                case_id=str(row["case_id"]),
                suite=str(row["suite"]),
                profile=str(row["profile"]),
                fidelity=str(row.get("fidelity", "")),
                truth_temperature_c=float(row.get("truth_temperature_c", np.nan)),
                observer_temperature_bias_k=float(
                    row.get("observer_temperature_bias_k", 0.0)
                ),
                voltage_noise_std_v=float(row.get("voltage_noise_std_v", 0.0)),
                current_bias_c_rate=float(row.get("current_bias_c_rate", 0.0)),
                capacity_scale=float(row.get("capacity_scale", 1.0)),
                lli_initial_soc_offset=float(row.get("lli_initial_soc_offset", 0.0)),
                resistance_scale=float(row.get("resistance_scale", 1.0)),
                trace_path=trace_path,
                time_s=frame["time_s"].to_numpy(dtype=float),
                observer_current_a=frame["observer_current_a"].to_numpy(dtype=float),
                measured_voltage_v=frame["measured_voltage_v"].to_numpy(dtype=float),
                observer_temperature_k=frame["observer_temperature_k"].to_numpy(dtype=float),
                true_soc=frame["true_soc"].to_numpy(dtype=float),
                nominal_soc=frame["nominal_soc"].to_numpy(dtype=float),
                open_loop_soc=frame["open_loop_soc"].to_numpy(dtype=float),
            )
        )
    if suite_filter == "all" and profile_filter == "all" and len(cases) != int(summary["case_count"]):
        raise ValueError(
            f"Expected {summary['case_count']} trace cases, loaded {len(cases)}"
        )
    return cases


def row_matches_filters(
    row: dict[str, Any],
    *,
    suite_filter: str,
    profile_filter: str,
) -> bool:
    suite_ok = suite_filter == "all" or str(row.get("suite")) == str(suite_filter)
    profile_ok = profile_filter == "all" or str(row.get("profile")) == str(profile_filter)
    return bool(suite_ok and profile_ok)


def filter_cases(
    cases: list[ReplayCase],
    *,
    config: dict[str, Any],
    split_name: str,
) -> list[ReplayCase]:
    if split_name == "full":
        return list(cases)
    tuning = [
        case for case in cases if is_tuning_case(case.suite, case.profile, config)
    ]
    if split_name == "tuning":
        return tuning
    if split_name == "validation":
        tuning_ids = {case.case_id for case in tuning}
        return [case for case in cases if case.case_id not in tuning_ids]
    raise KeyError(f"Unsupported split: {split_name}")


def is_tuning_case(suite: str, profile: str, config: dict[str, Any]) -> bool:
    split = config["splits"]["tuning"]
    return str(profile) in [str(item) for item in split.get(str(suite), [])]


def is_tuning_row(row: dict[str, Any], config: dict[str, Any]) -> bool:
    return is_tuning_case(str(row["suite"]), str(row["profile"]), config)


def parameters_from_anchor(anchor: dict[str, Any]) -> TrialParameters:
    return TrialParameters(
        label=str(anchor["label"]),
        gain=float(anchor["gain"]),
        residual_filter_tau_s=float(anchor["residual_filter_tau_s"]),
        max_abs_soc_correction_per_step=float(
            anchor["max_abs_soc_correction_per_step"]
        ),
        current_bias_filter_tau_s=float(anchor["current_bias_filter_tau_s"]),
        temperature_filter_tau_s=float(anchor["temperature_filter_tau_s"]),
    )


def parameters_from_record(record: dict[str, Any]) -> TrialParameters:
    return TrialParameters(
        label=str(record["label"]),
        gain=float(record["gain"]),
        residual_filter_tau_s=float(record["residual_filter_tau_s"]),
        max_abs_soc_correction_per_step=float(
            record["max_abs_soc_correction_per_step"]
        ),
        current_bias_filter_tau_s=float(record["current_bias_filter_tau_s"]),
        temperature_filter_tau_s=float(record["temperature_filter_tau_s"]),
    )


def params_values(params: TrialParameters) -> dict[str, float]:
    return {name: float(getattr(params, name)) for name in PARAMETER_NAMES}


def build_observer_config(
    params: TrialParameters,
    config: dict[str, Any],
) -> LPVSOCObserverConfig:
    fixed = config["fixed_observer"]
    return LPVSOCObserverConfig(
        gain=float(params.gain),
        residual_filter_tau_s=float(params.residual_filter_tau_s),
        slope_step_soc=float(fixed["slope_step_soc"]),
        min_abs_slope_v_per_soc=float(fixed["min_abs_slope_v_per_soc"]),
        max_abs_soc_correction_per_step=float(
            params.max_abs_soc_correction_per_step
        ),
        soc_min=float(fixed["soc_bounds"][0]),
        soc_max=float(fixed["soc_bounds"][1]),
        default_dt_s=float(fixed["default_dt_s"]),
        capacity_scale=float(fixed.get("capacity_scale", 1.0)),
    )


def apply_trial_model_settings(model: Any, params: TrialParameters) -> None:
    model.current_bias_filter_tau_s = float(params.current_bias_filter_tau_s)
    model.temperature_filter_tau_s = float(params.temperature_filter_tau_s)


def evaluate_parameters(
    *,
    cases: list[ReplayCase],
    params: TrialParameters,
    model: Any,
    stage12c_config: dict[str, Any],
    stage12d_config: dict[str, Any],
    fail_fast: bool,
) -> list[dict[str, Any]]:
    """Replay the thermal observer for one parameter set and return case rows."""

    rows = []
    observer_config = build_observer_config(params, stage12d_config)
    apply_trial_model_settings(model, params)
    for case in cases:
        try:
            trace = run_thermal_observer_trace(
                observer=ThermalLPVSOCObserver(
                    thermal_lpv_model=model,
                    config=observer_config,
                ),
                time_s=case.time_s,
                current_a=case.observer_current_a,
                measured_voltage_v=case.measured_voltage_v,
                temperature_k=case.observer_temperature_k,
                initial_soc_estimate=case.initial_soc_estimate,
            )
            metrics = compute_metrics(
                true_soc=case.true_soc,
                nominal_soc=case.nominal_soc,
                measured_voltage_v=case.measured_voltage_v,
                open_loop_soc=case.open_loop_soc,
                trace=trace,
                observer_config=observer_config,
                config=stage12c_config,
            )
            metrics["saturation_fraction"] = saturation_fraction(
                trace=trace,
                correction_limit=observer_config.max_abs_soc_correction_per_step,
            )
            rows.append(
                {
                    "case_id": case.case_id,
                    "suite": case.suite,
                    "profile": case.profile,
                    "method": "thermal_voltage_observer",
                    "success": True,
                    "fidelity": case.fidelity,
                    "truth_temperature_c": float(case.truth_temperature_c),
                    "observer_temperature_bias_k": float(
                        case.observer_temperature_bias_k
                    ),
                    "voltage_noise_std_v": float(case.voltage_noise_std_v),
                    "current_bias_c_rate": float(case.current_bias_c_rate),
                    "capacity_scale": float(case.capacity_scale),
                    "lli_initial_soc_offset": float(case.lli_initial_soc_offset),
                    "resistance_scale": float(case.resistance_scale),
                    **metrics,
                }
            )
        except Exception as exc:
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": case.case_id,
                    "suite": case.suite,
                    "profile": case.profile,
                    "method": "thermal_voltage_observer",
                    "success": False,
                    "fidelity": case.fidelity,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
    return rows


def saturation_fraction(
    *,
    trace: dict[str, np.ndarray],
    correction_limit: float,
) -> float:
    if correction_limit <= 0.0:
        return 0.0
    correction = np.asarray(trace.get("soc_correction", np.array([])), dtype=float)
    if correction.size == 0:
        return 0.0
    return float(np.mean(np.abs(correction) >= 0.999 * float(correction_limit)))


def aggregate_rows(
    *,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    split_name: str,
) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No rows available for split {split_name}")
    if "saturation_fraction" not in frame:
        frame["saturation_fraction"] = np.nan
    if "success" in frame:
        successful = frame[frame["success"] == True].copy()
    else:
        successful = frame.copy()
    method_summary, suite_summary, _pair_summary = build_summaries(successful)
    soc_values = successful["soc_rmse"].to_numpy(dtype=float)
    voltage_values = successful["voltage_rmse_v"].to_numpy(dtype=float)
    result = {
        "split": split_name,
        "case_count": int(len(successful)),
        "failed_row_count": int(len(frame) - len(successful)),
        "warning_count": int(successful["warning"].sum()),
        "median_soc_rmse": nanmedian(soc_values),
        "p90_soc_rmse": nanpercentile(soc_values, 90.0),
        "median_voltage_rmse_v": nanmedian(voltage_values),
        "median_saturation_fraction": nanmedian(successful["saturation_fraction"]),
        "max_lpv_clip_count": int(successful["lpv_clip_count"].max()),
        "max_temperature_clip_count": int(successful["temperature_clip_count"].max()),
        "method_summary": method_summary,
        "suite_summary": suite_summary,
        "suites": {},
    }
    for suite, group in successful.groupby("suite"):
        result["suites"][str(suite)] = {
            "case_count": int(len(group)),
            "warning_count": int(group["warning"].sum()),
            "median_soc_rmse": nanmedian(group["soc_rmse"]),
            "p90_soc_rmse": nanpercentile(group["soc_rmse"], 90.0),
            "median_voltage_rmse_v": nanmedian(group["voltage_rmse_v"]),
            "median_saturation_fraction": nanmedian(group["saturation_fraction"]),
            "max_lpv_clip_count": int(group["lpv_clip_count"].max()),
            "max_temperature_clip_count": int(group["temperature_clip_count"].max()),
        }
    return result


def nanmedian(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmedian(array))


def nanpercentile(values: Any, percentile: float) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanpercentile(array, percentile))


def compare_baseline_metrics(
    *,
    replay: dict[str, Any],
    reference: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    tolerances = config["baseline"]["tolerance"]
    checks = {}
    for key in ("median_soc_rmse", "p90_soc_rmse", "median_voltage_rmse_v"):
        delta = abs(float(replay[key]) - float(reference[key]))
        checks[key] = {
            "reference": float(reference[key]),
            "replay": float(replay[key]),
            "abs_delta": float(delta),
            "tolerance": float(tolerances[key]),
            "passed": bool(delta <= float(tolerances[key])),
        }
    warning_delta = abs(int(replay["warning_count"]) - int(reference["warning_count"]))
    checks["warning_count"] = {
        "reference": int(reference["warning_count"]),
        "replay": int(replay["warning_count"]),
        "abs_delta": int(warning_delta),
        "tolerance": int(tolerances["warning_count"]),
        "passed": bool(warning_delta <= int(tolerances["warning_count"])),
    }
    return {
        "passed": bool(all(check["passed"] for check in checks.values())),
        "checks": checks,
    }


def safe_ratio(value: float, baseline: float) -> float:
    value = float(value)
    baseline = float(baseline)
    if not np.isfinite(value):
        return float("inf")
    if not np.isfinite(baseline) or abs(baseline) <= 1.0e-15:
        return 0.0 if abs(value) <= 1.0e-15 else float("inf")
    return float(value / baseline)


def score_metrics(
    *,
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    weights = config["objective"]["weights"]
    penalties = config["objective"]["penalties"]
    objective = (
        float(weights["median_soc_rmse"])
        * safe_ratio(metrics["median_soc_rmse"], baseline["median_soc_rmse"])
        + float(weights["p90_soc_rmse"])
        * safe_ratio(metrics["p90_soc_rmse"], baseline["p90_soc_rmse"])
        + float(weights["median_voltage_rmse_v"])
        * safe_ratio(
            metrics["median_voltage_rmse_v"],
            baseline["median_voltage_rmse_v"],
        )
        + float(weights["warning_count"])
        * safe_ratio(metrics["warning_count"], max(float(baseline["warning_count"]), 1.0))
        + float(weights["median_saturation_fraction"])
        * float(metrics["median_saturation_fraction"])
    )
    suite_objective = 0.0
    fresh = suite_metric(metrics, "fresh_main", "median_soc_rmse")
    fresh_base = suite_metric(baseline, "fresh_main", "median_soc_rmse")
    if np.isfinite(fresh) and np.isfinite(fresh_base) and fresh > fresh_base:
        suite_objective += float(penalties["fresh_soc_relative_degradation"]) * (
            fresh / fresh_base - 1.0
        )
    tbias = suite_metric(metrics, "temperature_bias", "median_soc_rmse")
    tbias_base = suite_metric(baseline, "temperature_bias", "median_soc_rmse")
    if np.isfinite(tbias) and np.isfinite(tbias_base) and tbias > tbias_base:
        suite_objective += float(
            penalties["temperature_bias_soc_relative_degradation"]
        ) * (tbias / tbias_base - 1.0)
    sensor_warnings = suite_metric(metrics, "sensor_bias", "warning_count")
    sensor_base = suite_metric(baseline, "sensor_bias", "warning_count")
    if np.isfinite(sensor_warnings) and np.isfinite(sensor_base):
        suite_objective += float(penalties["sensor_bias_warning_delta"]) * max(
            0.0,
            sensor_warnings - sensor_base,
        )
    objective += suite_objective
    violations = constraint_violations(
        metrics=metrics,
        baseline=baseline,
        config=config,
    )
    return {
        "objective": float(objective),
        "suite_penalty": float(suite_objective),
        "hard_pass": bool(not violations),
        "violations": violations,
    }


def suite_metric(metrics: dict[str, Any], suite: str, key: str) -> float:
    value = metrics.get("suites", {}).get(suite, {}).get(key, float("nan"))
    return float(value)


def constraint_violations(
    *,
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    constraints = config["constraints"]
    violations = []
    warning_limit = min(
        int(constraints["warning_count_max"]),
        int(baseline["warning_count"]),
    )
    if int(metrics["warning_count"]) > warning_limit:
        violations.append("warning_count")
    if safe_ratio(metrics["p90_soc_rmse"], baseline["p90_soc_rmse"]) > float(
        constraints["p90_soc_rmse_relative_max"]
    ):
        violations.append("p90_soc_rmse")
    if safe_ratio(
        suite_metric(metrics, "fresh_main", "median_soc_rmse"),
        suite_metric(baseline, "fresh_main", "median_soc_rmse"),
    ) > float(constraints["fresh_soc_rmse_relative_max"]):
        violations.append("fresh_soc_rmse")
    tbias_ratio = safe_ratio(
        suite_metric(metrics, "temperature_bias", "median_soc_rmse"),
        suite_metric(baseline, "temperature_bias", "median_soc_rmse"),
    )
    if np.isfinite(tbias_ratio) and tbias_ratio > float(
        constraints["temperature_bias_soc_rmse_relative_max"]
    ):
        violations.append("temperature_bias_soc_rmse")
    if float(metrics["median_saturation_fraction"]) > float(
        constraints["median_saturation_fraction_max"]
    ):
        violations.append("median_saturation_fraction")
    fresh_lpv = suite_metric(metrics, "fresh_main", "max_lpv_clip_count")
    if np.isfinite(fresh_lpv) and fresh_lpv > int(
        constraints["fresh_max_lpv_clip_count"]
    ):
        violations.append("fresh_lpv_clip")
    fresh_temp = suite_metric(metrics, "fresh_main", "max_temperature_clip_count")
    if np.isfinite(fresh_temp) and fresh_temp > int(
        constraints["fresh_max_temperature_clip_count"]
    ):
        violations.append("fresh_temperature_clip")
    if int(metrics["failed_row_count"]) > 0:
        violations.append("failed_rows")
    return violations


def flatten_metrics(label: str, metrics: dict[str, Any]) -> dict[str, Any]:
    row = {
        "label": label,
        "split": metrics["split"],
        "case_count": int(metrics["case_count"]),
        "failed_row_count": int(metrics["failed_row_count"]),
        "warning_count": int(metrics["warning_count"]),
        "median_soc_rmse": float(metrics["median_soc_rmse"]),
        "p90_soc_rmse": float(metrics["p90_soc_rmse"]),
        "median_voltage_rmse_v": float(metrics["median_voltage_rmse_v"]),
        "median_saturation_fraction": float(metrics["median_saturation_fraction"]),
        "max_lpv_clip_count": int(metrics["max_lpv_clip_count"]),
        "max_temperature_clip_count": int(metrics["max_temperature_clip_count"]),
    }
    for suite, suite_metrics in metrics["suites"].items():
        prefix = f"{suite}_"
        row[prefix + "case_count"] = int(suite_metrics["case_count"])
        row[prefix + "warning_count"] = int(suite_metrics["warning_count"])
        row[prefix + "median_soc_rmse"] = float(suite_metrics["median_soc_rmse"])
        row[prefix + "p90_soc_rmse"] = float(suite_metrics["p90_soc_rmse"])
        row[prefix + "median_voltage_rmse_v"] = float(
            suite_metrics["median_voltage_rmse_v"]
        )
        row[prefix + "median_saturation_fraction"] = float(
            suite_metrics["median_saturation_fraction"]
        )
        row[prefix + "max_lpv_clip_count"] = int(
            suite_metrics["max_lpv_clip_count"]
        )
        row[prefix + "max_temperature_clip_count"] = int(
            suite_metrics["max_temperature_clip_count"]
        )
    return row


def sobol_candidates(config: dict[str, Any], count: int) -> list[TrialParameters]:
    if count <= 0:
        return []
    sampler = qmc.Sobol(
        d=len(PARAMETER_NAMES),
        scramble=True,
        seed=int(config["search"]["seed"]),
    )
    m = int(math.ceil(math.log2(max(count, 1))))
    samples = sampler.random_base2(m=m)[:count]
    return [
        parameters_from_unit(
            label=f"sobol_{index:03d}",
            unit=sample,
            config=config,
        )
        for index, sample in enumerate(samples)
    ]


def parameters_from_unit(
    *,
    label: str,
    unit: np.ndarray,
    config: dict[str, Any],
) -> TrialParameters:
    params = {}
    for name, u in zip(PARAMETER_NAMES, unit):
        spec = config["search"]["parameters"][name]
        low = float(spec["low"])
        high = float(spec["high"])
        if str(spec["scale"]) == "log":
            value = math.exp(math.log(low) + float(u) * (math.log(high) - math.log(low)))
        else:
            value = low + float(u) * (high - low)
        params[name] = value
    return TrialParameters(label=label, **params)


def param_key(record: dict[str, Any]) -> tuple[float, ...]:
    return tuple(round(float(record[name]), 12) for name in PARAMETER_NAMES)


def params_key(params: TrialParameters) -> tuple[float, ...]:
    return tuple(round(float(getattr(params, name)), 12) for name in PARAMETER_NAMES)


def run_candidate_batch(
    *,
    candidates: list[TrialParameters],
    existing_records: list[dict[str, Any]],
    seen_labels: set[str],
    seen_param_keys: set[tuple[float, ...]],
    model: Any,
    cases: list[ReplayCase],
    stage12c_config: dict[str, Any],
    stage12d_config: dict[str, Any],
    baseline_metrics: dict[str, Any],
    split_name: str,
    report_dir: Path,
    fail_fast: bool,
) -> list[dict[str, Any]]:
    records = list(existing_records)
    for params in candidates:
        if params.label in seen_labels or params_key(params) in seen_param_keys:
            continue
        rows = evaluate_parameters(
            cases=cases,
            params=params,
            model=model,
            stage12c_config=stage12c_config,
            stage12d_config=stage12d_config,
            fail_fast=fail_fast,
        )
        metrics = aggregate_rows(rows=rows, config=stage12d_config, split_name=split_name)
        score = score_metrics(
            metrics=metrics,
            baseline=baseline_metrics,
            config=stage12d_config,
        )
        record = {
            **flatten_metrics(params.label, metrics),
            **params_values(params),
            "objective": score["objective"],
            "hard_pass": bool(score["hard_pass"]),
            "violations": ";".join(score["violations"]),
        }
        records.append(record)
        seen_labels.add(params.label)
        seen_param_keys.add(params_key(params))
        write_table_outputs(
            records,
            report_dir / "trials.csv",
            report_dir / "trials.json",
        )
    return records


def should_run_local_refinement(
    config: dict[str, Any],
    target_trials: int,
    remaining_budget: int,
) -> bool:
    return (
        remaining_budget > 0
        and target_trials >= int(config["search"].get("local_min_total_trials", 32))
    )


def local_refinement_candidates(
    *,
    records: list[dict[str, Any]],
    config: dict[str, Any],
    needed: int,
    seen_param_keys: set[tuple[float, ...]],
) -> list[TrialParameters]:
    if needed <= 0:
        return []
    top = select_top_trials(records, int(config["search"].get("local_top_k", 10)))
    candidates = []
    used = set(seen_param_keys)
    for source_index, record in enumerate(top):
        source = parameters_from_record(record)
        for name in PARAMETER_NAMES:
            for direction in (-1, 1):
                params = perturb_parameter(source, name, direction, config)
                key = params_key(params)
                if key in used:
                    continue
                used.add(key)
                candidates.append(
                    TrialParameters(
                        label=f"local_{source_index:02d}_{name}_{'up' if direction > 0 else 'down'}",
                        gain=params.gain,
                        residual_filter_tau_s=params.residual_filter_tau_s,
                        max_abs_soc_correction_per_step=params.max_abs_soc_correction_per_step,
                        current_bias_filter_tau_s=params.current_bias_filter_tau_s,
                        temperature_filter_tau_s=params.temperature_filter_tau_s,
                    )
                )
                if len(candidates) >= needed:
                    return candidates
    return candidates


def perturb_parameter(
    source: TrialParameters,
    name: str,
    direction: int,
    config: dict[str, Any],
) -> TrialParameters:
    values = params_values(source)
    spec = config["search"]["parameters"][name]
    low = float(spec["low"])
    high = float(spec["high"])
    value = float(values[name])
    if str(spec["scale"]) == "log":
        factor = math.sqrt(2.0) if direction > 0 else 1.0 / math.sqrt(2.0)
        values[name] = float(np.clip(value * factor, low, high))
    else:
        step = 0.10 * (high - low)
        values[name] = float(np.clip(value + direction * step, low, high))
    return TrialParameters(label=source.label, **values)


def select_top_trials(records: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    pool = [record for record in records if bool(record.get("hard_pass", False))]
    if not pool:
        pool = list(records)
    return sorted(pool, key=lambda record: float(record["objective"]))[:limit]


def load_existing_trials(report_dir: Path) -> list[dict[str, Any]]:
    path = report_dir / "trials.json"
    if not path.exists():
        return []
    payload = read_json(path)
    if isinstance(payload, list):
        return payload
    return list(payload.get("trials", []))


def select_final_candidates(
    *,
    validation_records: list[dict[str, Any]],
    trial_records: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[tuple[str, TrialParameters]]:
    if not validation_records:
        return [("baseline", parameters_from_anchor(config["anchors"][0]))]
    pool = [record for record in validation_records if bool(record.get("hard_pass", False))]
    if not pool:
        pool = validation_records
    by_label = {record["label"]: record for record in trial_records}
    selected: list[tuple[str, TrialParameters]] = [
        ("baseline", parameters_from_anchor(config["anchors"][0]))
    ]
    choices = [
        ("best_soc", min(pool, key=lambda row: float(row["median_soc_rmse"]))),
        (
            "best_voltage",
            min(pool, key=lambda row: float(row["median_voltage_rmse_v"])),
        ),
        ("balanced", min(pool, key=lambda row: float(row["objective"]))),
    ]
    seen = {"baseline"}
    for role, validation_row in choices:
        label = str(validation_row["label"])
        if label in seen:
            continue
        source = by_label.get(label, validation_row)
        selected.append((role, parameters_from_record(source)))
        seen.add(label)
    max_candidates = int(config["search"].get("final_candidate_count", 3))
    return selected[: max_candidates + 1]


def selected_candidate_rows(
    validation_records: list[dict[str, Any]],
    full_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    validation_by_label = {row["label"]: row for row in validation_records}
    rows = []
    for full in full_records:
        row = dict(full)
        validation = validation_by_label.get(row["label"])
        if validation is not None:
            row["validation_objective"] = validation["objective"]
            row["validation_hard_pass"] = validation["hard_pass"]
            row["validation_violations"] = validation["violations"]
        rows.append(row)
    return rows


def improvement_fraction(baseline: float, value: float) -> float:
    if not np.isfinite(baseline) or abs(float(baseline)) <= 1.0e-15:
        return 0.0
    return float((float(baseline) - float(value)) / float(baseline))


def final_recommendation(full_records: list[dict[str, Any]], config: dict[str, Any]) -> str:
    acceptance = config["acceptance"]
    eligible = []
    for record in full_records:
        if record["label"] == "baseline" or not bool(record.get("hard_pass", False)):
            continue
        soc_ok = float(record["soc_improvement_fraction"]) >= float(
            acceptance["median_soc_rmse_improvement_min_fraction"]
        )
        voltage_ok = float(record["voltage_improvement_fraction"]) >= float(
            acceptance["median_voltage_rmse_improvement_min_fraction"]
        )
        if soc_ok or voltage_ok:
            eligible.append(record)
    if eligible:
        best = sorted(eligible, key=lambda row: float(row["objective"]))[0]
        return (
            f"{best['label']} passed Stage 12C replay gates; run Stage 13 aging "
            "replay before replacing the mainline"
        )
    return "keep baseline; no candidate passed the Stage 12D replacement gates"


def write_table_outputs(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    write_json(json_path, rows)


def write_figures(
    *,
    paths: dict[str, Path],
    trials: list[dict[str, Any]],
    full_records: list[dict[str, Any]],
    baseline_full: dict[str, Any],
) -> None:
    figure_dir = paths["figure_dir"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    write_pareto_figure(trials, figure_dir / "pareto_soc_voltage.png")
    write_parameter_importance_figure(trials, figure_dir / "parameter_importance.png")
    write_suite_tradeoff_heatmap(
        full_records=full_records,
        baseline_full=baseline_full,
        path=figure_dir / "suite_tradeoff_heatmap.png",
    )


def write_pareto_figure(trials: list[dict[str, Any]], path: Path) -> None:
    if not trials:
        return
    frame = pd.DataFrame(trials)
    fig, axis = plt.subplots(figsize=(7, 5))
    scatter = axis.scatter(
        frame["median_soc_rmse"],
        frame["median_voltage_rmse_v"],
        c=frame["warning_count"],
        cmap="viridis",
        s=30,
        alpha=0.85,
    )
    axis.set_xlabel("Median SOC RMSE")
    axis.set_ylabel("Median voltage RMSE [V]")
    axis.set_title("Stage 12D tuning Pareto view")
    fig.colorbar(scatter, ax=axis, label="Warning count")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_parameter_importance_figure(trials: list[dict[str, Any]], path: Path) -> None:
    if len(trials) < 3:
        return
    frame = pd.DataFrame(trials)
    values = []
    for name in PARAMETER_NAMES:
        corr = frame[[name, "objective"]].corr(method="spearman").iloc[0, 1]
        values.append(0.0 if not np.isfinite(corr) else abs(float(corr)))
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar(PARAMETER_NAMES, values, color="#4c78a8")
    axis.set_ylabel("|Spearman corr with objective|")
    axis.set_title("Stage 12D parameter importance proxy")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_suite_tradeoff_heatmap(
    *,
    full_records: list[dict[str, Any]],
    baseline_full: dict[str, Any],
    path: Path,
) -> None:
    if not full_records:
        return
    suites = ["fresh_main", "aging_stress", "sensor_bias", "temperature_bias"]
    labels = [str(record["label"]) for record in full_records]
    matrix = np.full((len(labels), len(suites)), np.nan, dtype=float)
    for i, record in enumerate(full_records):
        for j, suite in enumerate(suites):
            key = f"{suite}_median_soc_rmse"
            baseline = suite_metric(baseline_full, suite, "median_soc_rmse")
            if key in record and np.isfinite(baseline) and baseline > 0.0:
                matrix[i, j] = float(record[key]) / baseline
    fig, axis = plt.subplots(figsize=(7, max(3, 0.45 * len(labels))))
    image = axis.imshow(matrix, cmap="coolwarm", vmin=0.8, vmax=1.2, aspect="auto")
    axis.set_xticks(np.arange(len(suites)), suites, rotation=30, ha="right")
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set_title("Suite SOC RMSE ratio vs baseline")
    fig.colorbar(image, ax=axis, label="SOC RMSE / baseline")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    *,
    paths: dict[str, Path],
    config: dict[str, Any],
    baseline_check: dict[str, Any],
    trials: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    full_replay: list[dict[str, Any]],
    selected: list[tuple[str, TrialParameters]],
    recommendation: str,
) -> Path:
    path = paths["report_dir"] / "optimization_report.md"
    top_trials = sorted(trials, key=lambda row: float(row["objective"]))[:10]
    lines = [
        "# Stage 12D Observer Parameter Optimization",
        "",
        f"Generated: {now_text()}",
        "",
        "## Baseline Replay",
        "",
        f"- Passed: `{baseline_check['passed']}`",
    ]
    for key, check in baseline_check["checks"].items():
        lines.append(
            f"- `{key}` replay `{check['replay']}` vs reference `{check['reference']}` "
            f"(delta `{check['abs_delta']}`)"
        )
    lines.extend(
        [
            "",
            "## Search Space",
            "",
            "| parameter | low | high | scale |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for name, spec in config["search"]["parameters"].items():
        lines.append(
            f"| `{name}` | {spec['low']} | {spec['high']} | {spec['scale']} |"
        )
    lines.extend(["", "## Top Tuning Trials", ""])
    lines.extend(markdown_table(top_trials, ["label", "objective", "hard_pass", "median_soc_rmse", "p90_soc_rmse", "median_voltage_rmse_v", "warning_count", "violations"]))
    lines.extend(["", "## Validation Summary", ""])
    lines.extend(markdown_table(validation[:10], ["label", "objective", "hard_pass", "median_soc_rmse", "p90_soc_rmse", "median_voltage_rmse_v", "warning_count", "violations"]))
    lines.extend(["", "## Full Replay Candidates", ""])
    lines.extend(markdown_table(full_replay, ["selection_role", "label", "hard_pass", "median_soc_rmse", "p90_soc_rmse", "median_voltage_rmse_v", "warning_count", "soc_improvement_fraction", "voltage_improvement_fraction", "violations"]))
    if selected:
        lines.extend(["", "## Selected Parameter Sets", ""])
        for role, params in selected:
            values = ", ".join(
                f"{name}={getattr(params, name):.8g}" for name in PARAMETER_NAMES
            )
            lines.append(f"- `{role}` / `{params.label}`: {values}")
    lines.extend(
        [
            "",
            "## Figures",
            "",
            "- `figures/stage12d_observer_parameter_optimization/pareto_soc_voltage.png`",
            "- `figures/stage12d_observer_parameter_optimization/parameter_importance.png`",
            "- `figures/stage12d_observer_parameter_optimization/suite_tradeoff_heatmap.png`",
            "",
            "## Recommendation",
            "",
            recommendation,
            "",
            "Stage 13 aging replay is still required before changing mainline Stage 7 observer parameters.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = f"{value:.6g}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines
