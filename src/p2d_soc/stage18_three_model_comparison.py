"""Stage 18 three-model comparison for presentation figures.

This stage does not run estimators.  It consumes Stage 17 replay traces plus
optional Stage 16 EKF replay traces and builds presentation-oriented comparisons
between:

* high-fidelity DFN truth,
* SPMe+EKF,
* 3DLPV with voltage residual correction,
* thermal LPV+EKF dynamic-gain candidates.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd


ESTIMATOR_METHODS = (
    "spme_dynamic_surrogate_ekf",
    "thermal_voltage_observer",
    "thermal_voltage_ekf_dynamic_observer",
    "thermal_voltage_ekf_dynamic_guarded_observer",
)
RECOMMENDED_MAINLINE_METHOD = "thermal_voltage_ekf_dynamic_guarded_observer"
PRECISION_UPPER_BOUND_METHOD = "thermal_voltage_ekf_dynamic_observer"
STAGE16_EKF_METHODS = {
    "thermal_voltage_ekf_dynamic_observer",
    "thermal_voltage_ekf_dynamic_guarded_observer",
}
DEFAULT_DISPLAY_NAMES = {
    "truth": "高保真DFN模型",
    "spme_dynamic_surrogate_ekf": "SPMe+EKF",
    "thermal_voltage_observer": "3DLPV+电压残差校正",
    "thermal_voltage_ekf_dynamic_observer": "3DLPV+动态增益EKF",
    "thermal_voltage_ekf_dynamic_guarded_observer": "3DLPV+动态增益EKF(guarded)",
}
METHOD_COLOURS = {
    "truth": "#111111",
    "spme_dynamic_surrogate_ekf": "#7b5fb2",
    "thermal_voltage_observer": "#2c6fbb",
    "thermal_voltage_ekf_dynamic_observer": "#b45f06",
    "thermal_voltage_ekf_dynamic_guarded_observer": "#6f4a1e",
}
PROFILE_ORDER = [
    "hppc_validation",
    "dst_like_dynamic",
    "fuds_like_dynamic",
    "udds_like_mild",
    "constant_1c_discharge",
    "mixed_charge_discharge",
    "low_soc_high_current",
    "high_soc_charge",
]
SUITE_ORDER = ["fresh_main", "temperature_bias", "sensor_bias", "aging_stress"]
PROFILE_LABELS = {
    "hppc_validation": "HPPC",
    "dst_like_dynamic": "DST",
    "fuds_like_dynamic": "FUDS",
    "udds_like_mild": "UDDS",
    "constant_1c_discharge": "1C长放电",
    "mixed_charge_discharge": "充放电混合",
    "low_soc_high_current": "低SOC高倍率",
    "high_soc_charge": "高SOC充电",
}
SUITE_LABELS = {
    "fresh_main": "新鲜电池",
    "temperature_bias": "温度偏差",
    "sensor_bias": "传感器偏置",
    "aging_stress": "老化失配",
}


def run_stage18(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    write_figures: bool,
) -> dict[str, Any]:
    """Build Stage 18 tables and figures from Stage 17 full replay traces."""

    if run_set != "full":
        raise ValueError("Stage 18 currently supports only --run-set full.")
    paths = output_paths(config=config, repo_root=repo_root, run_set=run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    trace_dir = resolve_path(repo_root, config["input"]["stage17_replay_trace_dir"])
    stage17_summary_path = resolve_path(repo_root, config["input"]["stage17_summary_csv"])
    stage16_trace_dir = resolve_optional_path(
        repo_root,
        config["input"].get("stage16_ekf_trace_dir"),
    )
    stage16_summary_path = resolve_optional_path(
        repo_root,
        config["input"].get("stage16_summary_csv"),
    )
    if not trace_dir.exists():
        raise FileNotFoundError(f"Stage 17 replay traces not found: {trace_dir}. Run Stage 17 full first.")
    if not stage17_summary_path.exists():
        raise FileNotFoundError(f"Stage 17 summary not found: {stage17_summary_path}. Run Stage 17 full first.")
    if STAGE16_EKF_METHODS.intersection(ESTIMATOR_METHODS):
        if stage16_trace_dir is None or not stage16_trace_dir.exists():
            raise FileNotFoundError(
                "Stage 16 EKF traces are required for dynamic EKF methods. "
                "Run Stage 16 full without --no-trace first, or configure input.stage16_ekf_trace_dir."
            )

    trace_paths = sorted(trace_dir.glob("*.csv"))
    expected_cases = int(config.get("expected", {}).get("full_case_count", 0))
    if expected_cases and len(trace_paths) != expected_cases:
        raise ValueError(f"Expected {expected_cases} Stage 17 replay traces, found {len(trace_paths)} in {trace_dir}.")

    stage17_summary = pd.read_csv(stage17_summary_path)
    case_info = case_info_from_stage17_summary(stage17_summary)
    if stage16_summary_path is not None and stage16_summary_path.exists():
        case_info = enrich_case_info_from_stage16_summary(
            case_info=case_info,
            stage16_summary=pd.read_csv(stage16_summary_path),
        )
    rows = []
    trace_manifest = []
    merged_trace_dir = paths["data_dir"] / "merged_traces"
    merged_trace_dir.mkdir(parents=True, exist_ok=True)
    merged_trace_paths: dict[str, Path] = {}
    for trace_path in trace_paths:
        case_id = trace_path.stem
        frame = pd.read_csv(trace_path)
        stage16_trace_path = None
        if stage16_trace_dir is not None:
            stage16_trace_path = stage16_trace_dir / f"{case_id}.csv"
            frame = merge_stage16_ekf_trace(
                frame=frame,
                stage16_trace_path=stage16_trace_path,
                methods=sorted(STAGE16_EKF_METHODS.intersection(ESTIMATOR_METHODS)),
            )
        merged_trace_path = merged_trace_dir / trace_path.name
        frame.to_csv(merged_trace_path, index=False)
        merged_trace_paths[case_id] = merged_trace_path
        labels = case_info.get(case_id, infer_case_labels(case_id))
        trace_manifest.append(
            {
                "case_id": case_id,
                **labels,
                "stage17_trace_csv": relpath(trace_path, repo_root),
                "stage16_trace_csv": ""
                if stage16_trace_path is None
                else relpath(stage16_trace_path, repo_root),
                "merged_trace_csv": relpath(merged_trace_path, repo_root),
            }
        )
        for method in ESTIMATOR_METHODS:
            rows.append(metrics_for_method(case_id, labels, frame, method, config))

    summary = pd.DataFrame(rows)
    pairwise = compute_pairwise_advantage(summary)
    method_summary = summarize_methods(summary)
    suite_summary = summarize_by(summary, ["suite", "method", "display_name"])
    suite_profile_summary = summarize_by(summary, ["suite", "profile", "method", "display_name"])
    guarded_robustness_summary = build_guarded_robustness_summary(summary)
    advantage_summary = summarize_advantage(pairwise)
    conclusion = build_conclusion(method_summary, suite_summary, pairwise)
    selected_cases = select_representative_cases(
        pairwise=pairwise,
        trace_paths=merged_trace_paths,
        config=config,
    )

    write_tables(
        paths=paths,
        summary=summary,
        method_summary=method_summary,
        suite_summary=suite_summary,
        suite_profile_summary=suite_profile_summary,
        pairwise=pairwise,
        advantage_summary=advantage_summary,
        trace_manifest=pd.DataFrame(trace_manifest),
        selected_cases=pd.DataFrame(selected_cases),
        guarded_robustness_summary=guarded_robustness_summary,
    )
    guarded_robustness_report_path = write_guarded_robustness_report(
        report_dir=paths["report_dir"],
        summary=guarded_robustness_summary,
        repo_root=repo_root,
    )

    figure_paths: list[Path] = []
    if write_figures:
        figure_paths = write_figures_zh(
            paths=paths,
            summary=summary,
            method_summary=method_summary,
            pairwise=pairwise,
            selected_cases=selected_cases,
            trace_paths=merged_trace_paths,
            config=config,
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "18",
        "run_set": run_set,
        "case_count": int(summary["case_id"].nunique()),
        "row_count": int(len(summary)),
        "truth_display_name": display_name("truth", config),
        "method_summary": records(method_summary),
        "suite_summary": records(suite_summary),
        "advantage_summary": records(advantage_summary),
        "guarded_robustness_summary": records(guarded_robustness_summary),
        "conclusion": conclusion,
        "summary_csv": relpath(paths["report_dir"] / "summary.csv", repo_root),
        "pairwise_advantage_csv": relpath(paths["report_dir"] / "pairwise_advantage.csv", repo_root),
        "guarded_robustness_summary_csv": relpath(
            paths["report_dir"] / "guarded_dynamic_robustness_summary.csv",
            repo_root,
        ),
        "guarded_robustness_report": relpath(guarded_robustness_report_path, repo_root),
        "figures": [relpath(path, repo_root) for path in figure_paths],
    }
    (paths["report_dir"] / "summary.json").write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(payload=payload, report_dir=paths["report_dir"])
    return payload


def output_paths(config: dict[str, Any], repo_root: Path, run_set: str) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def resolve_path(repo_root: Path, path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else repo_root / path


def resolve_optional_path(repo_root: Path, path_text: str | Path | None) -> Path | None:
    if path_text is None or str(path_text) == "":
        return None
    return resolve_path(repo_root, path_text)


def merge_stage16_ekf_trace(
    *,
    frame: pd.DataFrame,
    stage16_trace_path: Path,
    methods: list[str],
) -> pd.DataFrame:
    """Copy selected Stage 16 EKF method columns into a Stage 17 replay trace."""

    if not methods:
        return frame
    if not stage16_trace_path.exists():
        raise FileNotFoundError(f"Missing Stage 16 EKF trace: {stage16_trace_path}")
    stage16 = pd.read_csv(stage16_trace_path)
    if len(stage16) != len(frame):
        raise ValueError(
            f"Trace length mismatch for {stage16_trace_path.name}: "
            f"Stage17={len(frame)}, Stage16={len(stage16)}"
        )
    if "time_s" in frame and "time_s" in stage16:
        if not np.allclose(
            frame["time_s"].to_numpy(dtype=float),
            stage16["time_s"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1.0e-9,
        ):
            raise ValueError(f"Trace time base mismatch: {stage16_trace_path.name}")
    columns_to_copy: list[str] = []
    for method in methods:
        prefix = f"{method}_"
        columns = [column for column in stage16.columns if column.startswith(prefix)]
        missing_required = [
            f"{method}_soc_hat",
            f"{method}_voltage_pred_v",
        ]
        missing_required = [column for column in missing_required if column not in columns]
        if missing_required:
            raise KeyError(
                f"Stage 16 trace {stage16_trace_path.name} is missing columns: "
                + ", ".join(missing_required)
            )
        columns_to_copy.extend(columns)
    if not columns_to_copy:
        return frame
    base = frame.drop(columns=[column for column in columns_to_copy if column in frame])
    return pd.concat(
        [
            base.reset_index(drop=True),
            stage16[columns_to_copy].reset_index(drop=True),
        ],
        axis=1,
    )


def case_info_from_stage17_summary(summary: pd.DataFrame) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if {"case_id", "suite", "profile"}.issubset(summary.columns):
        for _, row in summary.drop_duplicates("case_id").iterrows():
            result[str(row["case_id"])] = {
                "suite": str(row["suite"]),
                "profile": str(row["profile"]),
            }
    return result


def enrich_case_info_from_stage16_summary(
    *,
    case_info: dict[str, dict[str, Any]],
    stage16_summary: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Attach Stage 16 case metadata used for guarded robustness grouping."""

    optional_columns = [
        "suite",
        "profile",
        "truth_temperature_c",
        "truth_temperature_k",
        "initial_soc_error_requested",
    ]
    if "case_id" not in stage16_summary.columns:
        return case_info
    result = {case_id: values.copy() for case_id, values in case_info.items()}
    columns = ["case_id"] + [column for column in optional_columns if column in stage16_summary.columns]
    for _, row in stage16_summary[columns].drop_duplicates("case_id").iterrows():
        case_id = str(row["case_id"])
        values = result.setdefault(case_id, infer_case_labels(case_id))
        for column in optional_columns:
            if column in row and not pd.isna(row[column]):
                values[column] = row[column]
    return result


def infer_case_labels(case_id: str) -> dict[str, Any]:
    suite = "unknown"
    remainder = case_id
    for candidate in SUITE_ORDER:
        prefix = f"{candidate}_"
        if case_id.startswith(prefix):
            suite = candidate
            remainder = case_id[len(prefix) :]
            break
    profile = "unknown"
    for candidate in sorted(PROFILE_ORDER, key=len, reverse=True):
        if remainder == candidate or remainder.startswith(f"{candidate}_"):
            profile = candidate
            break
    return {"suite": suite, "profile": profile}


def metrics_for_method(
    case_id: str,
    labels: dict[str, Any],
    frame: pd.DataFrame,
    method: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    truth_cfg = config["truth"]
    true_soc = frame[str(truth_cfg["soc_column"])].to_numpy(dtype=float)
    truth_voltage = frame[str(truth_cfg["voltage_column"])].to_numpy(dtype=float)
    required = [f"{method}_soc_hat", f"{method}_voltage_pred_v"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise KeyError(f"Trace {case_id} is missing {method} columns: {', '.join(missing)}")
    soc_hat = frame[f"{method}_soc_hat"].to_numpy(dtype=float)
    voltage_pred = frame[f"{method}_voltage_pred_v"].to_numpy(dtype=float)
    soc_error = soc_hat - true_soc
    voltage_error = voltage_pred - truth_voltage
    runtime = frame.get(f"{method}_runtime_s", pd.Series([np.nan] * len(frame))).to_numpy(dtype=float)
    ekf_cov = finite_nanmax(frame.get(f"{method}_ekf_cov_trace", pd.Series([np.nan])).to_numpy(dtype=float))
    ekf_fallback_count = final_counter(frame, f"{method}_ekf_fallback_count")
    ekf_state_limit_count = final_counter(frame, f"{method}_ekf_state_limit_count")
    ekf_min_dynamic_gain = finite_nanmin(
        frame.get(f"{method}_ekf_dynamic_gain", pd.Series([np.nan])).to_numpy(dtype=float)
    )
    ekf_max_dynamic_gain = finite_nanmax(
        frame.get(f"{method}_ekf_dynamic_gain", pd.Series([np.nan])).to_numpy(dtype=float)
    )
    validation = config["validation"]
    warning_flags = {
        "soc_rmse_over_limit": bool(rmse(soc_error) > float(validation["soc_rmse_warn"])),
        "voltage_rmse_over_limit": bool(rmse(voltage_error) > float(validation["voltage_rmse_warn_v"])),
        "max_voltage_residual_over_limit": bool(finite_nanmax(np.abs(voltage_error)) > float(validation["max_abs_voltage_residual_warn_v"])),
        "soc_out_of_bounds": bool(np.any(soc_hat < 0.0) or np.any(soc_hat > 1.0)),
        "nonfinite_soc": bool(not np.all(np.isfinite(soc_hat))),
        "nonfinite_voltage": bool(not np.all(np.isfinite(voltage_pred))),
        "ekf_covariance_over_limit": bool(np.isfinite(ekf_cov) and ekf_cov > float(validation["ekf_max_cov_trace_warn"])),
        "ekf_fallback_count_over_limit": bool(
            ekf_fallback_count > int(validation.get("ekf_fallback_count_warn", 10**12))
        ),
    }
    return {
        "case_id": case_id,
        "suite": labels["suite"],
        "profile": labels["profile"],
        "truth_temperature_c": optional_label_float(labels.get("truth_temperature_c")),
        "initial_soc_error_requested": optional_label_float(
            labels.get("initial_soc_error_requested")
        ),
        "method": method,
        "display_name": display_name(method, config),
        "soc_rmse": rmse(soc_error),
        "soc_mae": finite_nanmean(np.abs(soc_error)),
        "final_abs_soc_error": float(abs(soc_error[-1])),
        "voltage_rmse_v": rmse(voltage_error),
        "voltage_mae_v": finite_nanmean(np.abs(voltage_error)),
        "max_abs_voltage_residual_v": finite_nanmax(np.abs(voltage_error)),
        "runtime_mean_us": finite_nanmean(runtime * 1.0e6),
        "runtime_median_us": finite_nanmedian(runtime * 1.0e6),
        "runtime_p95_us": finite_nanpercentile(runtime * 1.0e6, 95.0),
        "ekf_max_cov_trace": float(ekf_cov),
        "ekf_fallback_count": int(ekf_fallback_count),
        "ekf_state_limit_count": int(ekf_state_limit_count),
        "ekf_min_dynamic_gain": float(ekf_min_dynamic_gain),
        "ekf_max_dynamic_gain": float(ekf_max_dynamic_gain),
        "warning": bool(any(warning_flags.values())),
        "warning_flags_json": json.dumps(warning_flags, ensure_ascii=False),
    }


def compute_pairwise_advantage(summary: pd.DataFrame) -> pd.DataFrame:
    records = []
    for case_id, group in summary.groupby("case_id", sort=True):
        by_method = {str(row["method"]): row for _, row in group.iterrows()}
        if not set(ESTIMATOR_METHODS).issubset(by_method):
            continue
        spme = by_method["spme_dynamic_surrogate_ekf"]
        dlpv = by_method["thermal_voltage_observer"]
        records.append(
            {
                "case_id": case_id,
                "suite": str(spme["suite"]),
                "profile": str(spme["profile"]),
                "spme_soc_rmse": float(spme["soc_rmse"]),
                "dlpv_soc_rmse": float(dlpv["soc_rmse"]),
                "soc_rmse_advantage_3dlpv": float(spme["soc_rmse"] - dlpv["soc_rmse"]),
                "spme_voltage_rmse_v": float(spme["voltage_rmse_v"]),
                "dlpv_voltage_rmse_v": float(dlpv["voltage_rmse_v"]),
                "voltage_rmse_advantage_3dlpv_v": float(spme["voltage_rmse_v"] - dlpv["voltage_rmse_v"]),
                "spme_runtime_median_us": float(spme["runtime_median_us"]),
                "dlpv_runtime_median_us": float(dlpv["runtime_median_us"]),
                "runtime_median_advantage_3dlpv_us": float(spme["runtime_median_us"] - dlpv["runtime_median_us"]),
                "spme_warning": bool(spme["warning"]),
                "dlpv_warning": bool(dlpv["warning"]),
            }
        )
    return pd.DataFrame(records)


def summarize_methods(summary: pd.DataFrame) -> pd.DataFrame:
    result = summarize_by(summary, ["method", "display_name"])
    method_order = {method: index for index, method in enumerate(ESTIMATOR_METHODS)}
    return result.sort_values("method", key=lambda series: series.map(method_order)).reset_index(drop=True)


def summarize_by(summary: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    return (
        summary.groupby(columns, dropna=False)
        .agg(
            case_count=("case_id", "nunique"),
            warning_count=("warning", "sum"),
            median_soc_rmse=("soc_rmse", "median"),
            p90_soc_rmse=("soc_rmse", lambda values: values.quantile(0.9)),
            median_soc_mae=("soc_mae", "median"),
            median_final_abs_soc_error=("final_abs_soc_error", "median"),
            median_voltage_rmse_v=("voltage_rmse_v", "median"),
            p90_voltage_rmse_v=("voltage_rmse_v", lambda values: values.quantile(0.9)),
            median_voltage_mae_v=("voltage_mae_v", "median"),
            median_max_abs_voltage_residual_v=("max_abs_voltage_residual_v", "median"),
            median_runtime_us=("runtime_median_us", "median"),
            p95_runtime_us=("runtime_p95_us", lambda values: values.quantile(0.95)),
            max_ekf_fallback_count=("ekf_fallback_count", "max"),
            max_ekf_state_limit_count=("ekf_state_limit_count", "max"),
            min_ekf_dynamic_gain=("ekf_min_dynamic_gain", "min"),
            max_ekf_dynamic_gain=("ekf_max_dynamic_gain", "max"),
        )
        .reset_index()
    )


def summarize_advantage(pairwise: pd.DataFrame) -> pd.DataFrame:
    if pairwise.empty:
        return pd.DataFrame()
    return (
        pairwise.groupby(["suite", "profile"], dropna=False)
        .agg(
            case_count=("case_id", "nunique"),
            median_soc_rmse_advantage_3dlpv=("soc_rmse_advantage_3dlpv", "median"),
            median_voltage_rmse_advantage_3dlpv_v=("voltage_rmse_advantage_3dlpv_v", "median"),
            median_runtime_advantage_3dlpv_us=("runtime_median_advantage_3dlpv_us", "median"),
            soc_win_rate_3dlpv=("soc_rmse_advantage_3dlpv", lambda values: float(np.mean(np.asarray(values) > 0.0))),
            voltage_win_rate_3dlpv=("voltage_rmse_advantage_3dlpv_v", lambda values: float(np.mean(np.asarray(values) > 0.0))),
        )
        .reset_index()
    )


def build_guarded_robustness_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Summarize the recommended guarded EKF by operating-condition group."""

    if summary.empty:
        return pd.DataFrame()
    guarded = summary[summary["method"] == RECOMMENDED_MAINLINE_METHOD].copy()
    current = summary[summary["method"] == PRECISION_UPPER_BOUND_METHOD].copy()
    if guarded.empty:
        return pd.DataFrame()
    group_columns = [
        "suite",
        "profile",
        "truth_temperature_c",
        "initial_soc_error_requested",
    ]
    rows: list[dict[str, Any]] = []
    current_by_case = {
        str(row["case_id"]): row for _, row in current.iterrows()
    }
    for keys, group in guarded.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        current_soc_deltas = []
        current_voltage_deltas = []
        guarded_worse_soc_count = 0
        guarded_worse_voltage_count = 0
        for _, row in group.iterrows():
            current_row = current_by_case.get(str(row["case_id"]))
            if current_row is None:
                continue
            soc_delta = float(row["soc_rmse"]) - float(current_row["soc_rmse"])
            voltage_delta = float(row["voltage_rmse_v"]) - float(current_row["voltage_rmse_v"])
            current_soc_deltas.append(soc_delta)
            current_voltage_deltas.append(voltage_delta)
            guarded_worse_soc_count += int(soc_delta > 0.0)
            guarded_worse_voltage_count += int(voltage_delta > 0.0)
        rows.append(
            {
                "suite": keys[0],
                "profile": keys[1],
                "truth_temperature_c": keys[2],
                "initial_soc_error_requested": keys[3],
                "case_count": int(group["case_id"].nunique()),
                "warning_count": int(group["warning"].sum()),
                "median_soc_rmse": float(group["soc_rmse"].median()),
                "median_voltage_rmse_v": float(group["voltage_rmse_v"].median()),
                "max_ekf_fallback_count": int(group["ekf_fallback_count"].max()),
                "max_ekf_state_limit_count": int(group["ekf_state_limit_count"].max()),
                "min_ekf_dynamic_gain": finite_nanmin(
                    group["ekf_min_dynamic_gain"].to_numpy(dtype=float)
                ),
                "max_ekf_dynamic_gain": finite_nanmax(
                    group["ekf_max_dynamic_gain"].to_numpy(dtype=float)
                ),
                "median_soc_rmse_delta_vs_current": finite_nanmedian(
                    np.asarray(current_soc_deltas, dtype=float)
                ),
                "median_voltage_rmse_delta_vs_current_v": finite_nanmedian(
                    np.asarray(current_voltage_deltas, dtype=float)
                ),
                "guarded_worse_soc_case_count": int(guarded_worse_soc_count),
                "guarded_worse_voltage_case_count": int(guarded_worse_voltage_count),
            }
        )
    return pd.DataFrame(rows)


def build_conclusion(method_summary: pd.DataFrame, suite_summary: pd.DataFrame, pairwise: pd.DataFrame) -> dict[str, Any]:
    by_method = {str(row["method"]): row for _, row in method_summary.iterrows()}
    spme = by_method["spme_dynamic_surrogate_ekf"]
    dlpv = by_method["thermal_voltage_observer"]
    dynamic = by_method.get("thermal_voltage_ekf_dynamic_observer")
    guarded = by_method.get("thermal_voltage_ekf_dynamic_guarded_observer")
    aging = suite_summary[suite_summary["suite"] == "aging_stress"]
    aging_by_method = {str(row["method"]): row for _, row in aging.iterrows()}
    aging_spme = aging_by_method.get("spme_dynamic_surrogate_ekf")
    aging_dlpv = aging_by_method.get("thermal_voltage_observer")
    best_soc_method = str(
        method_summary.sort_values(["median_soc_rmse", "method"]).iloc[0]["method"]
    )
    best_voltage_method = str(
        method_summary.sort_values(["median_voltage_rmse_v", "method"]).iloc[0]["method"]
    )
    best_runtime_method = str(
        method_summary.sort_values(["median_runtime_us", "method"]).iloc[0]["method"]
    )
    soc_same_order = float(dlpv["median_soc_rmse"]) <= float(spme["median_soc_rmse"]) + 0.003
    voltage_better = float(dlpv["median_voltage_rmse_v"]) < float(spme["median_voltage_rmse_v"])
    runtime_better = float(dlpv["median_runtime_us"]) < float(spme["median_runtime_us"])
    aging_better = bool(
        aging_spme is not None
        and aging_dlpv is not None
        and float(aging_dlpv["median_soc_rmse"]) < float(aging_spme["median_soc_rmse"])
        and float(aging_dlpv["median_voltage_rmse_v"]) < float(aging_spme["median_voltage_rmse_v"])
    )
    return {
        "soc_same_order": bool(soc_same_order),
        "voltage_better": bool(voltage_better),
        "runtime_better": bool(runtime_better),
        "aging_stress_better": bool(aging_better),
        "median_soc_delta_3dlpv_minus_spme": float(dlpv["median_soc_rmse"] - spme["median_soc_rmse"]),
        "median_voltage_delta_3dlpv_minus_spme_v": float(dlpv["median_voltage_rmse_v"] - spme["median_voltage_rmse_v"]),
        "median_runtime_delta_3dlpv_minus_spme_us": float(dlpv["median_runtime_us"] - spme["median_runtime_us"]),
        "soc_win_rate_3dlpv": float(np.mean(pairwise["soc_rmse_advantage_3dlpv"] > 0.0)),
        "voltage_win_rate_3dlpv": float(np.mean(pairwise["voltage_rmse_advantage_3dlpv_v"] > 0.0)),
        "best_soc_method": best_soc_method,
        "best_voltage_method": best_voltage_method,
        "best_runtime_method": best_runtime_method,
        "recommended_mainline_method": RECOMMENDED_MAINLINE_METHOD,
        "precision_upper_bound_method": PRECISION_UPPER_BOUND_METHOD,
        "robustness_reason": "guarded dynamic EKF keeps max state clip at 0 while retaining most dynamic-gain accuracy gain",
        "dynamic_soc_delta_minus_spme": optional_delta(dynamic, spme, "median_soc_rmse"),
        "dynamic_voltage_delta_minus_3dlpv_v": optional_delta(
            dynamic,
            dlpv,
            "median_voltage_rmse_v",
        ),
        "dynamic_max_state_clip_count": optional_float(dynamic, "max_ekf_state_limit_count"),
        "guarded_soc_delta_minus_spme": optional_delta(guarded, spme, "median_soc_rmse"),
        "guarded_voltage_delta_minus_3dlpv_v": optional_delta(
            guarded,
            dlpv,
            "median_voltage_rmse_v",
        ),
        "guarded_max_state_clip_count": optional_float(guarded, "max_ekf_state_limit_count"),
    }


def write_tables(
    *,
    paths: dict[str, Path],
    summary: pd.DataFrame,
    method_summary: pd.DataFrame,
    suite_summary: pd.DataFrame,
    suite_profile_summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    advantage_summary: pd.DataFrame,
    trace_manifest: pd.DataFrame,
    selected_cases: pd.DataFrame,
    guarded_robustness_summary: pd.DataFrame,
) -> None:
    for directory in (paths["report_dir"], paths["data_dir"]):
        directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["report_dir"] / "summary.csv", index=False)
    method_summary.to_csv(paths["report_dir"] / "method_summary.csv", index=False)
    suite_summary.to_csv(paths["report_dir"] / "suite_summary.csv", index=False)
    suite_profile_summary.to_csv(paths["report_dir"] / "suite_profile_summary.csv", index=False)
    pairwise.to_csv(paths["report_dir"] / "pairwise_advantage.csv", index=False)
    advantage_summary.to_csv(paths["report_dir"] / "advantage_by_suite_profile.csv", index=False)
    guarded_robustness_summary.to_csv(
        paths["report_dir"] / "guarded_dynamic_robustness_summary.csv",
        index=False,
    )
    trace_manifest.to_csv(paths["data_dir"] / "trace_manifest.csv", index=False)
    selected_cases.to_csv(paths["data_dir"] / "representative_cases.csv", index=False)


def select_representative_cases(
    *,
    pairwise: pd.DataFrame,
    trace_paths: dict[str, Path],
    config: dict[str, Any],
) -> list[dict[str, str]]:
    selected = []
    reps = config.get("figures", {}).get("representative_cases", {})
    for category, spec in reps.items():
        suite = str(spec["suite"])
        profile = str(spec["profile"])
        candidates = pairwise[(pairwise["suite"] == suite) & (pairwise["profile"] == profile)].copy()
        if candidates.empty:
            continue
        combined = candidates["spme_soc_rmse"] + candidates["dlpv_soc_rmse"]
        target = float(combined.median())
        candidates["representative_distance"] = np.abs(combined - target)
        row = candidates.sort_values(["representative_distance", "case_id"]).iloc[0]
        case_id = str(row["case_id"])
        if case_id in trace_paths:
            selected.append(
                {
                    "category": category,
                    "title": str(spec.get("title", category)),
                    "case_id": case_id,
                    "suite": suite,
                    "profile": profile,
                }
            )
    return selected


def write_figures_zh(
    *,
    paths: dict[str, Path],
    summary: pd.DataFrame,
    method_summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    selected_cases: list[dict[str, str]],
    trace_paths: dict[str, Path],
    config: dict[str, Any],
) -> list[Path]:
    configure_chinese_matplotlib()
    figure_dir = paths["figure_dir"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(config.get("figures", {}).get("dpi", 180))
    figure_paths = [
        plot_error_boxplot(summary, "soc_rmse", "SOC RMSE", "SPMe+EKF_vs_3DLPV_SOC误差箱线图.png", figure_dir, dpi),
        plot_error_boxplot(summary, "voltage_rmse_v", "电压RMSE / V", "SPMe+EKF_vs_3DLPV_电压误差箱线图.png", figure_dir, dpi),
        plot_advantage_heatmap(pairwise, figure_dir, dpi),
        plot_runtime_comparison(method_summary, figure_dir, dpi),
        plot_conclusion_summary(method_summary, pairwise, config, figure_dir, dpi),
    ]
    for item in selected_cases:
        trace_path = trace_paths.get(item["case_id"])
        if trace_path is None:
            continue
        frame = pd.read_csv(trace_path)
        figure_paths.append(plot_time_domain_case(item, frame, config, figure_dir, dpi))
    return figure_paths


def plot_error_boxplot(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
    figure_dir: Path,
    dpi: int,
) -> Path:
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    data = []
    labels = []
    colors = []
    for method in ESTIMATOR_METHODS:
        rows = summary[summary["method"] == method]
        data.append(rows[metric].to_numpy(dtype=float))
        labels.append(str(rows["display_name"].iloc[0]))
        colors.append(METHOD_COLOURS[method])
    box = axis.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    axis.set_ylabel(ylabel)
    axis.set_title(filename.replace(".png", "").replace("_", " "))
    axis.grid(True, axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=8)
    fig.tight_layout()
    path = figure_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_advantage_heatmap(pairwise: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    grouped = (
        pairwise.groupby(["suite", "profile"], dropna=False)
        .agg(
            soc=("soc_rmse_advantage_3dlpv", "median"),
            voltage=("voltage_rmse_advantage_3dlpv_v", "median"),
        )
        .reset_index()
    )
    suites = [suite for suite in SUITE_ORDER if suite in set(grouped["suite"])]
    profiles = [profile for profile in PROFILE_ORDER if profile in set(grouped["profile"])]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), sharey=True)
    for axis, column, title, scale in (
        (axes[0], "soc", "SOC RMSE优势\n正值表示3DLPV更好", 1.0),
        (axes[1], "voltage", "电压RMSE优势 / mV\n正值表示3DLPV更好", 1000.0),
    ):
        matrix = np.full((len(suites), len(profiles)), np.nan, dtype=float)
        for i, suite in enumerate(suites):
            for j, profile in enumerate(profiles):
                values = grouped[(grouped["suite"] == suite) & (grouped["profile"] == profile)][column]
                if not values.empty:
                    matrix[i, j] = float(values.iloc[0]) * scale
        finite = matrix[np.isfinite(matrix)]
        norm: Normalize
        if finite.size and np.nanmin(finite) < 0.0 < np.nanmax(finite):
            limit = float(np.nanmax(np.abs(finite)))
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        else:
            norm = Normalize(vmin=float(np.nanmin(finite)) if finite.size else -1.0, vmax=float(np.nanmax(finite)) if finite.size else 1.0)
        image = axis.imshow(matrix, cmap="RdYlGn", norm=norm, aspect="auto")
        axis.set_title(title)
        axis.set_xticks(np.arange(len(profiles)))
        axis.set_xticklabels([PROFILE_LABELS.get(profile, profile) for profile in profiles], rotation=35, ha="right")
        axis.set_yticks(np.arange(len(suites)))
        axis.set_yticklabels([SUITE_LABELS.get(suite, suite) for suite in suites])
        for i in range(len(suites)):
            for j in range(len(profiles)):
                value = matrix[i, j]
                if np.isfinite(value):
                    axis.text(j, i, f"{value:.3g}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("SPMe+EKF_vs_3DLPV_分工况优势热力图", fontsize=13)
    fig.tight_layout()
    path = figure_dir / "SPMe+EKF_vs_3DLPV_分工况优势热力图.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_runtime_comparison(method_summary: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    labels = method_summary["display_name"].tolist()
    medians = method_summary["median_runtime_us"].to_numpy(dtype=float)
    p95 = method_summary["p95_runtime_us"].to_numpy(dtype=float)
    x = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    axis.bar(x - 0.18, medians, width=0.36, label="Median", color="#4c78a8")
    axis.bar(x + 0.18, p95, width=0.36, label="P95", color="#f58518")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=8)
    axis.set_ylabel("单步运行时间 / us")
    axis.set_title("SPMe+EKF_vs_3DLPV_运行时间对比")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "SPMe+EKF_vs_3DLPV_运行时间对比.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_conclusion_summary(
    method_summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    config: dict[str, Any],
    figure_dir: Path,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    methods = method_summary["method"].tolist()
    labels = method_summary["display_name"].tolist()
    colors = [METHOD_COLOURS[method] for method in methods]

    axes[0, 0].bar(labels, method_summary["median_soc_rmse"], color=colors)
    axes[0, 0].set_title("全工况SOC精度")
    axes[0, 0].set_ylabel("Median SOC RMSE")
    axes[0, 0].grid(True, axis="y", alpha=0.25)

    axes[0, 1].bar(labels, 1000.0 * method_summary["median_voltage_rmse_v"], color=colors)
    axes[0, 1].set_title("全工况电压精度")
    axes[0, 1].set_ylabel("Median 电压RMSE / mV")
    axes[0, 1].grid(True, axis="y", alpha=0.25)

    axes[1, 0].bar(labels, method_summary["median_runtime_us"], color=colors)
    axes[1, 0].set_title("板端计算负担")
    axes[1, 0].set_ylabel("Median 单步时间 / us")
    axes[1, 0].grid(True, axis="y", alpha=0.25)

    axes[1, 1].axis("off")
    soc_win = float(np.mean(pairwise["soc_rmse_advantage_3dlpv"] > 0.0))
    voltage_win = float(np.mean(pairwise["voltage_rmse_advantage_3dlpv_v"] > 0.0))
    best_soc = method_summary.sort_values(["median_soc_rmse", "method"]).iloc[0]
    guarded_rows = method_summary[
        method_summary["method"] == "thermal_voltage_ekf_dynamic_guarded_observer"
    ]
    guarded_clip = (
        float(guarded_rows["max_ekf_state_limit_count"].iloc[0])
        if not guarded_rows.empty
        else float("nan")
    )
    text = (
        f"{display_name('truth', config)}作为真值参考\n"
        f"3DLPV SOC胜率：{soc_win:.1%}\n"
        f"3DLPV 电压胜率：{voltage_win:.1%}\n"
        f"SOC最优：{best_soc['display_name']}\n"
        f"guarded max clip：{guarded_clip:.0f}\n"
        "结论：current看精度，guarded看稳健。"
    )
    axes[1, 1].text(0.02, 0.92, text, ha="left", va="top", fontsize=13, linespacing=1.6)
    for axis in axes.flat[:3]:
        axis.tick_params(axis="x", rotation=8)
    fig.suptitle("SPMe+EKF_vs_3DLPV_结论汇总图", fontsize=14)
    fig.tight_layout()
    path = figure_dir / "SPMe+EKF_vs_3DLPV_结论汇总图.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_time_domain_case(
    item: dict[str, str],
    trace: pd.DataFrame,
    config: dict[str, Any],
    figure_dir: Path,
    dpi: int,
) -> Path:
    truth_label = display_name("truth", config)
    time_min = trace["time_s"].to_numpy(dtype=float) / 60.0
    truth_soc = trace["true_soc"].to_numpy(dtype=float)
    truth_voltage = trace["noiseless_voltage_v"].to_numpy(dtype=float)
    fig, axes = plt.subplots(5, 1, figsize=(11.0, 12.0), sharex=True)
    fig.suptitle(f"三模型_典型时域仿真_{item['title']}\n{item['case_id']}", fontsize=12)

    axes[0].plot(time_min, trace["c_rate"], color="#222222", label="输入C-rate")
    axes[0].set_ylabel("C-rate")
    axes[0].legend(loc="best")

    axes[1].plot(time_min, trace["cell_temperature_k"] - 273.15, color="#111111", label="电芯温度")
    if "observer_temperature_k" in trace:
        axes[1].plot(time_min, trace["observer_temperature_k"] - 273.15, color="#777777", linestyle="--", label="观测温度")
    axes[1].set_ylabel("温度 / °C")
    axes[1].legend(loc="best")

    axes[2].plot(time_min, truth_voltage, color=METHOD_COLOURS["truth"], linewidth=2, label=f"{truth_label}电压")
    for method in ESTIMATOR_METHODS:
        axes[2].plot(
            time_min,
            trace[f"{method}_voltage_pred_v"],
            color=METHOD_COLOURS[method],
            label=f"{display_name(method, config)}预测电压",
            alpha=0.95,
        )
    axes[2].set_ylabel("电压 / V")
    axes[2].legend(loc="best", ncol=2)

    axes[3].plot(time_min, truth_soc, color=METHOD_COLOURS["truth"], linewidth=2, label=f"{truth_label} SOC")
    for method in ESTIMATOR_METHODS:
        axes[3].plot(
            time_min,
            trace[f"{method}_soc_hat"],
            color=METHOD_COLOURS[method],
            label=f"{display_name(method, config)} SOC",
            alpha=0.95,
        )
    axes[3].set_ylabel("SOC")
    axes[3].legend(loc="best", ncol=2)

    residual_axis = axes[4].twinx()
    for method in ESTIMATOR_METHODS:
        soc_error = trace[f"{method}_soc_hat"].to_numpy(dtype=float) - truth_soc
        voltage_error_mv = 1000.0 * (trace[f"{method}_voltage_pred_v"].to_numpy(dtype=float) - truth_voltage)
        axes[4].plot(time_min, soc_error, color=METHOD_COLOURS[method], label=f"{display_name(method, config)} SOC误差")
        residual_axis.plot(time_min, voltage_error_mv, color=METHOD_COLOURS[method], linestyle="--", alpha=0.65, label=f"{display_name(method, config)} 电压残差")
    axes[4].axhline(0.0, color="#888888", linewidth=0.8)
    residual_axis.axhline(0.0, color="#bbbbbb", linewidth=0.8, linestyle="--")
    axes[4].set_ylabel("SOC误差")
    residual_axis.set_ylabel("电压残差 / mV")
    axes[4].set_xlabel("时间 / min")
    handles1, labels1 = axes[4].get_legend_handles_labels()
    handles2, labels2 = residual_axis.get_legend_handles_labels()
    axes[4].legend(handles1 + handles2, labels1 + labels2, loc="best", ncol=2, fontsize=8)

    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    digest = hashlib.sha1(item["case_id"].encode("utf-8")).hexdigest()[:8]
    path = figure_dir / f"三模型_典型时域仿真_{item['category']}_{digest}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_guarded_robustness_report(
    *,
    report_dir: Path,
    summary: pd.DataFrame,
    repo_root: Path,
) -> Path:
    path = report_dir / "guarded_dynamic_robustness_report.md"
    csv_path = report_dir / "guarded_dynamic_robustness_summary.csv"
    lines = [
        "# Guarded Dynamic EKF Robustness Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Summary CSV: `{relpath(csv_path, repo_root)}`",
        f"- Recommended mainline: `{RECOMMENDED_MAINLINE_METHOD}`",
        f"- Precision upper-bound comparator: `{PRECISION_UPPER_BOUND_METHOD}`",
        "- `dynamic_gain` remains an empirical dynamic-polarization mismatch gain, not a resistance or SOH identifier.",
        "",
    ]
    if summary.empty:
        lines.append("_No guarded dynamic EKF rows were available._")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    overall = {
        "case_count": int(summary["case_count"].sum()),
        "group_count": int(len(summary)),
        "warning_count": int(summary["warning_count"].sum()),
        "max_ekf_fallback_count": int(summary["max_ekf_fallback_count"].max()),
        "max_ekf_state_limit_count": int(summary["max_ekf_state_limit_count"].max()),
        "min_ekf_dynamic_gain": finite_nanmin(summary["min_ekf_dynamic_gain"].to_numpy(dtype=float)),
        "max_ekf_dynamic_gain": finite_nanmax(summary["max_ekf_dynamic_gain"].to_numpy(dtype=float)),
        "median_soc_rmse": finite_nanmedian(summary["median_soc_rmse"].to_numpy(dtype=float)),
        "median_voltage_rmse_v": finite_nanmedian(summary["median_voltage_rmse_v"].to_numpy(dtype=float)),
    }
    suite_rollup = (
        summary.groupby("suite", dropna=False)
        .agg(
            case_count=("case_count", "sum"),
            warning_count=("warning_count", "sum"),
            median_soc_rmse=("median_soc_rmse", "median"),
            median_voltage_rmse_v=("median_voltage_rmse_v", "median"),
            max_ekf_fallback_count=("max_ekf_fallback_count", "max"),
            max_ekf_state_limit_count=("max_ekf_state_limit_count", "max"),
            min_ekf_dynamic_gain=("min_ekf_dynamic_gain", "min"),
            max_ekf_dynamic_gain=("max_ekf_dynamic_gain", "max"),
        )
        .reset_index()
    )
    tradeoff = summary.copy()
    tradeoff["max_positive_delta"] = tradeoff[
        [
            "median_soc_rmse_delta_vs_current",
            "median_voltage_rmse_delta_vs_current_v",
        ]
    ].max(axis=1)
    tradeoff = tradeoff.sort_values(
        ["max_positive_delta", "suite", "profile"],
        ascending=[False, True, True],
    ).head(12)

    lines.extend(
        [
            "## Overall",
            "",
            markdown_table([overall], list(overall.keys())),
            "",
            "## Suite Rollup",
            "",
            markdown_table(
                suite_rollup.to_dict("records"),
                [
                    "suite",
                    "case_count",
                    "warning_count",
                    "median_soc_rmse",
                    "median_voltage_rmse_v",
                    "max_ekf_fallback_count",
                    "max_ekf_state_limit_count",
                    "min_ekf_dynamic_gain",
                    "max_ekf_dynamic_gain",
                ],
            ),
            "",
            "## Largest Guarded-vs-Current Deltas",
            "",
            markdown_table(
                tradeoff.to_dict("records"),
                [
                    "suite",
                    "profile",
                    "truth_temperature_c",
                    "initial_soc_error_requested",
                    "case_count",
                    "median_soc_rmse_delta_vs_current",
                    "median_voltage_rmse_delta_vs_current_v",
                    "guarded_worse_soc_case_count",
                    "guarded_worse_voltage_case_count",
                ],
            ),
            "",
            "## Decision Note",
            "",
        ]
    )
    if int(overall["max_ekf_state_limit_count"]) == 0 and int(overall["max_ekf_fallback_count"]) == 0:
        lines.append(
            "- Guarded dynamic EKF is confirmed as the recommended mainline candidate: "
            "all grouped conditions keep state clip and EKF fallback at 0."
        )
    else:
        lines.append(
            "- Guarded dynamic EKF needs review before promotion because at least one "
            "group has state clipping or EKF fallback."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_markdown_report(payload: dict[str, Any], report_dir: Path) -> Path:
    path = report_dir / "stage18_three_model_comparison_report.md"
    conclusion = payload["conclusion"]
    lines = [
        "# Stage 18 Multi-Model Comparison",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        f"Case count: {payload['case_count']}",
        "",
        "## Method Summary",
        "",
        markdown_table(
            payload["method_summary"],
            [
                "display_name",
                "case_count",
                "warning_count",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "median_runtime_us",
                "p95_runtime_us",
                "max_ekf_fallback_count",
                "max_ekf_state_limit_count",
                "min_ekf_dynamic_gain",
                "max_ekf_dynamic_gain",
            ],
        ),
        "",
        "## Recommendation",
        "",
        f"- Recommended mainline: `{conclusion['recommended_mainline_method']}`.",
        f"- Precision upper bound / ablation: `{conclusion['precision_upper_bound_method']}`.",
        f"- Robustness reason: {conclusion['robustness_reason']}.",
        "- Original `thermal_voltage_observer` remains the lightweight runtime baseline.",
        "- `spme_dynamic_surrogate_ekf` remains the strong SOC/warning baseline.",
        "- `dynamic_gain` is an empirical dynamic-polarization mismatch gain, not a resistance or SOH identifier.",
        f"- Guarded robustness report: `{payload['guarded_robustness_report']}`.",
        "",
        "## Conclusion Checks",
        "",
        markdown_table([payload["conclusion"]], list(payload["conclusion"].keys())),
        "",
        "## Figures",
        "",
    ]
    for figure in payload["figures"]:
        lines.append(f"- `{figure}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def markdown_table(records_in: list[dict[str, Any]], columns: list[str]) -> str:
    if not records_in:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for record in records_in:
        lines.append("| " + " | ".join(format_cell(record.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def format_cell(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def display_name(method: str, config: dict[str, Any]) -> str:
    if method == "truth":
        return str(config.get("truth", {}).get("display_name", DEFAULT_DISPLAY_NAMES[method]))
    return str(config.get("methods", {}).get(method, {}).get("display_name", DEFAULT_DISPLAY_NAMES[method]))


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json_sanitize(frame.to_dict(orient="records"))


def configure_chinese_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def rmse(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def finite_nanmean(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def finite_nanmedian(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def finite_nanpercentile(values: Any, percentile: float) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.percentile(finite, percentile))


def finite_nanmax(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.max(finite))


def finite_nanmin(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.min(finite))


def final_counter(frame: pd.DataFrame, column: str) -> int:
    if column not in frame:
        return 0
    values = np.asarray(frame[column], dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0
    return int(finite[-1])


def optional_float(row: pd.Series | None, column: str) -> float:
    if row is None or column not in row:
        return float("nan")
    return float(row[column])


def optional_label_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def optional_delta(left: pd.Series | None, right: pd.Series | None, column: str) -> float:
    if left is None or right is None or column not in left or column not in right:
        return float("nan")
    return float(left[column] - right[column])


def relpath(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root)).replace(os.sep, "/")
    except ValueError:
        return str(path)


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [json_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value
