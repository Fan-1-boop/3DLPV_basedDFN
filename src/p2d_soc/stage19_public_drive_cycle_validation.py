"""Stage 19 public drive-cycle structural validation.

This stage imports public battery drive-cycle CSV files into a common trace
schema and replays the current SOC-estimator candidates.  It is intentionally a
structural validation stage: the TU Berlin cells are LG M50LT cells, while the
existing LPV/SPMe models are still Chen2020-based and not re-identified here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from p2d_soc.soc_estimator import (
    LPVSOCObserverConfig,
    ThermalLPVSOCObserver,
)
from p2d_soc.stage12c_wide_soc_benchmark import (
    apply_online_settings,
    records_to_trace,
    thermal_lpv_ekf_config_for_method,
)
from p2d_soc.stage17_spme_dynamic_surrogate_ekf import (
    SPMeDynamicSurrogateEKF,
    load_spme_surrogate_model,
)
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.thermal_lpv_ekf import (
    ThermalLPVEKFConfig,
    ThermalLPVEKFSOCObserver,
)
from p2d_soc.time_domain_validation import coulomb_count_soc


RECOMMENDED_MAINLINE_METHOD = "thermal_voltage_ekf_dynamic_guarded_observer"
PRECISION_UPPER_BOUND_METHOD = "thermal_voltage_ekf_dynamic_observer"

METHOD_LABELS = {
    "coulomb_integral_baseline": "Coulomb counting",
    "thermal_voltage_observer": "3DLPV voltage observer",
    "thermal_voltage_ekf_dynamic_guarded_observer": "3DLPV guarded dynamic EKF",
    "thermal_voltage_ekf_dynamic_observer": "3DLPV dynamic EKF",
    "spme_dynamic_surrogate_ekf": "SPMe surrogate EKF",
}
METHOD_COLOURS = {
    "coulomb_integral_baseline": "#666666",
    "thermal_voltage_observer": "#2c6fbb",
    "thermal_voltage_ekf_dynamic_guarded_observer": "#6f4a1e",
    "thermal_voltage_ekf_dynamic_observer": "#b45f06",
    "spme_dynamic_surrogate_ekf": "#7b5fb2",
}
SUMMARY_COLUMNS = [
    "case_id",
    "method",
    "method_label",
    "success",
    "source_file",
    "trace_csv",
    "cycle_id",
    "cell_id",
    "ambient_temperature_c",
    "temperature_source",
    "current_sign_applied",
    "final_soc_error",
    "final_abs_soc_error",
    "soc_rmse",
    "mean_abs_soc_error",
    "voltage_rmse_v",
    "max_abs_voltage_residual_v",
    "mean_abs_voltage_residual_v",
    "lpv_clip_count",
    "temperature_clip_count",
    "ekf_fallback_count",
    "ekf_state_limit_count",
    "ekf_min_dynamic_gain",
    "ekf_max_dynamic_gain",
    "runtime_mean_us",
    "runtime_p95_us",
    "warning",
    "warning_flags_json",
    "error_type",
    "error_message",
]
METHOD_SUMMARY_COLUMNS = [
    "method",
    "method_label",
    "case_count",
    "warning_count",
    "median_soc_rmse",
    "median_voltage_rmse_v",
    "median_runtime_mean_us",
    "max_ekf_fallback_count",
    "max_ekf_state_limit_count",
    "min_ekf_dynamic_gain",
    "max_ekf_dynamic_gain",
]
SCHEMA_COLUMNS = [
    "case_id",
    "source_file",
    "row_count",
    "time_start_s",
    "time_end_s",
    "current_min_a",
    "current_max_a",
    "voltage_min_v",
    "voltage_max_v",
    "temperature_min_k",
    "temperature_max_k",
    "reference_soc_min",
    "reference_soc_max",
    "cycle_id",
    "cell_id",
    "ambient_temperature_c",
    "temperature_source",
    "current_sign_applied",
]


@dataclass(frozen=True)
class PublicTrace:
    """One imported public drive-cycle trace."""

    case_id: str
    frame: pd.DataFrame
    metadata: dict[str, Any]


def run_stage19(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    write_figures: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    """Run Stage 19 public-data structural validation."""

    paths = output_paths(config=config, repo_root=repo_root, run_set=run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    stage7_config = read_yaml(resolve_path(repo_root, config["reference"]["stage7_config"]))
    stage12c_config = read_yaml(resolve_path(repo_root, config["reference"]["stage12c_config"]))
    stage16_config = read_yaml(resolve_path(repo_root, config["reference"]["stage16_config"]))
    stage17_config = read_yaml(resolve_path(repo_root, config["reference"]["stage17_config"]))
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])

    discovered = discover_public_csvs(config=config, repo_root=repo_root)
    selected_paths = select_public_csvs(
        discovered=discovered,
        config=config,
        repo_root=repo_root,
        run_set=run_set,
    )

    rows: list[dict[str, Any]] = []
    traces: dict[str, pd.DataFrame] = {}
    schema_rows: list[dict[str, Any]] = []
    for source_path in selected_paths:
        try:
            public_trace = load_public_trace(
                source_path=source_path,
                config=config,
                repo_root=repo_root,
                run_set=run_set,
            )
            schema_rows.append(schema_record(public_trace))
            validation_errors = validate_public_trace(public_trace, config)
            if validation_errors:
                raise ValueError("; ".join(validation_errors))
            replayed = replay_public_trace(
                public_trace=public_trace,
                config=config,
                stage7_config=stage7_config,
                stage12c_config=stage12c_config,
                stage16_config=stage16_config,
                stage17_config=stage17_config,
                observer_config=observer_config,
                repo_root=repo_root,
            )
            trace_path = paths["data_dir"] / f"{public_trace.case_id}.csv"
            replayed.to_csv(trace_path, index=False)
            traces[public_trace.case_id] = replayed
            for method in config["methods"]:
                rows.append(
                    metrics_for_method(
                        public_trace=public_trace,
                        frame=replayed,
                        method=str(method),
                        config=config,
                        trace_path=trace_path,
                        repo_root=repo_root,
                    )
                )
        except Exception as exc:
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": case_id_from_path(source_path),
                    "source_file": relpath(source_path, repo_root),
                    "method": "all",
                    "success": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    payload = write_reports(
        rows=rows,
        traces=traces,
        discovered=discovered,
        schema_rows=schema_rows,
        config=config,
        repo_root=repo_root,
        paths=paths,
        run_set=run_set,
        write_figures=write_figures,
    )
    return payload


def output_paths(config: dict[str, Any], repo_root: Path, run_set: str) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def discover_public_csvs(*, config: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    root = resolve_path(repo_root, config["input"]["public_data_root"])
    pattern = str(config["input"].get("file_glob", "**/*.csv"))
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return [
            {
                "source_file": relpath(root, repo_root),
                "exists": False,
                "is_csv": False,
                "ambient_temperature_c": float("nan"),
                "cell_id": "unknown",
                "cycle_id": "unknown",
            }
        ]
    for path in sorted(root.glob(pattern)):
        if not path.is_file():
            continue
        rows.append(
            {
                "source_file": relpath(path, repo_root),
                "exists": True,
                "is_csv": path.suffix.lower() == ".csv",
                "ambient_temperature_c": infer_ambient_temperature_c(path),
                "cell_id": infer_cell_id(path),
                "cycle_id": infer_cycle_id(path),
                "size_bytes": int(path.stat().st_size),
            }
        )
    return rows


def select_public_csvs(
    *,
    discovered: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
) -> list[Path]:
    rows = [row for row in discovered if bool(row.get("exists")) and bool(row.get("is_csv"))]
    if not rows:
        return []
    selection = config["run_sets"][run_set]
    preferred_temps = selection.get("preferred_ambient_temperature_c")
    if preferred_temps:
        temp_set = {float(value) for value in preferred_temps}
        temp_rows = [
            row
            for row in rows
            if np.isfinite(float(row.get("ambient_temperature_c", np.nan)))
            and float(row["ambient_temperature_c"]) in temp_set
        ]
        if temp_rows:
            rows = temp_rows
    keywords = [str(item).lower() for item in selection.get("preferred_cycle_keywords", [])]
    if keywords:
        rows = sorted(
            rows,
            key=lambda row: (
                not any(keyword in str(row.get("cycle_id", "")).lower() for keyword in keywords),
                str(row.get("source_file", "")),
            ),
        )
    max_cases = selection.get("max_cases")
    if max_cases is not None:
        rows = rows[: int(max_cases)]
    return [
        resolve_path(repo_root, row["source_file"])
        if not Path(str(row["source_file"])).is_absolute()
        else Path(str(row["source_file"]))
        for row in rows
    ]


def load_public_trace(*, source_path: Path, config: dict[str, Any], repo_root: Path, run_set: str) -> PublicTrace:
    raw = pd.read_csv(source_path, sep=None, engine="python")
    column_map = infer_column_map(raw.columns)
    required = ["time_s", "voltage_v", "current_a", "reference_soc"]
    missing = [name for name in required if name not in column_map]
    if missing:
        raise KeyError(f"Missing required public-data columns: {', '.join(missing)}")

    time_s = np.asarray(raw[column_map["time_s"]], dtype=float)
    voltage_v = np.asarray(raw[column_map["voltage_v"]], dtype=float)
    source_current_a = np.asarray(raw[column_map["current_a"]], dtype=float)
    reference_soc = normalise_soc(np.asarray(raw[column_map["reference_soc"]], dtype=float))
    ambient_c = infer_ambient_temperature_c(source_path)
    if "temperature_k" in column_map:
        temperature_raw = np.asarray(raw[column_map["temperature_k"]], dtype=float)
        temperature_k = normalise_temperature_k(temperature_raw)
        temperature_source = "cell_or_surface"
    elif np.isfinite(ambient_c):
        temperature_k = np.full_like(time_s, ambient_c + 273.15, dtype=float)
        temperature_source = "ambient"
    else:
        temperature_k = np.full_like(time_s, 298.15, dtype=float)
        temperature_source = "default_298p15"

    current_a, sign_metadata = normalize_current_sign(
        current_a=source_current_a,
        reference_soc=reference_soc,
        config=config,
    )
    frame = pd.DataFrame(
        {
            "time_s": time_s,
            "current_a": current_a,
            "voltage_v": voltage_v,
            "temperature_k": temperature_k,
            "reference_soc": reference_soc,
        }
    )
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    frame = resample_public_frame(frame, config=config, run_set=run_set)
    metadata = {
        "source_file": relpath(source_path, repo_root),
        "source_columns": {key: value for key, value in column_map.items()},
        "current_sign_metadata": sign_metadata,
        "temperature_source": temperature_source,
        "cell_id": infer_cell_id(source_path),
        "cycle_id": infer_cycle_id(source_path),
        "ambient_temperature_c": ambient_c,
    }
    frame["cycle_id"] = metadata["cycle_id"]
    frame["cell_id"] = metadata["cell_id"]
    frame["ambient_temperature_c"] = metadata["ambient_temperature_c"]
    frame["source_file"] = metadata["source_file"]
    return PublicTrace(
        case_id=case_id_from_metadata(metadata),
        frame=frame,
        metadata=metadata,
    )


def resample_public_frame(frame: pd.DataFrame, *, config: dict[str, Any], run_set: str) -> pd.DataFrame:
    run_set_config = config.get("run_sets", {}).get(run_set, {})
    dt_s = run_set_config.get("resample_dt_s", config.get("dataset", {}).get("resample_dt_s"))
    if dt_s is None:
        return frame.reset_index(drop=True)
    dt = float(dt_s)
    if dt <= 0.0 or frame.empty:
        return frame.reset_index(drop=True)
    time_s = frame["time_s"].to_numpy(dtype=float)
    keep = np.zeros(len(frame), dtype=bool)
    next_time = float(time_s[0])
    for index, value in enumerate(time_s):
        if index == 0 or index == len(frame) - 1 or value + 1.0e-12 >= next_time:
            keep[index] = True
            while next_time <= value + 1.0e-12:
                next_time += dt
    return frame.loc[keep].reset_index(drop=True)


def infer_column_map(columns: pd.Index) -> dict[str, str]:
    candidates = {
        "time_s": ("time", "times", "timeelapsed", "testtime", "testtimes"),
        "voltage_v": ("voltage", "voltagev", "cellvoltage", "u", "uv"),
        "current_a": ("current", "currenta", "i", "ia"),
        "temperature_k": ("temperature", "temperaturec", "celltemperature", "surfacetemperature", "temp", "tempc"),
        "reference_soc": ("soc", "referencesoc", "statesofcharge", "stateofcharge"),
    }
    normalised = {normalise_name(column): str(column) for column in columns}
    result: dict[str, str] = {}
    for target, names in candidates.items():
        for name in names:
            if name in normalised:
                result[target] = normalised[name]
                break
        if target not in result:
            for norm_name, original in normalised.items():
                if any(name in norm_name for name in names):
                    result[target] = original
                    break
    return result


def replay_public_trace(
    *,
    public_trace: PublicTrace,
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    stage16_config: dict[str, Any],
    stage17_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    repo_root: Path,
) -> pd.DataFrame:
    frame = public_trace.frame.copy()
    time_s = frame["time_s"].to_numpy(dtype=float)
    current_a = frame["current_a"].to_numpy(dtype=float)
    voltage_v = frame["voltage_v"].to_numpy(dtype=float)
    temperature_k = frame["temperature_k"].to_numpy(dtype=float)
    reference_soc = frame["reference_soc"].to_numpy(dtype=float)
    initial_soc = float(reference_soc[0])
    public_capacity_ah = float(config["dataset"]["nominal_capacity_ah"])
    frame["open_loop_soc"] = np.clip(
        coulomb_count_soc(
            time_s=time_s,
            current_a=current_a,
            initial_soc=initial_soc,
            nominal_capacity_ah=public_capacity_ah,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )

    methods = {str(method) for method in config["methods"]}
    if "thermal_voltage_observer" in methods:
        model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
        apply_online_settings(model, stage7_config, stage12c_config)
        trace = run_temperature_observer(
            observer=ThermalLPVSOCObserver(thermal_lpv_model=model, config=observer_config),
            time_s=time_s,
            current_a=current_a,
            measured_voltage_v=voltage_v,
            temperature_k=temperature_k,
            initial_soc=initial_soc,
        )
        frame = append_trace_columns(frame, "thermal_voltage_observer", trace)

    for method in (
        "thermal_voltage_ekf_dynamic_guarded_observer",
        "thermal_voltage_ekf_dynamic_observer",
    ):
        if method not in methods:
            continue
        model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
        apply_online_settings(model, stage7_config, stage12c_config)
        trace = run_temperature_observer(
            observer=ThermalLPVEKFSOCObserver(
                thermal_lpv_model=model,
                observer_config=observer_config,
                ekf_config=ThermalLPVEKFConfig.from_dict(
                    thermal_lpv_ekf_config_for_method(stage16_config, method)
                ),
            ),
            time_s=time_s,
            current_a=current_a,
            measured_voltage_v=voltage_v,
            temperature_k=temperature_k,
            initial_soc=initial_soc,
        )
        frame = append_trace_columns(frame, method, trace)

    if "spme_dynamic_surrogate_ekf" in methods:
        model_dir = resolve_path(repo_root, config["input"]["spme_surrogate_model_dir"])
        spme_model = load_spme_surrogate_model(model_dir)
        observer = SPMeDynamicSurrogateEKF(spme_model, stage17_config)
        trace = run_temperature_observer(
            observer=observer,
            time_s=time_s,
            current_a=current_a,
            measured_voltage_v=voltage_v,
            temperature_k=temperature_k,
            initial_soc=initial_soc,
        )
        frame = append_trace_columns(frame, "spme_dynamic_surrogate_ekf", trace)
    return frame


def run_temperature_observer(
    *,
    observer: Any,
    time_s: np.ndarray,
    current_a: np.ndarray,
    measured_voltage_v: np.ndarray,
    temperature_k: np.ndarray,
    initial_soc: float,
) -> dict[str, np.ndarray]:
    observer.reset(
        initial_soc=initial_soc,
        initial_current_a=float(current_a[0]),
        initial_temperature_k=float(temperature_k[0]),
    )
    records: list[dict[str, Any]] = []
    for index, current in enumerate(current_a):
        dt_s = 0.0 if index == 0 else float(time_s[index] - time_s[index - 1])
        start = perf_counter()
        record = observer.step(
            current_a=float(current),
            measured_voltage_v=float(measured_voltage_v[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=dt_s,
        )
        record["runtime_s"] = float(perf_counter() - start)
        records.append(record)
    return records_to_trace(records)


def append_trace_columns(frame: pd.DataFrame, method: str, trace: dict[str, np.ndarray]) -> pd.DataFrame:
    additions = pd.DataFrame(
        {f"{method}_{key}": values for key, values in trace.items()},
        index=frame.index,
    )
    return pd.concat([frame, additions], axis=1)


def metrics_for_method(
    *,
    public_trace: PublicTrace,
    frame: pd.DataFrame,
    method: str,
    config: dict[str, Any],
    trace_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    true_soc = frame["reference_soc"].to_numpy(dtype=float)
    if method == "coulomb_integral_baseline":
        soc_hat = frame["open_loop_soc"].to_numpy(dtype=float)
        voltage_residual = np.full_like(soc_hat, np.nan)
        runtime = np.zeros_like(soc_hat)
        voltage_available = False
        fallback_count = 0
        state_clip_count = 0
        dynamic_gain = np.asarray([np.nan])
        lpv_clip = 0
        temperature_clip = 0
    else:
        prefix = f"{method}_"
        soc_hat = frame[f"{prefix}soc_hat"].to_numpy(dtype=float)
        if f"{prefix}voltage_residual_v" in frame:
            voltage_residual = frame[f"{prefix}voltage_residual_v"].to_numpy(dtype=float)
        else:
            voltage_residual = frame["voltage_v"].to_numpy(dtype=float) - frame[f"{prefix}voltage_pred_v"].to_numpy(dtype=float)
        runtime = frame.get(f"{prefix}runtime_s", pd.Series([np.nan] * len(frame))).to_numpy(dtype=float)
        voltage_available = True
        fallback_count = final_counter(frame, f"{prefix}ekf_fallback_count")
        state_clip_count = final_counter(frame, f"{prefix}ekf_state_limit_count")
        dynamic_gain = frame.get(f"{prefix}ekf_dynamic_gain", pd.Series([np.nan])).to_numpy(dtype=float)
        lpv_clip = final_counter(frame, f"{prefix}lpv_clip_count")
        temperature_clip = final_counter(frame, f"{prefix}temperature_clip_count")
    soc_error = soc_hat - true_soc
    voltage_rmse = rmse(voltage_residual) if voltage_available else float("nan")
    max_voltage_residual = finite_nanmax(np.abs(voltage_residual)) if voltage_available else float("nan")
    validation = config["validation"]
    warning_flags = {
        "voltage_rmse_over_limit": bool(voltage_available and voltage_rmse > float(validation["voltage_rmse_warn_v"])),
        "max_voltage_residual_over_limit": bool(voltage_available and max_voltage_residual > float(validation["max_abs_voltage_residual_warn_v"])),
        "soc_rmse_over_limit": bool(rmse(soc_error) > float(validation["soc_rmse_warn"])),
        "soc_out_of_bounds": bool(np.any(soc_hat < 0.0) or np.any(soc_hat > 1.0)),
        "nonfinite_soc": bool(not np.all(np.isfinite(soc_hat))),
        "nonfinite_voltage_residual": bool(voltage_available and not np.all(np.isfinite(voltage_residual))),
        "ekf_fallback_count_over_limit": bool(fallback_count > int(validation.get("ekf_fallback_count_warn", 10**9))),
    }
    return {
        "case_id": public_trace.case_id,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "success": True,
        "source_file": public_trace.metadata["source_file"],
        "trace_csv": relpath(trace_path, repo_root),
        "cycle_id": public_trace.metadata["cycle_id"],
        "cell_id": public_trace.metadata["cell_id"],
        "ambient_temperature_c": public_trace.metadata["ambient_temperature_c"],
        "temperature_source": public_trace.metadata["temperature_source"],
        "current_sign_applied": public_trace.metadata["current_sign_metadata"]["applied_multiplier"],
        "final_soc_error": float(soc_error[-1]),
        "final_abs_soc_error": float(abs(soc_error[-1])),
        "soc_rmse": rmse(soc_error),
        "mean_abs_soc_error": finite_nanmean(np.abs(soc_error)),
        "voltage_rmse_v": float(voltage_rmse),
        "max_abs_voltage_residual_v": float(max_voltage_residual),
        "mean_abs_voltage_residual_v": finite_nanmean(np.abs(voltage_residual)) if voltage_available else float("nan"),
        "lpv_clip_count": int(lpv_clip),
        "temperature_clip_count": int(temperature_clip),
        "ekf_fallback_count": int(fallback_count),
        "ekf_state_limit_count": int(state_clip_count),
        "ekf_min_dynamic_gain": finite_nanmin(dynamic_gain),
        "ekf_max_dynamic_gain": finite_nanmax(dynamic_gain),
        "runtime_mean_us": finite_nanmean(runtime * 1.0e6),
        "runtime_p95_us": finite_nanpercentile(runtime * 1.0e6, 95.0),
        "warning": bool(any(warning_flags.values())),
        "warning_flags_json": json.dumps(warning_flags, ensure_ascii=False),
    }


def write_reports(
    *,
    rows: list[dict[str, Any]],
    traces: dict[str, pd.DataFrame],
    discovered: list[dict[str, Any]],
    schema_rows: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
    paths: dict[str, Path],
    run_set: str,
    write_figures: bool,
) -> dict[str, Any]:
    report_dir = paths["report_dir"]
    rows_frame = pd.DataFrame(rows)
    discovery_frame = pd.DataFrame(discovered)
    schema_frame = pd.DataFrame(schema_rows)
    if rows_frame.empty:
        rows_frame = pd.DataFrame(columns=SUMMARY_COLUMNS)
    if schema_frame.empty:
        schema_frame = pd.DataFrame(columns=SCHEMA_COLUMNS)
    summary_csv = report_dir / "summary.csv"
    method_summary_csv = report_dir / "method_summary.csv"
    discovery_csv = report_dir / "schema_discovery.csv"
    imported_schema_csv = report_dir / "imported_trace_schema.csv"
    rows_frame.to_csv(summary_csv, index=False)
    discovery_frame.to_csv(discovery_csv, index=False)
    schema_frame.to_csv(imported_schema_csv, index=False)
    successful = rows_frame[(rows_frame.get("success") == True) & (rows_frame.get("method") != "all")] if not rows_frame.empty else pd.DataFrame()
    method_summary = build_method_summary(successful, config)
    if method_summary.empty:
        method_summary = pd.DataFrame(columns=METHOD_SUMMARY_COLUMNS)
    method_summary.to_csv(method_summary_csv, index=False)
    figure_paths = write_stage19_figures(
        rows=successful,
        traces=traces,
        config=config,
        figure_dir=paths["figure_dir"],
    ) if write_figures and not successful.empty else []
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "19",
        "run_set": run_set,
        "dataset": config["dataset"],
        "case_count": int(successful["case_id"].nunique()) if not successful.empty else 0,
        "row_count": int(len(rows_frame)),
        "discovered_csv_count": int(discovery_frame["is_csv"].sum()) if "is_csv" in discovery_frame else 0,
        "selected_case_count": int(len(schema_frame)),
        "method_summary": records(method_summary),
        "summary_csv": relpath(summary_csv, repo_root),
        "method_summary_csv": relpath(method_summary_csv, repo_root),
        "schema_discovery_csv": relpath(discovery_csv, repo_root),
        "imported_trace_schema_csv": relpath(imported_schema_csv, repo_root),
        "figures": [relpath(path, repo_root) for path in figure_paths],
        "validation_scope_note": "public structural validation only; no Chen2020-to-M50LT recalibration is claimed",
    }
    summary_json = report_dir / "summary.json"
    summary_json.write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(payload=payload, report_dir=report_dir)
    return payload


def build_method_summary(successful: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if successful.empty:
        return pd.DataFrame()
    rows = []
    for method in config["methods"]:
        group = successful[successful["method"] == method]
        if group.empty:
            continue
        rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "case_count": int(group["case_id"].nunique()),
                "warning_count": int(group["warning"].sum()),
                "median_soc_rmse": float(group["soc_rmse"].median()),
                "median_voltage_rmse_v": float(group["voltage_rmse_v"].median()),
                "median_runtime_mean_us": float(group["runtime_mean_us"].median()),
                "max_ekf_fallback_count": int(group["ekf_fallback_count"].max()),
                "max_ekf_state_limit_count": int(group["ekf_state_limit_count"].max()),
                "min_ekf_dynamic_gain": finite_nanmin(group["ekf_min_dynamic_gain"].to_numpy(dtype=float)),
                "max_ekf_dynamic_gain": finite_nanmax(group["ekf_max_dynamic_gain"].to_numpy(dtype=float)),
            }
        )
    return pd.DataFrame(rows)


def write_markdown_report(payload: dict[str, Any], report_dir: Path) -> Path:
    path = report_dir / "public_data_validation_report.md"
    lines = [
        "# Stage 19 Public Drive-Cycle Structural Validation",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Scope",
        "",
        f"- Dataset: {payload['dataset']['name']}",
        f"- Source: {payload['dataset']['url']}",
        f"- Cell type: {payload['dataset']['cell_type']}",
        f"- Validation note: {payload['validation_scope_note']}.",
        "- This report does not claim no-calibration cross-cell precision.",
        "",
        "## Inputs",
        "",
        f"- Discovered CSV count: {payload['discovered_csv_count']}",
        f"- Imported case count: {payload['case_count']}",
        f"- Schema discovery CSV: `{payload['schema_discovery_csv']}`",
        f"- Imported schema CSV: `{payload['imported_trace_schema_csv']}`",
        "",
        "## Method Summary",
        "",
        markdown_table(
            payload["method_summary"],
            [
                "method",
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
        "## Interpretation Notes",
        "",
        "- `coulomb_integral_baseline` can be very close to public `reference_soc` because the dataset reference SOC is coulomb-counting based; this is not a cross-cell model-prediction claim.",
        "- Dynamic EKF state-limit counts on public data are treated as cross-cell dynamic-polarization mismatch diagnostics, not as a rejection of the Stage 18 simulation mainline.",
        "- The guarded dynamic EKF recommendation remains simulation-mainline guidance until Chen2020-to-LG M50LT recalibration or a dedicated public-data tuning pass is performed.",
        "",
        "## Recommendation Policy",
        "",
        f"- Recommended mainline remains `{RECOMMENDED_MAINLINE_METHOD}`.",
        f"- `{PRECISION_UPPER_BOUND_METHOD}` remains the precision upper-bound / ablation comparator.",
        "- Public-data regressions are interpreted as cross-cell/model mismatch unless a loader or runtime failure is shown.",
        "",
        "## Figures",
        "",
    ]
    if payload["figures"]:
        lines.extend(f"- `{path_text}`" for path_text in payload["figures"])
    else:
        lines.append("_No figures generated._")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_stage19_figures(
    *,
    rows: pd.DataFrame,
    traces: dict[str, pd.DataFrame],
    config: dict[str, Any],
    figure_dir: Path,
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(config["figures"].get("dpi", 180))
    paths = [
        plot_metric_bar(rows, "soc_rmse", "SOC RMSE", "stage19_soc_rmse.png", figure_dir, dpi),
        plot_metric_bar(rows, "voltage_rmse_v", "Voltage RMSE / V", "stage19_voltage_rmse.png", figure_dir, dpi),
    ]
    for case_id in list(traces)[: int(config["figures"].get("trace_limit", 4))]:
        paths.append(plot_trace(case_id, traces[case_id], figure_dir, dpi))
    return paths


def plot_metric_bar(rows: pd.DataFrame, column: str, ylabel: str, filename: str, figure_dir: Path, dpi: int) -> Path:
    summary = rows.groupby("method")[column].median().reindex(rows["method"].drop_duplicates())
    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    axis.bar(
        [METHOD_LABELS.get(method, method) for method in summary.index],
        summary.values,
        color=[METHOD_COLOURS.get(method, "#777777") for method in summary.index],
    )
    axis.set_ylabel(ylabel)
    axis.set_title(filename.replace(".png", "").replace("_", " "))
    axis.grid(True, axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    path = figure_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_trace(case_id: str, trace: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    time_min = trace["time_s"].to_numpy(dtype=float) / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0), sharex=True)
    axes[0].plot(time_min, trace["current_a"], color="#222222")
    axes[0].set_ylabel("Current / A")
    axes[1].plot(time_min, trace["voltage_v"], color="#111111", label="measured")
    for method in ("thermal_voltage_observer", RECOMMENDED_MAINLINE_METHOD, PRECISION_UPPER_BOUND_METHOD, "spme_dynamic_surrogate_ekf"):
        column = f"{method}_voltage_pred_v"
        if column in trace:
            axes[1].plot(time_min, trace[column], color=METHOD_COLOURS.get(method), alpha=0.85, label=METHOD_LABELS.get(method, method))
    axes[1].set_ylabel("Voltage / V")
    axes[1].legend(fontsize=7, ncol=2)
    axes[2].plot(time_min, trace["reference_soc"], color="#111111", label="reference")
    for method in ("coulomb_integral_baseline", "thermal_voltage_observer", RECOMMENDED_MAINLINE_METHOD, PRECISION_UPPER_BOUND_METHOD, "spme_dynamic_surrogate_ekf"):
        column = "open_loop_soc" if method == "coulomb_integral_baseline" else f"{method}_soc_hat"
        if column in trace:
            axes[2].plot(time_min, trace[column], color=METHOD_COLOURS.get(method), alpha=0.85, label=METHOD_LABELS.get(method, method))
    axes[2].set_ylabel("SOC")
    axes[2].set_xlabel("Time / min")
    axes[2].legend(fontsize=7, ncol=2)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.suptitle(case_id)
    fig.tight_layout()
    digest = hashlib.sha1(case_id.encode("utf-8")).hexdigest()[:8]
    path = figure_dir / f"stage19_trace_{digest}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def validate_public_trace(public_trace: PublicTrace, config: dict[str, Any]) -> list[str]:
    frame = public_trace.frame
    errors: list[str] = []
    if len(frame) < int(config["validation"]["min_sample_count"]):
        errors.append(f"sample count below minimum: {len(frame)}")
    time_s = frame["time_s"].to_numpy(dtype=float)
    if len(time_s) >= 2 and not np.all(np.diff(time_s) > 0.0):
        errors.append("time_s is not strictly increasing")
    for column in ("current_a", "voltage_v", "temperature_k", "reference_soc"):
        values = frame[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            errors.append(f"{column} contains non-finite values")
    soc = frame["reference_soc"].to_numpy(dtype=float)
    if np.any(soc < -1.0e-9) or np.any(soc > 1.0 + 1.0e-9):
        errors.append("reference_soc is outside [0, 1]")
    current_range = float(np.nanmax(frame["current_a"]) - np.nanmin(frame["current_a"]))
    if current_range < float(config["validation"]["min_dynamic_current_range_a"]):
        errors.append("trace has no sufficient dynamic current segment")
    return errors


def schema_record(public_trace: PublicTrace) -> dict[str, Any]:
    frame = public_trace.frame
    return {
        "case_id": public_trace.case_id,
        "source_file": public_trace.metadata["source_file"],
        "row_count": int(len(frame)),
        "time_start_s": float(frame["time_s"].iloc[0]),
        "time_end_s": float(frame["time_s"].iloc[-1]),
        "current_min_a": float(frame["current_a"].min()),
        "current_max_a": float(frame["current_a"].max()),
        "voltage_min_v": float(frame["voltage_v"].min()),
        "voltage_max_v": float(frame["voltage_v"].max()),
        "temperature_min_k": float(frame["temperature_k"].min()),
        "temperature_max_k": float(frame["temperature_k"].max()),
        "reference_soc_min": float(frame["reference_soc"].min()),
        "reference_soc_max": float(frame["reference_soc"].max()),
        "cycle_id": public_trace.metadata["cycle_id"],
        "cell_id": public_trace.metadata["cell_id"],
        "ambient_temperature_c": public_trace.metadata["ambient_temperature_c"],
        "temperature_source": public_trace.metadata["temperature_source"],
        "current_sign_applied": public_trace.metadata["current_sign_metadata"]["applied_multiplier"],
    }


def normalize_current_sign(
    *,
    current_a: np.ndarray,
    reference_soc: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    mode = str(config["dataset"].get("current_sign", "auto_from_soc"))
    current = np.asarray(current_a, dtype=float)
    multiplier = 1.0
    reason = "configured_discharge_positive"
    if mode == "source_discharge_positive":
        multiplier = 1.0
    elif mode == "source_charge_positive":
        multiplier = -1.0
        reason = "configured_charge_positive"
    elif mode == "auto_from_soc":
        dsoc = np.diff(np.asarray(reference_soc, dtype=float))
        current_mid = 0.5 * (current[:-1] + current[1:])
        mask = np.isfinite(dsoc) & np.isfinite(current_mid) & (np.abs(current_mid) > 1.0e-6) & (np.abs(dsoc) > 1.0e-8)
        score = float(np.median(current_mid[mask] * dsoc[mask])) if np.any(mask) else float("nan")
        if np.isfinite(score) and score > 0.0:
            multiplier = -1.0
            reason = "auto_detected_source_charge_positive"
        else:
            multiplier = 1.0
            reason = "auto_detected_source_discharge_positive_or_ambiguous"
    else:
        raise ValueError(f"Unsupported current_sign mode: {mode}")
    return multiplier * current, {
        "mode": mode,
        "applied_multiplier": multiplier,
        "reason": reason,
    }


def normalise_soc(values: np.ndarray) -> np.ndarray:
    soc = np.asarray(values, dtype=float)
    finite = soc[np.isfinite(soc)]
    if finite.size and np.nanmax(finite) > 1.5:
        soc = soc / 100.0
    return soc


def normalise_temperature_k(values: np.ndarray) -> np.ndarray:
    temperature = np.asarray(values, dtype=float)
    finite = temperature[np.isfinite(temperature)]
    if finite.size and np.nanmedian(finite) > 150.0:
        return temperature
    return temperature + 273.15


def infer_ambient_temperature_c(path: Path) -> float:
    text = str(path).replace("\\", "/")
    patterns = [
        r"(?P<temp>-?\d+(?:\.\d+)?)\s*deg",
        r"(?P<temp>-?\d+(?:\.\d+)?)\s*c(?:/|_|$)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            return float(matches[-1].group("temp"))
    return float("nan")


def infer_cell_id(path: Path) -> str:
    text = str(path)
    match = re.search(r"NMC\d+", text, flags=re.IGNORECASE)
    if match:
        return match.group(0).upper()
    return "unknown"


def infer_cycle_id(path: Path) -> str:
    return path.stem


def case_id_from_metadata(metadata: dict[str, Any]) -> str:
    parts = [
        str(metadata.get("cell_id", "unknown")),
        value_tag(metadata.get("ambient_temperature_c", float("nan")), "temp"),
        str(metadata.get("cycle_id", "cycle")),
    ]
    return safe_id("_".join(parts))


def case_id_from_path(path: Path) -> str:
    return safe_id("_".join([infer_cell_id(path), value_tag(infer_ambient_temperature_c(path), "temp"), infer_cycle_id(path)]))


def value_tag(value: Any, prefix: str) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return f"{prefix}_unknown"
    if not np.isfinite(numeric):
        return f"{prefix}_unknown"
    return f"{prefix}_{numeric:g}".replace("-", "m").replace(".", "p")


def safe_id(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return value or "unknown_case"


def normalise_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(repo_root: Path, path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else repo_root / path


def final_counter(frame: pd.DataFrame, column: str) -> int:
    if column not in frame:
        return 0
    values = np.asarray(frame[column], dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0
    return int(finite[-1])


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


def finite_nanpercentile(values: Any, percentile: float) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.percentile(finite, percentile))


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return json_sanitize(frame.to_dict(orient="records"))


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [json_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def relpath(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root)).replace(os.sep, "/")
    except ValueError:
        return str(path)


def markdown_table(records_in: list[dict[str, Any]], columns: list[str]) -> str:
    if not records_in:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for record in records_in:
        lines.append("| " + " | ".join(format_cell(record.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def format_cell(value: Any) -> str:
    if value is None:
        return "nan"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")
