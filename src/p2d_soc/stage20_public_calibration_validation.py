"""Stage 20 public-data lightweight calibration and validation.

This stage reuses the Stage 19 public-data loader and replay helpers.  It
calibrates a small set of global scalar transfer parameters on a fixed subset
of TU Berlin LG M50LT drive-cycle data, then validates on held-out cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from p2d_soc.soc_estimator import LPVSOCObserverConfig, ThermalLPVSOCObserver
from p2d_soc.stage12c_wide_soc_benchmark import (
    apply_online_settings,
    records_to_trace,
    thermal_lpv_ekf_config_for_method,
)
from p2d_soc.stage17_spme_dynamic_surrogate_ekf import (
    SPMeDynamicSurrogateEKF,
    load_spme_surrogate_model,
)
from p2d_soc.stage19_public_drive_cycle_validation import (
    METHOD_SUMMARY_COLUMNS,
    SCHEMA_COLUMNS,
    SUMMARY_COLUMNS,
    PublicTrace,
    append_trace_columns,
    build_method_summary,
    case_id_from_path,
    discover_public_csvs,
    finite_nanmax,
    finite_nanmean,
    finite_nanmin,
    finite_nanpercentile,
    json_sanitize,
    load_public_trace,
    markdown_table,
    metrics_for_method,
    records,
    relpath,
    resolve_path,
    rmse,
    schema_record,
    validate_public_trace,
)
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.thermal_lpv_ekf import ThermalLPVEKFConfig, ThermalLPVEKFSOCObserver
from p2d_soc.time_domain_validation import coulomb_count_soc


CALIBRATED_THERMAL_METHOD = "thermal_voltage_observer_calibrated"
CALIBRATED_GUARDED_METHOD = "thermal_voltage_ekf_dynamic_guarded_calibrated_observer"

METHOD_LABELS = {
    "coulomb_integral_baseline": "Coulomb counting",
    "thermal_voltage_observer": "3DLPV voltage observer",
    CALIBRATED_THERMAL_METHOD: "3DLPV voltage observer calibrated",
    "thermal_voltage_ekf_dynamic_guarded_observer": "3DLPV guarded dynamic EKF",
    CALIBRATED_GUARDED_METHOD: "3DLPV guarded dynamic EKF calibrated",
    "thermal_voltage_ekf_dynamic_observer": "3DLPV dynamic EKF",
    "spme_dynamic_surrogate_ekf": "SPMe surrogate EKF",
}


@dataclass(frozen=True)
class CalibrationParameters:
    capacity_scale_cal: float
    voltage_bias_cal_v: float
    dynamic_gain_cal: float
    calibration_voltage_rmse_v: float
    calibration_soc_rmse: float


class CalibratedThermalLPVModel:
    """Thin wrapper that applies global voltage transfer calibration."""

    def __init__(
        self,
        base_model: Any,
        *,
        dynamic_gain: float = 1.0,
        voltage_bias_v: float = 0.0,
    ) -> None:
        self.base_model = base_model
        self.dynamic_gain = float(dynamic_gain)
        self.voltage_bias_v = float(voltage_bias_v)
        self.nominal_capacity_ah = float(base_model.nominal_capacity_ah)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.reset(*args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        output = dict(self.base_model.step(*args, **kwargs))
        baseline = float(output.get("baseline_voltage_v", np.nan))
        dynamic = float(output.get("dynamic_voltage_v", 0.0))
        calibrated_dynamic = self.dynamic_gain * dynamic
        output["dynamic_voltage_v"] = calibrated_dynamic
        output["voltage_terminal_v"] = float(baseline + calibrated_dynamic + self.voltage_bias_v)
        output["calibration_dynamic_gain"] = self.dynamic_gain
        output["calibration_voltage_bias_v"] = self.voltage_bias_v
        return output

    def baseline_voltage_at(self, *args: Any, **kwargs: Any) -> float:
        return float(self.base_model.baseline_voltage_at(*args, **kwargs) + self.voltage_bias_v)


class BiasCalibratedThermalLPVModel(CalibratedThermalLPVModel):
    """Wrapper for EKF: voltage bias is fixed; dynamic gain remains EKF state."""

    def __init__(self, base_model: Any, *, voltage_bias_v: float = 0.0) -> None:
        super().__init__(base_model, dynamic_gain=1.0, voltage_bias_v=voltage_bias_v)


def run_stage20(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    write_figures: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    del write_figures  # Stage20 v1 writes tables/reports only.
    paths = output_paths(config=config, repo_root=repo_root, run_set=run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    stage7_config = read_yaml(resolve_path(repo_root, config["reference"]["stage7_config"]))
    stage12c_config = read_yaml(resolve_path(repo_root, config["reference"]["stage12c_config"]))
    stage16_config = read_yaml(resolve_path(repo_root, config["reference"]["stage16_config"]))
    stage17_config = read_yaml(resolve_path(repo_root, config["reference"]["stage17_config"]))
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])

    discovered = discover_public_csvs(config=config, repo_root=repo_root)
    calibration_paths, validation_paths = select_stage20_paths(
        discovered=discovered,
        config=config,
        repo_root=repo_root,
        run_set=run_set,
    )
    selected_paths = calibration_paths + validation_paths

    calibration_traces = load_traces(
        paths=calibration_paths,
        config=config,
        repo_root=repo_root,
        run_set=run_set,
        fail_fast=fail_fast,
    )
    calibration_params, candidate_frame = calibrate_parameters(
        public_traces=calibration_traces,
        config=config,
        stage7_config=stage7_config,
        stage12c_config=stage12c_config,
        observer_config=observer_config,
        repo_root=repo_root,
    )

    rows: list[dict[str, Any]] = []
    traces: dict[str, pd.DataFrame] = {}
    schema_rows: list[dict[str, Any]] = []
    for source_path in selected_paths:
        split = "calibration" if source_path in calibration_paths else "validation"
        try:
            public_trace = load_public_trace(
                source_path=source_path,
                config=config,
                repo_root=repo_root,
                run_set=run_set,
            )
            schema_rows.append({**schema_record(public_trace), "split": split})
            validation_errors = validate_public_trace(public_trace, config)
            if validation_errors:
                raise ValueError("; ".join(validation_errors))
            replayed = replay_stage20_trace(
                public_trace=public_trace,
                config=config,
                stage7_config=stage7_config,
                stage12c_config=stage12c_config,
                stage16_config=stage16_config,
                stage17_config=stage17_config,
                observer_config=observer_config,
                calibration=calibration_params,
                repo_root=repo_root,
            )
            trace_path = paths["data_dir"] / f"{public_trace.case_id}.csv"
            replayed.to_csv(trace_path, index=False)
            traces[public_trace.case_id] = replayed
            for method in config["methods"]:
                row = metrics_for_method(
                    public_trace=public_trace,
                    frame=replayed,
                    method=str(method),
                    config=config,
                    trace_path=trace_path,
                    repo_root=repo_root,
                )
                row["split"] = split
                row["method_label"] = METHOD_LABELS.get(str(method), str(method))
                rows.append(row)
        except Exception as exc:
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": case_id_from_path(source_path),
                    "source_file": relpath(source_path, repo_root),
                    "method": "all",
                    "split": split,
                    "success": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    payload = write_stage20_reports(
        rows=rows,
        traces=traces,
        discovered=discovered,
        schema_rows=schema_rows,
        calibration=calibration_params,
        candidates=candidate_frame,
        config=config,
        repo_root=repo_root,
        paths=paths,
        run_set=run_set,
    )
    return payload


def output_paths(config: dict[str, Any], repo_root: Path, run_set: str) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def select_stage20_paths(
    *,
    discovered: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
) -> tuple[list[Path], list[Path]]:
    rows = [row for row in discovered if bool(row.get("exists")) and bool(row.get("is_csv"))]
    run_config = config["run_sets"][run_set]
    calibration_config = run_config["calibration"]
    validation_config = run_config["validation"]

    calibration_rows = [
        row
        for row in rows
        if matches_temperature(row, calibration_config.get("ambient_temperature_c"))
        and matches_any_keyword(row, calibration_config.get("cycle_keywords", []))
    ]
    calibration_rows = sorted(calibration_rows, key=lambda row: str(row.get("source_file", "")))
    calibration_files = {str(row["source_file"]) for row in calibration_rows}

    validation_rows = rows
    if validation_config.get("exclude_calibration", True):
        validation_rows = [
            row for row in validation_rows if str(row.get("source_file", "")) not in calibration_files
        ]
    if validation_config.get("ambient_temperature_c") is not None:
        validation_rows = [
            row
            for row in validation_rows
            if matches_temperature(row, validation_config.get("ambient_temperature_c"))
        ]
    validation_rows = sorted(validation_rows, key=lambda row: str(row.get("source_file", "")))
    max_cases = validation_config.get("max_cases")
    if max_cases is not None:
        validation_rows = validation_rows[: int(max_cases)]

    return rows_to_paths(calibration_rows, repo_root), rows_to_paths(validation_rows, repo_root)


def matches_temperature(row: dict[str, Any], temperature_c: Any) -> bool:
    if temperature_c is None:
        return True
    value = float(row.get("ambient_temperature_c", np.nan))
    return bool(np.isfinite(value) and abs(value - float(temperature_c)) <= 1.0e-9)


def matches_any_keyword(row: dict[str, Any], keywords: list[Any]) -> bool:
    if not keywords:
        return True
    cycle_id = str(row.get("cycle_id", "")).lower()
    return any(str(keyword).lower() in cycle_id for keyword in keywords)


def rows_to_paths(rows: list[dict[str, Any]], repo_root: Path) -> list[Path]:
    paths = []
    for row in rows:
        path = Path(str(row["source_file"]))
        paths.append(path if path.is_absolute() else repo_root / path)
    return paths


def load_traces(
    *,
    paths: list[Path],
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    fail_fast: bool,
) -> list[PublicTrace]:
    traces = []
    for path in paths:
        try:
            trace = load_public_trace(
                source_path=path,
                config=config,
                repo_root=repo_root,
                run_set=run_set,
            )
            validation_errors = validate_public_trace(trace, config)
            if validation_errors:
                raise ValueError("; ".join(validation_errors))
            traces.append(trace)
        except Exception:
            if fail_fast:
                raise
    return traces


def calibrate_parameters(
    *,
    public_traces: list[PublicTrace],
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    repo_root: Path,
) -> tuple[CalibrationParameters, pd.DataFrame]:
    if not public_traces:
        raise ValueError("Stage20 calibration split is empty")
    capacity_candidates = grid_values(config["calibration"]["capacity_scale"])
    capacity_scores = [
        (capacity, capacity_soc_rmse(public_traces, config, observer_config, capacity))
        for capacity in capacity_candidates
    ]
    best_capacity = min(capacity_scores, key=lambda item: item[1])[0]

    feature_frames = [
        calibration_feature_frame(
            public_trace=public_trace,
            config=config,
            stage7_config=stage7_config,
            stage12c_config=stage12c_config,
            observer_config=observer_config,
            capacity_scale=float(best_capacity),
            repo_root=repo_root,
        )
        for public_trace in public_traces
    ]
    features = pd.concat(feature_frames, ignore_index=True)
    coarse = score_voltage_grid(
        features=features,
        dynamic_values=grid_values(config["calibration"]["dynamic_gain_cal"]),
        bias_values=grid_values(config["calibration"]["voltage_bias_cal_v"]),
        capacity_scale=float(best_capacity),
    )
    candidates = [coarse]
    best_rows = coarse.sort_values("voltage_rmse_v").head(
        int(config["calibration"]["fine"].get("top_k", 5))
    )
    if bool(config["calibration"]["fine"].get("enabled", True)):
        fine_frames = []
        for row in best_rows.itertuples(index=False):
            fine_frames.append(
                score_voltage_grid(
                    features=features,
                    dynamic_values=local_grid(
                        center=float(row.dynamic_gain_cal),
                        radius=float(config["calibration"]["fine"]["dynamic_gain_radius"]),
                        points=int(config["calibration"]["fine"]["dynamic_gain_points"]),
                        bounds=config["calibration"]["dynamic_gain_cal"]["bounds"],
                    ),
                    bias_values=local_grid(
                        center=float(row.voltage_bias_cal_v),
                        radius=float(config["calibration"]["fine"]["voltage_bias_radius_v"]),
                        points=int(config["calibration"]["fine"]["voltage_bias_points"]),
                        bounds=config["calibration"]["voltage_bias_cal_v"]["bounds"],
                    ),
                    capacity_scale=float(best_capacity),
                )
            )
        if fine_frames:
            candidates.append(pd.concat(fine_frames, ignore_index=True))
    candidate_frame = (
        pd.concat(candidates, ignore_index=True)
        .drop_duplicates(["capacity_scale_cal", "dynamic_gain_cal", "voltage_bias_cal_v"])
        .sort_values("voltage_rmse_v")
        .reset_index(drop=True)
    )
    best = candidate_frame.iloc[0]
    return (
        CalibrationParameters(
            capacity_scale_cal=float(best["capacity_scale_cal"]),
            voltage_bias_cal_v=float(best["voltage_bias_cal_v"]),
            dynamic_gain_cal=float(best["dynamic_gain_cal"]),
            calibration_voltage_rmse_v=float(best["voltage_rmse_v"]),
            calibration_soc_rmse=float(best["soc_rmse"]),
        ),
        candidate_frame,
    )


def grid_values(settings: dict[str, Any]) -> np.ndarray:
    low, high = settings["bounds"]
    return np.linspace(float(low), float(high), int(settings["coarse_points"]))


def local_grid(*, center: float, radius: float, points: int, bounds: list[Any]) -> np.ndarray:
    low = max(float(bounds[0]), center - radius)
    high = min(float(bounds[1]), center + radius)
    return np.linspace(low, high, points)


def capacity_soc_rmse(
    public_traces: list[PublicTrace],
    config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    capacity_scale: float,
) -> float:
    errors = []
    capacity_ah = float(config["dataset"]["nominal_capacity_ah"]) * float(capacity_scale)
    for public_trace in public_traces:
        frame = public_trace.frame
        soc = coulomb_count_soc(
            time_s=frame["time_s"].to_numpy(dtype=float),
            current_a=frame["current_a"].to_numpy(dtype=float),
            initial_soc=float(frame["reference_soc"].iloc[0]),
            nominal_capacity_ah=capacity_ah,
        )
        soc = np.clip(soc, observer_config.soc_min, observer_config.soc_max)
        errors.append(soc - frame["reference_soc"].to_numpy(dtype=float))
    return rmse(np.concatenate(errors))


def calibration_feature_frame(
    *,
    public_trace: PublicTrace,
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    capacity_scale: float,
    repo_root: Path,
) -> pd.DataFrame:
    model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
    apply_online_settings(model, stage7_config, stage12c_config)
    calibrated_observer_config = replace(observer_config, capacity_scale=float(capacity_scale))
    trace = run_temperature_observer(
        observer=ThermalLPVSOCObserver(thermal_lpv_model=model, config=calibrated_observer_config),
        public_trace=public_trace,
    )
    return pd.DataFrame(
        {
            "case_id": public_trace.case_id,
            "measured_voltage_v": public_trace.frame["voltage_v"].to_numpy(dtype=float),
            "reference_soc": public_trace.frame["reference_soc"].to_numpy(dtype=float),
            "soc_hat": trace["soc_hat"],
            "baseline_v": trace["lpv_voltage_baseline_v"],
            "dynamic_v": trace["lpv_voltage_dynamic_v"],
        }
    )


def score_voltage_grid(
    *,
    features: pd.DataFrame,
    dynamic_values: np.ndarray,
    bias_values: np.ndarray,
    capacity_scale: float,
) -> pd.DataFrame:
    measured = features["measured_voltage_v"].to_numpy(dtype=float)
    baseline = features["baseline_v"].to_numpy(dtype=float)
    dynamic = features["dynamic_v"].to_numpy(dtype=float)
    soc_error = features["soc_hat"].to_numpy(dtype=float) - features["reference_soc"].to_numpy(dtype=float)
    rows = []
    for gain in dynamic_values:
        base = baseline + float(gain) * dynamic
        for bias in bias_values:
            residual = measured - (base + float(bias))
            rows.append(
                {
                    "capacity_scale_cal": float(capacity_scale),
                    "dynamic_gain_cal": float(gain),
                    "voltage_bias_cal_v": float(bias),
                    "voltage_rmse_v": rmse(residual),
                    "soc_rmse": rmse(soc_error),
                }
            )
    return pd.DataFrame(rows)


def run_temperature_observer(*, observer: Any, public_trace: PublicTrace) -> dict[str, np.ndarray]:
    frame = public_trace.frame
    observer.reset(
        initial_soc=float(frame["reference_soc"].iloc[0]),
        initial_current_a=float(frame["current_a"].iloc[0]),
        initial_temperature_k=float(frame["temperature_k"].iloc[0]),
    )
    records: list[dict[str, Any]] = []
    time_s = frame["time_s"].to_numpy(dtype=float)
    current_a = frame["current_a"].to_numpy(dtype=float)
    voltage_v = frame["voltage_v"].to_numpy(dtype=float)
    temperature_k = frame["temperature_k"].to_numpy(dtype=float)
    for index, current in enumerate(current_a):
        dt_s = 0.0 if index == 0 else float(time_s[index] - time_s[index - 1])
        start = perf_counter()
        record = observer.step(
            current_a=float(current),
            measured_voltage_v=float(voltage_v[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=dt_s,
        )
        record["runtime_s"] = float(perf_counter() - start)
        records.append(record)
    return records_to_trace(records)


def replay_stage20_trace(
    *,
    public_trace: PublicTrace,
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    stage16_config: dict[str, Any],
    stage17_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    calibration: CalibrationParameters,
    repo_root: Path,
) -> pd.DataFrame:
    frame = public_trace.frame.copy()
    capacity_ah = float(config["dataset"]["nominal_capacity_ah"])
    frame["open_loop_soc"] = np.clip(
        coulomb_count_soc(
            time_s=frame["time_s"].to_numpy(dtype=float),
            current_a=frame["current_a"].to_numpy(dtype=float),
            initial_soc=float(frame["reference_soc"].iloc[0]),
            nominal_capacity_ah=capacity_ah,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    methods = {str(method) for method in config["methods"]}
    if "thermal_voltage_observer" in methods:
        frame = append_trace_columns(
            frame,
            "thermal_voltage_observer",
            run_plain_observer(
                public_trace=public_trace,
                stage7_config=stage7_config,
                stage12c_config=stage12c_config,
                observer_config=observer_config,
                repo_root=repo_root,
            ),
        )
    if CALIBRATED_THERMAL_METHOD in methods:
        calibrated_config = replace(
            observer_config,
            capacity_scale=calibration.capacity_scale_cal,
        )
        frame = append_trace_columns(
            frame,
            CALIBRATED_THERMAL_METHOD,
            run_plain_observer(
                public_trace=public_trace,
                stage7_config=stage7_config,
                stage12c_config=stage12c_config,
                observer_config=calibrated_config,
                repo_root=repo_root,
                dynamic_gain=calibration.dynamic_gain_cal,
                voltage_bias_v=calibration.voltage_bias_cal_v,
            ),
        )
    for method in (
        "thermal_voltage_ekf_dynamic_guarded_observer",
        "thermal_voltage_ekf_dynamic_observer",
    ):
        if method in methods:
            frame = append_trace_columns(
                frame,
                method,
                run_ekf_observer(
                    public_trace=public_trace,
                    method=method,
                    stage7_config=stage7_config,
                    stage12c_config=stage12c_config,
                    stage16_config=stage16_config,
                    observer_config=observer_config,
                    repo_root=repo_root,
                ),
            )
    if CALIBRATED_GUARDED_METHOD in methods:
        calibrated_config = replace(
            observer_config,
            capacity_scale=calibration.capacity_scale_cal,
        )
        frame = append_trace_columns(
            frame,
            CALIBRATED_GUARDED_METHOD,
            run_ekf_observer(
                public_trace=public_trace,
                method="thermal_voltage_ekf_dynamic_guarded_observer",
                stage7_config=stage7_config,
                stage12c_config=stage12c_config,
                stage16_config=stage16_config,
                observer_config=calibrated_config,
                repo_root=repo_root,
                initial_dynamic_gain=calibration.dynamic_gain_cal,
                dynamic_gain_bounds=tuple(config["calibration"]["dynamic_gain_cal"]["bounds"]),
                voltage_bias_v=calibration.voltage_bias_cal_v,
            ),
        )
    if "spme_dynamic_surrogate_ekf" in methods:
        model_dir = resolve_path(repo_root, config["input"]["spme_surrogate_model_dir"])
        spme_model = load_spme_surrogate_model(model_dir)
        frame = append_trace_columns(
            frame,
            "spme_dynamic_surrogate_ekf",
            run_temperature_observer(
                observer=SPMeDynamicSurrogateEKF(spme_model, stage17_config),
                public_trace=public_trace,
            ),
        )
    return frame


def run_plain_observer(
    *,
    public_trace: PublicTrace,
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    repo_root: Path,
    dynamic_gain: float = 1.0,
    voltage_bias_v: float = 0.0,
) -> dict[str, np.ndarray]:
    model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
    apply_online_settings(model, stage7_config, stage12c_config)
    wrapped = CalibratedThermalLPVModel(
        model,
        dynamic_gain=dynamic_gain,
        voltage_bias_v=voltage_bias_v,
    )
    return run_temperature_observer(
        observer=ThermalLPVSOCObserver(thermal_lpv_model=wrapped, config=observer_config),
        public_trace=public_trace,
    )


def run_ekf_observer(
    *,
    public_trace: PublicTrace,
    method: str,
    stage7_config: dict[str, Any],
    stage12c_config: dict[str, Any],
    stage16_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    repo_root: Path,
    initial_dynamic_gain: float | None = None,
    dynamic_gain_bounds: tuple[float, float] | None = None,
    voltage_bias_v: float = 0.0,
) -> dict[str, np.ndarray]:
    model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
    apply_online_settings(model, stage7_config, stage12c_config)
    ekf_values = dict(thermal_lpv_ekf_config_for_method(stage16_config, method))
    if initial_dynamic_gain is not None:
        ekf_values["initial_dynamic_gain"] = float(initial_dynamic_gain)
    if dynamic_gain_bounds is not None:
        ekf_values["dynamic_gain_bounds"] = [
            float(dynamic_gain_bounds[0]),
            float(dynamic_gain_bounds[1]),
        ]
    wrapped = BiasCalibratedThermalLPVModel(model, voltage_bias_v=voltage_bias_v)
    return run_temperature_observer(
        observer=ThermalLPVEKFSOCObserver(
            thermal_lpv_model=wrapped,
            observer_config=observer_config,
            ekf_config=ThermalLPVEKFConfig.from_dict(ekf_values),
        ),
        public_trace=public_trace,
    )


def write_stage20_reports(
    *,
    rows: list[dict[str, Any]],
    traces: dict[str, pd.DataFrame],
    discovered: list[dict[str, Any]],
    schema_rows: list[dict[str, Any]],
    calibration: CalibrationParameters,
    candidates: pd.DataFrame,
    config: dict[str, Any],
    repo_root: Path,
    paths: dict[str, Path],
    run_set: str,
) -> dict[str, Any]:
    del traces
    report_dir = paths["report_dir"]
    rows_frame = pd.DataFrame(rows)
    if rows_frame.empty:
        rows_frame = pd.DataFrame(columns=SUMMARY_COLUMNS + ["split"])
    schema_frame = pd.DataFrame(schema_rows)
    if schema_frame.empty:
        schema_frame = pd.DataFrame(columns=SCHEMA_COLUMNS + ["split"])
    discovery_frame = pd.DataFrame(discovered)
    successful = rows_frame[
        (rows_frame.get("success") == True) & (rows_frame.get("method") != "all")
    ] if not rows_frame.empty else pd.DataFrame()
    method_summary = build_stage20_method_summary(successful, config)
    if method_summary.empty:
        method_summary = pd.DataFrame(columns=METHOD_SUMMARY_COLUMNS)
    split_summary = build_split_summary(successful, config)

    summary_csv = report_dir / "summary.csv"
    method_summary_csv = report_dir / "method_summary.csv"
    split_summary_csv = report_dir / "split_summary.csv"
    discovery_csv = report_dir / "schema_discovery.csv"
    imported_schema_csv = report_dir / "imported_trace_schema.csv"
    candidates_csv = report_dir / "calibration_candidates.csv"
    params_json = report_dir / "calibration_parameters.json"
    rows_frame.to_csv(summary_csv, index=False)
    method_summary.to_csv(method_summary_csv, index=False)
    split_summary.to_csv(split_summary_csv, index=False)
    discovery_frame.to_csv(discovery_csv, index=False)
    schema_frame.to_csv(imported_schema_csv, index=False)
    candidates.to_csv(candidates_csv, index=False)
    calibration_payload = {
        "capacity_scale_cal": calibration.capacity_scale_cal,
        "voltage_bias_cal_v": calibration.voltage_bias_cal_v,
        "dynamic_gain_cal": calibration.dynamic_gain_cal,
        "calibration_voltage_rmse_v": calibration.calibration_voltage_rmse_v,
        "calibration_soc_rmse": calibration.calibration_soc_rmse,
        "note": "Lightweight scalar transfer calibration; not full DFN re-identification.",
    }
    params_json.write_text(
        json.dumps(json_sanitize(calibration_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "20",
        "run_set": run_set,
        "dataset": config["dataset"],
        "case_count": int(successful["case_id"].nunique()) if not successful.empty else 0,
        "row_count": int(len(rows_frame)),
        "discovered_csv_count": int(discovery_frame["is_csv"].sum()) if "is_csv" in discovery_frame else 0,
        "calibration": calibration_payload,
        "method_summary": records(method_summary),
        "split_summary": records(split_summary),
        "summary_csv": relpath(summary_csv, repo_root),
        "method_summary_csv": relpath(method_summary_csv, repo_root),
        "split_summary_csv": relpath(split_summary_csv, repo_root),
        "schema_discovery_csv": relpath(discovery_csv, repo_root),
        "imported_trace_schema_csv": relpath(imported_schema_csv, repo_root),
        "calibration_parameters_json": relpath(params_json, repo_root),
        "calibration_candidates_csv": relpath(candidates_csv, repo_root),
    }
    (report_dir / "summary.json").write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(payload=payload, report_dir=report_dir)
    return payload


def build_stage20_method_summary(successful: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if successful.empty:
        return pd.DataFrame()
    rows = []
    for method in config["methods"]:
        group = successful[successful["method"] == method]
        if group.empty:
            continue
        rows.append(summary_row_for_group(group, str(method)))
    return pd.DataFrame(rows)


def build_split_summary(successful: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if successful.empty:
        return pd.DataFrame()
    rows = []
    for split in ("calibration", "validation"):
        split_group = successful[successful["split"] == split]
        for method in config["methods"]:
            group = split_group[split_group["method"] == method]
            if group.empty:
                continue
            row = summary_row_for_group(group, str(method))
            row["split"] = split
            rows.append(row)
    return pd.DataFrame(rows)


def summary_row_for_group(group: pd.DataFrame, method: str) -> dict[str, Any]:
    return {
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


def write_markdown_report(payload: dict[str, Any], report_dir: Path) -> Path:
    path = report_dir / "calibration_validation_report.md"
    lines = [
        "# Stage 20 Public Calibration-Validation",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Scope",
        "",
        f"- Dataset: {payload['dataset']['name']}",
        f"- Cell type: {payload['dataset']['cell_type']}",
        "- This is lightweight scalar calibration, not full Chen2020/DFN re-identification.",
        "- Validation split metrics are the primary transfer result.",
        "",
        "## Calibration Parameters",
        "",
        markdown_table([payload["calibration"]], [
            "capacity_scale_cal",
            "voltage_bias_cal_v",
            "dynamic_gain_cal",
            "calibration_voltage_rmse_v",
            "calibration_soc_rmse",
        ]),
        "",
        "## Method Summary",
        "",
        markdown_table(payload["method_summary"], [
            "method",
            "case_count",
            "warning_count",
            "median_soc_rmse",
            "median_voltage_rmse_v",
            "max_ekf_fallback_count",
            "max_ekf_state_limit_count",
            "min_ekf_dynamic_gain",
            "max_ekf_dynamic_gain",
        ]),
        "",
        "## Split Summary",
        "",
        markdown_table(payload["split_summary"], [
            "split",
            "method",
            "case_count",
            "warning_count",
            "median_soc_rmse",
            "median_voltage_rmse_v",
            "max_ekf_fallback_count",
            "max_ekf_state_limit_count",
        ]),
        "",
        "## Interpretation Notes",
        "",
        "- Low coulomb-counting SOC RMSE is expected because TU Berlin reference SOC is coulomb-counting based.",
        "- Calibrated voltage improvement is evidence of transfer after small public-data calibration, not zero-calibration cross-cell prediction.",
        "- Remaining dynamic-gain clipping indicates residual dynamic-polarization mismatch.",
        "",
        "## Artifacts",
        "",
        f"- Summary CSV: `{payload['summary_csv']}`",
        f"- Method summary CSV: `{payload['method_summary_csv']}`",
        f"- Split summary CSV: `{payload['split_summary_csv']}`",
        f"- Calibration parameters JSON: `{payload['calibration_parameters_json']}`",
        f"- Calibration candidates CSV: `{payload['calibration_candidates_csv']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
