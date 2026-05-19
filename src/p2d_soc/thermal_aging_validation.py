"""Stage 13 thermal aging-mismatch validation harness for SOC observers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from p2d_soc.global_lpv_residual import load_global_lpv_residual_voltage_model
from p2d_soc.global_lpv_sid import load_global_lpv_sid_residual_voltage_model
from p2d_soc.lpv import load_lpv_model
from p2d_soc.soc_estimator import (
    LPVSOCObserver,
    LPVSOCObserverConfig,
    ThermalLPVSOCObserver,
)
from p2d_soc.thermal_lpv_ekf import (
    ThermalLPVEKFConfig,
    ThermalLPVEKFSOCObserver,
)
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.time_domain_validation import (
    ProfileSignal,
    build_profile_signal,
    coulomb_count_soc,
)


@dataclass(frozen=True)
class ThermalAgingScenario:
    """One synthetic thermal aging truth-model mismatch scenario."""

    capacity_scale: float
    lli_initial_soc_offset: float
    resistance_scale: float

    @property
    def scenario_id(self) -> str:
        return (
            f"cap_{self.capacity_scale:.3f}_"
            f"lli_{self.lli_initial_soc_offset:+.3f}_"
            f"r_{self.resistance_scale:.3f}"
        ).replace("+", "p").replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class ThermalAgingCase:
    """One Stage 13 thermal aging replay case."""

    profile_name: str
    temperature_c: float
    initial_soc_error: float
    scenario: ThermalAgingScenario
    fidelity_name: str

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + 273.15

    @property
    def case_id(self) -> str:
        return (
            f"{self.profile_name}_{temperature_tag(self.temperature_k)}_"
            f"{self.scenario.scenario_id}_"
            f"{signed_tag(self.initial_soc_error, 'err')}_"
            f"{self.fidelity_name}"
        )


def build_thermal_aging_scenarios(
    stage13_config: dict[str, Any],
) -> list[ThermalAgingScenario]:
    """Expand the configured capacity/LLI/resistance aging grid."""

    truth = stage13_config["truth_model"]
    scenarios = []
    for capacity_scale in truth["capacity_scale"]:
        for lli_offset in truth["lli_initial_soc_offset"]:
            for resistance_scale in truth["resistance_scale"]:
                scenarios.append(
                    ThermalAgingScenario(
                        capacity_scale=float(capacity_scale),
                        lli_initial_soc_offset=float(lli_offset),
                        resistance_scale=float(resistance_scale),
                    )
                )
    return scenarios


def build_signal(
    *,
    profile_name: str,
    stage6_config: dict[str, Any],
    nominal_capacity_ah: float,
) -> ProfileSignal:
    """Build a configured Stage 6 current profile."""

    return build_profile_signal(
        name=profile_name,
        profile_config=stage6_config["profiles"][profile_name],
        dt_s=float(stage6_config["sampling"]["dt_s"]),
        nominal_capacity_ah=nominal_capacity_ah,
        rest_c_rate_threshold=float(stage6_config["metrics"]["rest_c_rate_threshold"]),
    )


def run_case(
    *,
    case: ThermalAgingCase,
    stage13_config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage6_config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
    write_trace: bool,
) -> list[dict[str, Any]]:
    """Run all configured methods for one thermal aging mismatch case."""

    thermal_model_dir = repo_root / stage13_config["input"]["thermal_lpv_model_dir"]
    thermal_base_model = load_thermal_lpv_model(thermal_model_dir)
    apply_online_settings(thermal_base_model, stage7_config, stage13_config)
    signal = build_signal(
        profile_name=case.profile_name,
        stage6_config=stage6_config,
        nominal_capacity_ah=thermal_base_model.nominal_capacity_ah,
    )
    temperature = load_temperature_trace(
        case=case,
        stage10_config=stage10_config,
        signal=signal,
        repo_root=repo_root,
    )
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    true_initial_soc = float(
        np.clip(
            signal.initial_soc + case.scenario.lli_initial_soc_offset,
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    true_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=signal.current_a,
            initial_soc=true_initial_soc,
            nominal_capacity_ah=thermal_base_model.nominal_capacity_ah
            * case.scenario.capacity_scale,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    measured_voltage = synthesize_aged_thermal_voltage(
        signal=signal,
        true_soc=true_soc,
        temperature_k=temperature["cell_temperature_k"],
        scenario=case.scenario,
        model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage13_config=stage13_config,
    )
    initial_soc_estimate = float(
        np.clip(
            signal.initial_soc + case.initial_soc_error,
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    open_loop_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=signal.current_a,
            initial_soc=initial_soc_estimate,
            nominal_capacity_ah=thermal_base_model.nominal_capacity_ah
            * observer_config.capacity_scale,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )

    traces: dict[str, dict[str, np.ndarray] | None] = {
        "coulomb_integral_baseline": None,
    }
    methods = set(str(item) for item in stage13_config["methods"])
    if "isothermal_voltage_observer" in methods:
        lpv_model = load_lpv_model(
            repo_root / stage13_config["input"]["isothermal_lpv_model_dir"]
        )
        apply_online_settings(lpv_model, stage7_config, stage13_config)
        traces["isothermal_voltage_observer"] = run_voltage_observer_trace(
            observer=LPVSOCObserver(lpv_model=lpv_model, config=observer_config),
            signal=signal,
            measured_voltage_v=measured_voltage,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "thermal_voltage_observer" in methods:
        thermal_observer_model = load_thermal_lpv_model(thermal_model_dir)
        apply_online_settings(thermal_observer_model, stage7_config, stage13_config)
        traces["thermal_voltage_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=thermal_observer_model,
                config=observer_config,
            ),
            signal=signal,
            measured_voltage_v=measured_voltage,
            temperature_k=temperature["cell_temperature_k"],
            initial_soc_estimate=initial_soc_estimate,
        )
    if "thermal_voltage_ekf_observer" in methods:
        thermal_ekf_observer_model = load_thermal_lpv_model(thermal_model_dir)
        apply_online_settings(thermal_ekf_observer_model, stage7_config, stage13_config)
        traces["thermal_voltage_ekf_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVEKFSOCObserver(
                thermal_lpv_model=thermal_ekf_observer_model,
                observer_config=observer_config,
                ekf_config=ThermalLPVEKFConfig.from_dict(
                    stage13_config.get("thermal_lpv_ekf", {})
                ),
            ),
            signal=signal,
            measured_voltage_v=measured_voltage,
            temperature_k=temperature["cell_temperature_k"],
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_residual_observer" in methods:
        global_observer_model = load_global_lpv_residual_voltage_model(
            residual_model_dir=repo_root
            / stage13_config["input"]["global_lpv_residual_model_dir"],
            thermal_lpv_model_dir=thermal_model_dir,
        )
        apply_online_settings(global_observer_model, stage7_config, stage13_config)
        traces["global_lpv_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_observer_model,
                config=observer_config,
            ),
            signal=signal,
            measured_voltage_v=measured_voltage,
            temperature_k=temperature["cell_temperature_k"],
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_sid_residual_observer" in methods:
        global_sid_observer_model = load_global_lpv_sid_residual_voltage_model(
            residual_model_dir=repo_root
            / stage13_config["input"]["global_lpv_sid_residual_model_dir"],
            thermal_lpv_model_dir=thermal_model_dir,
        )
        apply_online_settings(global_sid_observer_model, stage7_config, stage13_config)
        traces["global_lpv_sid_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_sid_observer_model,
                config=observer_config,
            ),
            signal=signal,
            measured_voltage_v=measured_voltage,
            temperature_k=temperature["cell_temperature_k"],
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_sid_strict_residual_observer" in methods:
        global_sid_strict_observer_model = load_global_lpv_sid_residual_voltage_model(
            residual_model_dir=repo_root
            / stage13_config["input"]["global_lpv_sid_strict_residual_model_dir"],
            thermal_lpv_model_dir=thermal_model_dir,
        )
        apply_online_settings(global_sid_strict_observer_model, stage7_config, stage13_config)
        traces["global_lpv_sid_strict_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_sid_strict_observer_model,
                config=observer_config,
            ),
            signal=signal,
            measured_voltage_v=measured_voltage,
            temperature_k=temperature["cell_temperature_k"],
            initial_soc_estimate=initial_soc_estimate,
        )

    if write_trace:
        write_case_trace(
            case=case,
            signal=signal,
            temperature=temperature,
            true_soc=true_soc,
            measured_voltage_v=measured_voltage,
            open_loop_soc=open_loop_soc,
            traces=traces,
            stage13_config=stage13_config,
            repo_root=repo_root,
        )

    rows = []
    for method in stage13_config["methods"]:
        method = str(method)
        rows.append(
            {
                "case_id": case.case_id,
                "profile": case.profile_name,
                "method": method,
                "success": True,
                "fidelity": case.fidelity_name,
                "truth_temperature_c": float(case.temperature_c),
                "truth_temperature_k": float(case.temperature_k),
                "scenario_id": case.scenario.scenario_id,
                "capacity_scale": float(case.scenario.capacity_scale),
                "lli_initial_soc_offset": float(case.scenario.lli_initial_soc_offset),
                "resistance_scale": float(case.scenario.resistance_scale),
                "true_initial_soc": true_initial_soc,
                "initial_soc_error_requested": float(case.initial_soc_error),
                "initial_soc_estimate": initial_soc_estimate,
                "temperature_min_k": float(np.min(temperature["cell_temperature_k"])),
                "temperature_max_k": float(np.max(temperature["cell_temperature_k"])),
                **compute_metrics(
                    true_soc=true_soc,
                    nominal_soc=signal.soc,
                    measured_voltage_v=measured_voltage,
                    open_loop_soc=open_loop_soc,
                    trace=traces.get(method),
                    observer_config=observer_config,
                    stage13_config=stage13_config,
                ),
            }
        )
    return rows


def load_temperature_trace(
    *,
    case: ThermalAgingCase,
    stage10_config: dict[str, Any],
    signal: ProfileSignal,
    repo_root: Path,
) -> dict[str, np.ndarray]:
    """Load an existing Stage 10 cell-temperature trace for the case."""

    data_dir = repo_root / stage10_config["output"]["data_dir"]
    path = data_dir / (
        f"{case.profile_name}_{temperature_tag(case.temperature_k)}_"
        f"{case.fidelity_name}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Stage 10 temperature trace for {case.case_id}: {path}"
        )
    frame = pd.read_csv(path)
    time_s = np.asarray(frame["time_s"], dtype=float)
    if time_s.shape != signal.time_s.shape or not np.allclose(time_s, signal.time_s):
        raise ValueError(f"Stage 10 temperature trace timebase mismatch: {path}")
    return {
        "cell_temperature_k": np.asarray(frame["cell_temperature_k"], dtype=float),
        "ambient_temperature_k": np.asarray(frame["ambient_temperature_k"], dtype=float),
    }


def synthesize_aged_thermal_voltage(
    *,
    signal: ProfileSignal,
    true_soc: np.ndarray,
    temperature_k: np.ndarray,
    scenario: ThermalAgingScenario,
    model_dir: Path,
    stage7_config: dict[str, Any],
    stage13_config: dict[str, Any],
) -> np.ndarray:
    """Generate an aged voltage trace from the fresh thermal LPV model."""

    model = load_thermal_lpv_model(model_dir)
    apply_online_settings(model, stage7_config, stage13_config)
    model.reset(
        initial_bias_current_a=float(signal.current_a[0]),
        initial_temperature_k=float(temperature_k[0]),
    )
    sample_dt = float(signal.time_s[1] - signal.time_s[0])
    voltage = np.empty_like(signal.time_s, dtype=float)
    for index, current in enumerate(signal.current_a):
        result = model.step(
            current_a=float(current),
            soc=float(true_soc[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=0.0 if index == 0 else sample_dt,
        )
        voltage[index] = float(result["baseline_voltage_v"]) + (
            scenario.resistance_scale * float(result["dynamic_voltage_v"])
        )
    return voltage


def run_voltage_observer_trace(
    *,
    observer: LPVSOCObserver,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the fresh-cell isothermal voltage observer on an aged trace."""

    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(signal.current_a[0]),
    )
    sample_dt = float(signal.time_s[1] - signal.time_s[0])
    records = []
    for index, current in enumerate(signal.current_a):
        records.append(
            observer.step(
                current_a=float(current),
                measured_voltage_v=float(measured_voltage_v[index]),
                dt_s=0.0 if index == 0 else sample_dt,
            )
        )
    return records_to_trace(records)


def run_thermal_observer_trace(
    *,
    observer: ThermalLPVSOCObserver,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    temperature_k: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the fresh-cell thermal voltage observer on an aged trace."""

    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(signal.current_a[0]),
        initial_temperature_k=float(temperature_k[0]),
    )
    sample_dt = float(signal.time_s[1] - signal.time_s[0])
    records = []
    for index, current in enumerate(signal.current_a):
        records.append(
            observer.step(
                current_a=float(current),
                measured_voltage_v=float(measured_voltage_v[index]),
                temperature_k=float(temperature_k[index]),
                dt_s=0.0 if index == 0 else sample_dt,
            )
        )
    return records_to_trace(records)


def records_to_trace(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Convert observer dictionaries into arrays."""

    keys = sorted({key for record in records for key in record})
    trace: dict[str, np.ndarray] = {}
    for key in keys:
        values = [record.get(key) for record in records]
        if all(isinstance(value, (bool, np.bool_)) for value in values):
            trace[key] = np.asarray(values, dtype=bool)
        elif all(isinstance(value, (int, np.integer)) for value in values):
            trace[key] = np.asarray(values, dtype=int)
        elif all(isinstance(value, (float, int, np.floating, np.integer)) for value in values):
            trace[key] = np.asarray(values, dtype=float)
        else:
            trace[key] = np.asarray([str(value) for value in values], dtype="<U96")
    return trace


def compute_metrics(
    *,
    true_soc: np.ndarray,
    nominal_soc: np.ndarray,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    trace: dict[str, np.ndarray] | None,
    observer_config: LPVSOCObserverConfig,
    stage13_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute Stage 13 thermal aging SOC, voltage, and clip metrics."""

    if trace is None:
        estimated_soc = open_loop_soc
        voltage_residual = np.full_like(measured_voltage_v, np.nan, dtype=float)
        correction_disabled_fraction = np.nan
        lpv_clip_count = 0
        temperature_clip_count = 0
        ekf_cov_trace = np.nan
        ekf_diverged = False
        ekf_fallback_count = 0
        ekf_max_abs_voltage_bias_v = np.nan
        voltage_available = False
    else:
        estimated_soc = trace["soc_hat"]
        voltage_residual = trace["voltage_residual_v"]
        correction_disabled_fraction = float(
            np.mean(np.logical_not(trace["soc_correction_enabled"]))
        )
        lpv_clip_count = int(trace["lpv_clip_count"][-1])
        temperature_clip_count = int(trace.get("temperature_clip_count", np.array([0]))[-1])
        ekf_cov_trace = finite_nanmax(trace.get("ekf_cov_trace", np.array([np.nan])))
        ekf_diverged = bool(
            np.any(np.asarray(trace.get("ekf_diverged", np.array([False])), dtype=bool))
        )
        ekf_fallback_count = int(
            np.asarray(trace.get("ekf_fallback_count", np.array([0])), dtype=int)[-1]
        )
        ekf_max_abs_voltage_bias_v = finite_nanmax(
            np.abs(trace.get("ekf_voltage_bias_v", np.array([np.nan])))
        )
        voltage_available = True
    soc_error = estimated_soc - true_soc
    nominal_soc_error = nominal_soc - true_soc
    validation = stage13_config["validation"]
    voltage_rmse = rmse(voltage_residual) if voltage_available else np.nan
    max_voltage_residual = (
        float(np.nanmax(np.abs(voltage_residual))) if voltage_available else np.nan
    )
    warning_flags = {
        "voltage_rmse_over_limit": bool(
            voltage_available and voltage_rmse > float(validation["voltage_rmse_warn_v"])
        ),
        "max_voltage_residual_over_limit": bool(
            voltage_available
            and max_voltage_residual
            > float(validation["max_abs_voltage_residual_warn_v"])
        ),
        "soc_rmse_over_limit": bool(rmse(soc_error) > float(validation["soc_rmse_warn"])),
        "soc_out_of_bounds": bool(
            np.any(estimated_soc < observer_config.soc_min)
            or np.any(estimated_soc > observer_config.soc_max)
        ),
        "nonfinite_soc": bool(not np.all(np.isfinite(estimated_soc))),
        "nonfinite_voltage_residual": bool(
            voltage_available and not np.all(np.isfinite(voltage_residual))
        ),
        "ekf_diverged": bool(ekf_diverged),
        "ekf_covariance_over_limit": bool(
            np.isfinite(ekf_cov_trace)
            and ekf_cov_trace
            > float(stage13_config["validation"].get("ekf_max_cov_trace_warn", 1.0))
        ),
        "ekf_fallback_count_over_limit": bool(
            ekf_fallback_count
            > int(stage13_config["validation"].get("ekf_fallback_count_warn", 10**12))
        ),
    }
    return {
        "final_soc_error": float(soc_error[-1]),
        "soc_rmse": rmse(soc_error),
        "mean_abs_soc_error": float(np.mean(np.abs(soc_error))),
        "nominal_soc_rmse_vs_true": rmse(nominal_soc_error),
        "voltage_rmse_v": float(voltage_rmse),
        "max_abs_voltage_residual_v": float(max_voltage_residual),
        "mean_abs_voltage_residual_v": float(np.nanmean(np.abs(voltage_residual)))
        if voltage_available
        else float("nan"),
        "voltage_residual_available": voltage_available,
        "correction_disabled_fraction": float(correction_disabled_fraction),
        "lpv_clip_count": lpv_clip_count,
        "temperature_clip_count": temperature_clip_count,
        "ekf_max_cov_trace": float(ekf_cov_trace),
        "ekf_diverged": bool(ekf_diverged),
        "ekf_fallback_count": int(ekf_fallback_count),
        "ekf_max_abs_voltage_bias_v": float(ekf_max_abs_voltage_bias_v),
        "soc_min": float(np.min(estimated_soc)),
        "soc_max": float(np.max(estimated_soc)),
        "warning": bool(any(warning_flags.values())),
        "warning_flags_json": json.dumps(warning_flags, ensure_ascii=False),
    }


def write_case_trace(
    *,
    case: ThermalAgingCase,
    signal: ProfileSignal,
    temperature: dict[str, np.ndarray],
    true_soc: np.ndarray,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    traces: dict[str, dict[str, np.ndarray] | None],
    stage13_config: dict[str, Any],
    repo_root: Path,
) -> Path:
    """Write one Stage 13 thermal aging trace CSV."""

    data_dir = repo_root / stage13_config["output"]["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{case.case_id}.csv"
    payload: dict[str, Any] = {
        "time_s": signal.time_s,
        "current_a": signal.current_a,
        "c_rate": signal.c_rate,
        "nominal_soc": signal.soc,
        "true_aged_soc": true_soc,
        "open_loop_soc": open_loop_soc,
        "measured_voltage_v": measured_voltage_v,
        "cell_temperature_k": temperature["cell_temperature_k"],
        "ambient_temperature_k": temperature["ambient_temperature_k"],
    }
    for method, trace in traces.items():
        if trace is None:
            continue
        for key, values in trace.items():
            if values.ndim == 1 and values.shape == signal.time_s.shape:
                payload[f"{method}_{key}"] = values
    pd.DataFrame(payload).to_csv(path, index=False)
    return path


def write_summary(
    *,
    rows: list[dict[str, Any]],
    stage13_config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write Stage 13 thermal aging CSV/JSON summaries."""

    report_dir = repo_root / stage13_config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    method_summary = []
    successful = frame[frame["success"] == True] if "success" in frame else frame.iloc[0:0]
    if not successful.empty:
        for method, group in successful.groupby("method"):
            method_summary.append(
                {
                    "method": method,
                    "case_count": int(len(group)),
                    "warning_count": int(group["warning"].sum()),
                    "median_abs_final_soc_error": float(
                        group["final_soc_error"].abs().median()
                    ),
                    "median_soc_rmse": float(group["soc_rmse"].median()),
                    "median_voltage_rmse_v": float(group["voltage_rmse_v"].median()),
                    "max_lpv_clip_count": int(group["lpv_clip_count"].max()),
                    "max_temperature_clip_count": int(
                        group["temperature_clip_count"].max()
                    ),
                    "max_ekf_cov_trace": finite_nanmax(
                        group.get("ekf_max_cov_trace", pd.Series([np.nan])).to_numpy(
                            dtype=float
                        )
                    ),
                    "max_ekf_fallback_count": int(
                        group.get("ekf_fallback_count", pd.Series([0])).max()
                    ),
                    "max_abs_ekf_voltage_bias_v": finite_nanmax(
                        group.get(
                            "ekf_max_abs_voltage_bias_v",
                            pd.Series([np.nan]),
                        ).to_numpy(dtype=float)
                    ),
                }
            )
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": stage13_config,
                "method_summary": method_summary,
                "row_count": len(rows),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path


def apply_online_settings(
    model: Any,
    stage7_config: dict[str, Any],
    stage13_config: dict[str, Any],
) -> None:
    """Apply Stage 7 current-bias and Stage 13 temperature-bias settings."""

    online = stage7_config.get("online", {})
    if "current_bias_filter_tau_s" in online:
        model.current_bias_filter_tau_s = float(online["current_bias_filter_tau_s"])
    thermal_online = stage13_config.get("thermal_online", {})
    if "temperature_filter_tau_s" in thermal_online and hasattr(
        model,
        "temperature_filter_tau_s",
    ):
        model.temperature_filter_tau_s = float(
            thermal_online["temperature_filter_tau_s"]
        )


def rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(np.asarray(values, dtype=float) ** 2)))


def finite_nanmax(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.max(finite))


def temperature_tag(temperature_k: float) -> str:
    return f"temp_{float(temperature_k):.2f}".replace(".", "p")


def signed_tag(value: float, prefix: str) -> str:
    sign = "p" if float(value) >= 0.0 else "m"
    return f"{prefix}_{sign}{abs(float(value)):.3f}".replace(".", "p")
