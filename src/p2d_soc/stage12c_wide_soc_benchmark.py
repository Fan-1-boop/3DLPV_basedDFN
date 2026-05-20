"""Stage 12C wide-operating-condition SOC benchmark with 2RC ECM+EKF."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybamm
from scipy.optimize import curve_fit

from p2d_soc.lpv import load_lpv_model
from p2d_soc.global_lpv_residual import load_global_lpv_residual_voltage_model
from p2d_soc.global_lpv_sid import load_global_lpv_sid_residual_voltage_model
from p2d_soc.soc_estimator import (
    LPVSOCObserver,
    LPVSOCObserverConfig,
    ThermalLPVSOCObserver,
)
from p2d_soc.thermal_lpv_ekf import (
    ThermalLPVEKFConfig,
    ThermalLPVEKFSOCObserver,
)
from p2d_soc.thermal import extract_thermal_outputs, solve_thermal_profile
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.time_domain_validation import (
    ProfileSignal,
    build_profile_signal,
    coulomb_count_soc,
)


METHOD_COLOURS = {
    "coulomb_integral_baseline": "#5a5a5a",
    "ecm_2rc_ekf": "#d17a22",
    "isothermal_voltage_observer": "#c75146",
    "thermal_voltage_observer": "#2c6fbb",
    "thermal_voltage_ekf_observer": "#0f8c8c",
    "thermal_voltage_ekf_capacity_observer": "#138f5a",
    "thermal_voltage_ekf_temperature_observer": "#7a68a6",
    "thermal_voltage_ekf_dynamic_observer": "#b45f06",
    "thermal_voltage_ekf_dynamic_guarded_observer": "#6f4a1e",
    "thermal_voltage_ekf_dynamic_conservative_observer": "#8a4b08",
    "thermal_voltage_ekf_dynamic_wide_observer": "#c27f2a",
    "global_lpv_residual_observer": "#4b8f3a",
    "global_lpv_sid_residual_observer": "#7b5fb2",
    "global_lpv_sid_strict_residual_observer": "#9467bd",
}

THERMAL_EKF_METHODS = {
    "thermal_voltage_ekf_observer",
    "thermal_voltage_ekf_capacity_observer",
    "thermal_voltage_ekf_temperature_observer",
    "thermal_voltage_ekf_dynamic_observer",
    "thermal_voltage_ekf_dynamic_guarded_observer",
    "thermal_voltage_ekf_dynamic_conservative_observer",
    "thermal_voltage_ekf_dynamic_wide_observer",
}

MIN_DYNAMIC_CURRENT_A = 0.05
MIN_DYNAMIC_VOLTAGE_RANGE_V = 1.0e-5


@dataclass(frozen=True)
class WideBenchmarkCase:
    """One Stage 12C benchmark case."""

    suite: str
    profile_name: str
    temperature_c: float
    initial_soc_error: float
    observer_temperature_bias_k: float
    voltage_noise_std_v: float
    current_bias_c_rate: float
    capacity_scale: float
    lli_initial_soc_offset: float
    resistance_scale: float
    fidelity_name: str
    solver_name: str

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + 273.15

    @property
    def case_id(self) -> str:
        parts = [
            self.suite,
            self.profile_name,
            temperature_tag(self.temperature_k),
            signed_tag(self.initial_soc_error, "err"),
        ]
        if abs(self.observer_temperature_bias_k) > 0.0:
            parts.append(signed_tag(self.observer_temperature_bias_k, "tbias"))
        if abs(self.voltage_noise_std_v) > 0.0:
            parts.append(value_tag(self.voltage_noise_std_v, "vnoise"))
        if abs(self.current_bias_c_rate) > 0.0:
            parts.append(signed_tag(self.current_bias_c_rate, "ibias"))
        if self.suite == "aging_stress":
            parts.extend(
                [
                    value_tag(self.capacity_scale, "cap"),
                    signed_tag(self.lli_initial_soc_offset, "lli"),
                    value_tag(self.resistance_scale, "r"),
                ]
            )
        parts.append(self.fidelity_name)
        return "_".join(parts)


@dataclass(frozen=True)
class ECM2RCParameterTable:
    """SOC/temperature-scheduled 2RC Thevenin parameter table."""

    soc_grid: np.ndarray
    temperature_k_grid: np.ndarray
    ocv_v: np.ndarray
    r0_ohm: np.ndarray
    r1_ohm: np.ndarray
    c1_f: np.ndarray
    r2_ohm: np.ndarray
    c2_f: np.ndarray
    nominal_capacity_ah: float
    metadata: dict[str, Any]

    @property
    def tau1_s(self) -> np.ndarray:
        return self.r1_ohm * self.c1_f

    @property
    def tau2_s(self) -> np.ndarray:
        return self.r2_ohm * self.c2_f

    def parameters_at(self, soc: float, temperature_k: float) -> dict[str, Any]:
        weights = interpolation_weights_2d(
            x_grid=self.soc_grid,
            y_grid=self.temperature_k_grid,
            x=float(soc),
            y=float(temperature_k),
        )
        return {
            "ocv_v": interpolate_2d(self.ocv_v, weights),
            "r0_ohm": interpolate_2d(self.r0_ohm, weights),
            "r1_ohm": interpolate_2d(self.r1_ohm, weights),
            "c1_f": interpolate_2d(self.c1_f, weights),
            "r2_ohm": interpolate_2d(self.r2_ohm, weights),
            "c2_f": interpolate_2d(self.c2_f, weights),
            "tau1_s": interpolate_2d(self.tau1_s, weights),
            "tau2_s": interpolate_2d(self.tau2_s, weights),
            "soc_clipped": bool(weights["x_clipped"]),
            "temperature_clipped": bool(weights["y_clipped"]),
        }

    def voltage(self, soc: float, v_rc1: float, v_rc2: float, current_a: float, temperature_k: float) -> float:
        p = self.parameters_at(soc, temperature_k)
        return float(p["ocv_v"] - float(current_a) * p["r0_ohm"] - v_rc1 - v_rc2)


class ECM2RCEKF:
    """2RC Thevenin equivalent-circuit SOC estimator with EKF correction."""

    def __init__(
        self,
        *,
        parameter_table: ECM2RCParameterTable,
        config: dict[str, Any],
    ) -> None:
        self.table = parameter_table
        self.config = config
        ekf = config["ecm_2rc"]["ekf"]
        self.process_noise = np.diag(np.asarray(ekf["process_noise_diag"], dtype=float))
        measurement_std = float(ekf["measurement_noise_v"])
        self.measurement_noise_var = measurement_std * measurement_std
        self.initial_cov_diag = np.asarray(ekf["initial_cov_diag"], dtype=float)
        self.slope_step_soc = float(ekf["slope_step_soc"])
        self.soc_min = float(ekf["soc_bounds"][0])
        self.soc_max = float(ekf["soc_bounds"][1])
        self.capacity_ah = float(parameter_table.nominal_capacity_ah) * float(
            ekf.get("nominal_capacity_scale", 1.0)
        )
        self.reset(initial_soc=0.5, initial_current_a=0.0)

    def reset(self, *, initial_soc: float, initial_current_a: float) -> None:
        self.x = np.asarray(
            [np.clip(float(initial_soc), self.soc_min, self.soc_max), 0.0, 0.0],
            dtype=float,
        )
        self.p_cov = np.diag(self.initial_cov_diag)
        self.previous_current_a = float(initial_current_a)
        self._has_previous_current = True
        self.parameter_clip_count = 0
        self.step_count = 0

    def step(
        self,
        *,
        current_a: float,
        measured_voltage_v: float,
        temperature_k: float,
        dt_s: float,
    ) -> dict[str, Any]:
        current = float(current_a)
        dt = float(dt_s)
        if dt < 0.0:
            raise ValueError("dt_s must be non-negative")
        average_current = 0.5 * (self.previous_current_a + current)
        predicted, f_jacobian, clip_increment = self._predict_state(
            current_a=current,
            average_current_a=average_current,
            temperature_k=float(temperature_k),
            dt_s=dt,
        )
        p_pred = f_jacobian @ self.p_cov @ f_jacobian.T + self.process_noise
        voltage_pred = self._voltage_for_state(predicted, current, float(temperature_k))
        h_jacobian = self._measurement_jacobian(predicted, current, float(temperature_k))
        innovation = float(measured_voltage_v) - voltage_pred
        innovation_cov = h_jacobian @ p_pred @ h_jacobian.T
        s_value = float(innovation_cov[0, 0] + self.measurement_noise_var)
        if not np.isfinite(s_value) or s_value <= 0.0:
            kalman_gain = np.zeros((3, 1), dtype=float)
            updated = predicted.copy()
            p_new = p_pred
        else:
            kalman_gain = (p_pred @ h_jacobian.T) / s_value
            updated = predicted + (kalman_gain.reshape(3) * innovation)
            identity = np.eye(3)
            kh = kalman_gain @ h_jacobian
            p_new = (identity - kh) @ p_pred @ (identity - kh).T + (
                kalman_gain @ kalman_gain.T
            ) * self.measurement_noise_var

        soc_before_clip = float(updated[0])
        updated[0] = np.clip(updated[0], self.soc_min, self.soc_max)
        soc_clipped = bool(updated[0] != soc_before_clip)
        self.parameter_clip_count += int(clip_increment)
        self.x = updated
        self.p_cov = symmetrize_covariance(p_new)
        self.previous_current_a = current
        self.step_count += 1
        covariance_trace = float(np.trace(self.p_cov))
        diverged = bool(
            not np.all(np.isfinite(self.x))
            or not np.all(np.isfinite(self.p_cov))
            or covariance_trace > float(self.config["validation"]["ekf_max_cov_trace_warn"])
        )
        return {
            "soc_hat": float(self.x[0]),
            "soc_pred": float(predicted[0]),
            "soc_pred_unclipped": float(predicted[0]),
            "soc_correction": float(self.x[0] - predicted[0]),
            "soc_correction_enabled": bool(not diverged),
            "soc_correction_disabled_reason": "enabled" if not diverged else "ekf_diverged",
            "voltage_pred_v": float(voltage_pred),
            "measured_voltage_v": float(measured_voltage_v),
            "voltage_residual_v": float(innovation),
            "filtered_residual_v": float(innovation),
            "baseline_slope_v_per_soc": float(h_jacobian[0, 0]),
            "scheduled_c_rate": float(current / self.capacity_ah),
            "actual_c_rate": float(current / self.capacity_ah),
            "bias_current_slow_a": float(current),
            "delta_current_a": 0.0,
            "lpv_clip_count": 0,
            "temperature_clip_count": 0,
            "ecm_parameter_clip_count": int(self.parameter_clip_count),
            "ekf_cov_trace": covariance_trace,
            "ekf_innovation_v": float(innovation),
            "ekf_gain_soc": float(kalman_gain[0, 0]) if kalman_gain.size else 0.0,
            "ekf_diverged": diverged,
            "step_count": int(self.step_count),
            "soc_clipped": soc_clipped,
        }

    def _predict_state(
        self,
        *,
        current_a: float,
        average_current_a: float,
        temperature_k: float,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        params = self.table.parameters_at(float(self.x[0]), temperature_k)
        clip_increment = int(params["soc_clipped"]) + int(params["temperature_clipped"])
        tau1 = max(float(params["tau1_s"]), 1.0e-9)
        tau2 = max(float(params["tau2_s"]), 1.0e-9)
        a1 = math.exp(-dt_s / tau1) if dt_s > 0.0 else 1.0
        a2 = math.exp(-dt_s / tau2) if dt_s > 0.0 else 1.0
        r1 = max(float(params["r1_ohm"]), 0.0)
        r2 = max(float(params["r2_ohm"]), 0.0)
        predicted = self.x.copy()
        predicted[0] = predicted[0] - average_current_a * dt_s / (3600.0 * self.capacity_ah)
        predicted[0] = np.clip(predicted[0], self.soc_min, self.soc_max)
        predicted[1] = a1 * predicted[1] + r1 * (1.0 - a1) * current_a
        predicted[2] = a2 * predicted[2] + r2 * (1.0 - a2) * current_a
        f_jacobian = np.diag([1.0, a1, a2])
        return predicted, f_jacobian, clip_increment

    def _voltage_for_state(self, state: np.ndarray, current_a: float, temperature_k: float) -> float:
        return self.table.voltage(
            soc=float(state[0]),
            v_rc1=float(state[1]),
            v_rc2=float(state[2]),
            current_a=float(current_a),
            temperature_k=float(temperature_k),
        )

    def _measurement_jacobian(
        self,
        state: np.ndarray,
        current_a: float,
        temperature_k: float,
    ) -> np.ndarray:
        low = max(self.soc_min, float(state[0]) - self.slope_step_soc)
        high = min(self.soc_max, float(state[0]) + self.slope_step_soc)
        if high <= low:
            dv_dsoc = 0.0
        else:
            state_low = state.copy()
            state_high = state.copy()
            state_low[0] = low
            state_high[0] = high
            dv_dsoc = (
                self._voltage_for_state(state_high, current_a, temperature_k)
                - self._voltage_for_state(state_low, current_a, temperature_k)
            ) / (high - low)
        return np.asarray([[float(dv_dsoc), -1.0, -1.0]], dtype=float)


def build_benchmark_cases(
    *,
    config: dict[str, Any],
    run_set: str,
    suite: str,
    profile: str,
    temperature_c: str,
    fidelity_override: str | None,
    solver_override: str | None,
) -> list[WideBenchmarkCase]:
    """Expand configured Stage 12C suites into concrete cases."""

    run_config = config["benchmark"][run_set]
    fidelity_name = fidelity_override or str(run_config["fidelity"])
    solver_name = solver_override or str(run_config["solver"])
    suite_names = [str(item) for item in run_config["suites"]]
    if suite != "all":
        if suite not in suite_names:
            raise KeyError(f"Suite {suite!r} is not enabled for run set {run_set!r}")
        suite_names = [suite]
    cases: list[WideBenchmarkCase] = []
    for suite_name in suite_names:
        suite_config = run_config[suite_name]
        profiles = selected_strings(profile, suite_config["profiles"])
        temperatures = selected_floats(temperature_c, suite_config["temperature_c"])
        initial_errors = [float(item) for item in suite_config["initial_soc_errors"]]
        if suite_name in ("fresh_main", "temperature_bias"):
            for profile_name in profiles:
                for temp_c in temperatures:
                    for init_error in initial_errors:
                        for temp_bias in suite_config["observer_temperature_bias_k"]:
                            cases.append(
                                WideBenchmarkCase(
                                    suite=suite_name,
                                    profile_name=profile_name,
                                    temperature_c=float(temp_c),
                                    initial_soc_error=float(init_error),
                                    observer_temperature_bias_k=float(temp_bias),
                                    voltage_noise_std_v=0.0,
                                    current_bias_c_rate=0.0,
                                    capacity_scale=1.0,
                                    lli_initial_soc_offset=0.0,
                                    resistance_scale=1.0,
                                    fidelity_name=fidelity_name,
                                    solver_name=solver_name,
                                )
                            )
        elif suite_name == "sensor_bias":
            for profile_name in profiles:
                for temp_c in temperatures:
                    for init_error in initial_errors:
                        for noise_std in suite_config["voltage_noise_std_v"]:
                            for current_bias in suite_config["current_bias_c_rate"]:
                                cases.append(
                                    WideBenchmarkCase(
                                        suite=suite_name,
                                        profile_name=profile_name,
                                        temperature_c=float(temp_c),
                                        initial_soc_error=float(init_error),
                                        observer_temperature_bias_k=0.0,
                                        voltage_noise_std_v=float(noise_std),
                                        current_bias_c_rate=float(current_bias),
                                        capacity_scale=1.0,
                                        lli_initial_soc_offset=0.0,
                                        resistance_scale=1.0,
                                        fidelity_name=fidelity_name,
                                        solver_name=solver_name,
                                    )
                                )
        elif suite_name == "aging_stress":
            for profile_name in profiles:
                for temp_c in temperatures:
                    for init_error in initial_errors:
                        for capacity_scale in suite_config["capacity_scale"]:
                            for lli_offset in suite_config["lli_initial_soc_offset"]:
                                for resistance_scale in suite_config["resistance_scale"]:
                                    cases.append(
                                        WideBenchmarkCase(
                                            suite=suite_name,
                                            profile_name=profile_name,
                                            temperature_c=float(temp_c),
                                            initial_soc_error=float(init_error),
                                            observer_temperature_bias_k=0.0,
                                            voltage_noise_std_v=0.0,
                                            current_bias_c_rate=0.0,
                                            capacity_scale=float(capacity_scale),
                                            lli_initial_soc_offset=float(lli_offset),
                                            resistance_scale=float(resistance_scale),
                                            fidelity_name=fidelity_name,
                                            solver_name=solver_name,
                                        )
                                    )
        else:
            raise KeyError(f"Unsupported Stage 12C suite: {suite_name}")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        duplicates = sorted({case_id for case_id in case_ids if case_ids.count(case_id) > 1})
        raise ValueError(f"Duplicate Stage 12C case ids: {duplicates}")
    return cases


def run_wide_benchmark(
    *,
    cases: list[WideBenchmarkCase],
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    write_trace: bool,
    write_figures: bool,
    force_recalibration: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    """Run Stage 12C and write CSV, JSON, markdown, and figures."""

    paths = output_paths(config=config, repo_root=repo_root, run_set=run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    parameter_values = pybamm.ParameterValues(str(stage10_config["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    configured_methods = set(str(method) for method in config["methods"])
    ecm_params = None
    if "ecm_2rc_ekf" in configured_methods:
        ecm_params = load_or_calibrate_ecm_parameters(
            config=config,
            stage10_config=stage10_config,
            repo_root=repo_root,
            nominal_capacity_ah=nominal_capacity_ah,
            force_recalibration=force_recalibration,
    )
    rows: list[dict[str, Any]] = []
    dynamic_gain_diagnostic_rows: list[dict[str, Any]] = []
    trace_paths: dict[str, Path] = {}
    for case in cases:
        print(f"Running stage 12C case: {case.case_id}")
        try:
            case_rows, trace_path, case_dynamic_gain_rows = run_benchmark_case(
                case=case,
                config=config,
                stage10_config=stage10_config,
                stage7_config=stage7_config,
                nominal_capacity_ah=nominal_capacity_ah,
                ecm_params=ecm_params,
                repo_root=repo_root,
                data_dir=paths["data_dir"],
                report_dir=paths["report_dir"],
                write_trace=write_trace,
            )
            rows.extend(case_rows)
            dynamic_gain_diagnostic_rows.extend(case_dynamic_gain_rows)
            if trace_path is not None:
                trace_paths[case.case_id] = trace_path
        except Exception as exc:
            print(f"Failed Stage 12C case {case.case_id}: {type(exc).__name__}: {exc}")
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": case.case_id,
                    "suite": case.suite,
                    "profile": case.profile_name,
                    "method": "all",
                    "success": False,
                    "fidelity": case.fidelity_name,
                    "truth_temperature_c": float(case.temperature_c),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    frame = pd.DataFrame(rows)
    csv_path = paths["report_dir"] / "summary.csv"
    frame.to_csv(csv_path, index=False)
    dynamic_gain_outputs = write_dynamic_gain_diagnostics(
        diagnostic_rows=dynamic_gain_diagnostic_rows,
        summary_rows=frame,
        config=config,
        report_dir=paths["report_dir"],
        repo_root=repo_root,
        run_set=run_set,
    )
    figure_paths: dict[str, list[Path]] = {"trace": [], "summary": [], "ecm": []}
    if write_figures and not frame.empty:
        if write_trace:
            figure_paths["trace"] = write_selected_trace_figures(
                cases=cases,
                rows=frame,
                trace_paths=trace_paths,
                figure_dir=paths["figure_dir"],
                config=config,
                run_set=run_set,
            )
        figure_paths["summary"] = write_summary_figures(
            rows=frame,
            figure_dir=paths["figure_dir"],
            config=config,
        )
        if ecm_params is not None:
            figure_paths["ecm"] = write_ecm_parameter_figures(
                ecm_params=ecm_params,
                figure_dir=paths["figure_dir"] / "ecm_parameters",
                dpi=int(config["figures"].get("dpi", 180)),
            )
    method_summary, suite_summary, pair_summary = build_summaries(frame)
    report_path = write_markdown_report(
        rows=frame,
        method_summary=method_summary,
        suite_summary=suite_summary,
        pair_summary=pair_summary,
        ecm_params=ecm_params,
        figure_paths=figure_paths,
        dynamic_gain_report_path=dynamic_gain_outputs.get("report_path"),
        run_set=run_set,
        report_dir=paths["report_dir"],
    )
    json_path = paths["report_dir"] / "summary.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_set": run_set,
        "row_count": int(len(rows)),
        "case_count": int(len(cases)),
        "failed_case_count": int(sum(not bool(row.get("success", False)) for row in rows)),
        "config": config,
        "ecm_parameter_metadata": ecm_params.metadata if ecm_params is not None else {},
        "method_summary": method_summary,
        "suite_summary": suite_summary,
        "pair_summary": pair_summary,
        "dynamic_gain_diagnostics": dynamic_gain_outputs.get("summary", {}),
        "output_files": {
            "summary_csv": relpath(csv_path, repo_root),
            "summary_json": relpath(json_path, repo_root),
            "benchmark_report": relpath(report_path, repo_root),
            "dynamic_gain_clip_diagnostics_csv": relpath(
                dynamic_gain_outputs.get("case_csv"),
                repo_root,
            ),
            "dynamic_gain_clip_group_summary_csv": relpath(
                dynamic_gain_outputs.get("group_csv"),
                repo_root,
            ),
            "dynamic_gain_clip_report": relpath(
                dynamic_gain_outputs.get("report_path"),
                repo_root,
            ),
            "trace_figures": [relpath(path, repo_root) for path in figure_paths["trace"]],
            "summary_figures": [
                relpath(path, repo_root)
                for group in ("summary", "ecm")
                for path in figure_paths[group]
            ],
        },
        "rows": rows,
    }
    json_path.write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "summary_csv": relpath(csv_path, repo_root),
        "summary_json": relpath(json_path, repo_root),
        "benchmark_report": relpath(report_path, repo_root),
        "dynamic_gain_clip_diagnostics_csv": relpath(
            dynamic_gain_outputs.get("case_csv"),
            repo_root,
        ),
        "dynamic_gain_clip_group_summary_csv": relpath(
            dynamic_gain_outputs.get("group_csv"),
            repo_root,
        ),
        "dynamic_gain_clip_report": relpath(
            dynamic_gain_outputs.get("report_path"),
            repo_root,
        ),
        "row_count": int(len(rows)),
        "case_count": int(len(cases)),
        "failed_case_count": int(sum(not bool(row.get("success", False)) for row in rows)),
        "trace_figure_count": len(figure_paths["trace"]),
        "summary_figure_count": len(figure_paths["summary"]) + len(figure_paths["ecm"]),
    }


def run_benchmark_case(
    *,
    case: WideBenchmarkCase,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    nominal_capacity_ah: float,
    ecm_params: ECM2RCParameterTable | None,
    repo_root: Path,
    data_dir: Path,
    report_dir: Path,
    write_trace: bool,
) -> tuple[list[dict[str, Any]], Path | None, list[dict[str, Any]]]:
    """Run one case across all configured Stage 12C methods."""

    signal = build_signal(
        profile_name=case.profile_name,
        config=config,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    truth = load_or_build_truth(
        case=case,
        signal=signal,
        config=config,
        stage10_config=stage10_config,
        stage7_config=stage7_config,
        repo_root=repo_root,
        data_dir=data_dir,
        report_dir=report_dir,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    initial_soc_estimate = float(
        np.clip(
            signal.initial_soc + case.initial_soc_error,
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    observer_current_a = signal.current_a + case.current_bias_c_rate * nominal_capacity_ah
    observer_c_rate = observer_current_a / nominal_capacity_ah
    measured_voltage_v = apply_voltage_noise(
        voltage_v=truth["measured_voltage_v"],
        case=case,
        seed=int(config["truth"]["noise_seed"]),
    )
    observer_temperature_k = truth["cell_temperature_k"] + case.observer_temperature_bias_k
    open_loop_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=observer_current_a,
            initial_soc=initial_soc_estimate,
            nominal_capacity_ah=nominal_capacity_ah * observer_config.capacity_scale,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    traces: dict[str, dict[str, np.ndarray] | None] = {
        "coulomb_integral_baseline": None,
    }
    methods = set(str(method) for method in config["methods"])
    if "ecm_2rc_ekf" in methods:
        if ecm_params is None:
            raise ValueError("ecm_2rc_ekf was requested but ECM parameters are unavailable")
        traces["ecm_2rc_ekf"] = run_ecm_ekf_trace(
            parameter_table=ecm_params,
            config=config,
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "isothermal_voltage_observer" in methods:
        lpv_model = load_lpv_model(repo_root / config["input"]["isothermal_lpv_model_dir"])
        apply_online_settings(lpv_model, stage7_config, config)
        traces["isothermal_voltage_observer"] = run_voltage_observer_trace(
            observer=LPVSOCObserver(lpv_model=lpv_model, config=observer_config),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "thermal_voltage_observer" in methods:
        thermal_model = load_thermal_lpv_model(repo_root / config["input"]["thermal_lpv_model_dir"])
        apply_online_settings(thermal_model, stage7_config, config)
        traces["thermal_voltage_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=thermal_model,
                config=observer_config,
            ),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )
    for method in sorted(methods.intersection(THERMAL_EKF_METHODS)):
        thermal_ekf_model = load_thermal_lpv_model(
            repo_root / config["input"]["thermal_lpv_model_dir"]
        )
        apply_online_settings(thermal_ekf_model, stage7_config, config)
        traces[method] = run_thermal_observer_trace(
            observer=ThermalLPVEKFSOCObserver(
                thermal_lpv_model=thermal_ekf_model,
                observer_config=observer_config,
                ekf_config=ThermalLPVEKFConfig.from_dict(
                    thermal_lpv_ekf_config_for_method(config, method)
                ),
            ),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_residual_observer" in methods:
        global_model = load_global_lpv_residual_voltage_model(
            residual_model_dir=repo_root / config["input"]["global_lpv_residual_model_dir"],
            thermal_lpv_model_dir=repo_root / config["input"]["thermal_lpv_model_dir"],
        )
        apply_online_settings(global_model, stage7_config, config)
        traces["global_lpv_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_model,
                config=observer_config,
            ),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_sid_residual_observer" in methods:
        global_sid_model = load_global_lpv_sid_residual_voltage_model(
            residual_model_dir=repo_root
            / config["input"]["global_lpv_sid_residual_model_dir"],
            thermal_lpv_model_dir=repo_root / config["input"]["thermal_lpv_model_dir"],
        )
        apply_online_settings(global_sid_model, stage7_config, config)
        traces["global_lpv_sid_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_sid_model,
                config=observer_config,
            ),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )
    if "global_lpv_sid_strict_residual_observer" in methods:
        global_sid_strict_model = load_global_lpv_sid_residual_voltage_model(
            residual_model_dir=repo_root
            / config["input"]["global_lpv_sid_strict_residual_model_dir"],
            thermal_lpv_model_dir=repo_root / config["input"]["thermal_lpv_model_dir"],
        )
        apply_online_settings(global_sid_strict_model, stage7_config, config)
        traces["global_lpv_sid_strict_residual_observer"] = run_thermal_observer_trace(
            observer=ThermalLPVSOCObserver(
                thermal_lpv_model=global_sid_strict_model,
                config=observer_config,
            ),
            time_s=signal.time_s,
            current_a=observer_current_a,
            measured_voltage_v=measured_voltage_v,
            temperature_k=observer_temperature_k,
            initial_soc_estimate=initial_soc_estimate,
        )

    trace_path = None
    if write_trace:
        trace_path = write_case_trace(
            case=case,
            signal=signal,
            truth=truth,
            observer_current_a=observer_current_a,
            observer_c_rate=observer_c_rate,
            observer_temperature_k=observer_temperature_k,
            measured_voltage_v=measured_voltage_v,
            open_loop_soc=open_loop_soc,
            traces=traces,
            data_dir=data_dir,
        )

    dynamic_gain_diagnostic_rows = compute_dynamic_gain_case_diagnostics(
        case=case,
        config=config,
        signal=signal,
        truth=truth,
        traces=traces,
    )

    rows = []
    for method in config["methods"]:
        method = str(method)
        trace = traces.get(method)
        rows.append(
            {
                "case_id": case.case_id,
                "suite": case.suite,
                "profile": case.profile_name,
                "method": method,
                "success": True,
                "fidelity": case.fidelity_name,
                "solver": case.solver_name,
                "truth_source": truth["truth_source"],
                "fresh_truth_type": config["truth"]["fresh_type"],
                "aging_truth_type": config["truth"]["aging_type"]
                if case.suite == "aging_stress"
                else "",
                "truth_temperature_c": float(case.temperature_c),
                "truth_temperature_k": float(case.temperature_k),
                "observer_temperature_bias_k": float(case.observer_temperature_bias_k),
                "voltage_noise_std_v": float(case.voltage_noise_std_v),
                "current_bias_c_rate": float(case.current_bias_c_rate),
                "capacity_scale": float(case.capacity_scale),
                "lli_initial_soc_offset": float(case.lli_initial_soc_offset),
                "resistance_scale": float(case.resistance_scale),
                "initial_soc_error_requested": float(case.initial_soc_error),
                "initial_soc_estimate": float(initial_soc_estimate),
                "true_initial_soc": float(truth["true_soc"][0]),
                "nominal_initial_soc": float(signal.soc[0]),
                "voltage_limit_event_hit": bool(
                    truth["metadata"].get("voltage_limit_event_hit", False)
                ),
                "temperature_min_k": float(np.min(truth["cell_temperature_k"])),
                "temperature_max_k": float(np.max(truth["cell_temperature_k"])),
                "temperature_rise_k": float(
                    np.max(truth["cell_temperature_k"]) - case.temperature_k
                ),
                "trace_csv": relpath(trace_path, repo_root) if trace_path else "",
                **compute_metrics(
                    true_soc=truth["true_soc"],
                    nominal_soc=signal.soc,
                    measured_voltage_v=measured_voltage_v,
                    open_loop_soc=open_loop_soc,
                    trace=trace,
                    observer_config=observer_config,
                    config=config,
                ),
            }
        )
    return rows, trace_path, dynamic_gain_diagnostic_rows


def load_or_build_truth(
    *,
    case: WideBenchmarkCase,
    signal: ProfileSignal,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
    data_dir: Path,
    report_dir: Path,
    nominal_capacity_ah: float,
) -> dict[str, Any]:
    """Load or solve fresh DFN truth, then optionally synthesize aging mismatch."""

    fresh_truth = load_or_solve_fresh_truth(
        case=case,
        signal=signal,
        config=config,
        stage10_config=stage10_config,
        repo_root=repo_root,
        data_dir=data_dir,
        report_dir=report_dir,
    )
    if case.suite != "aging_stress":
        return {
            **fresh_truth,
            "true_soc": np.asarray(signal.soc, dtype=float),
            "measured_voltage_v": fresh_truth["voltage_v"],
            "noiseless_voltage_v": fresh_truth["voltage_v"],
        }

    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    true_initial_soc = float(
        np.clip(
            signal.initial_soc + case.lli_initial_soc_offset,
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    true_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=signal.current_a,
            initial_soc=true_initial_soc,
            nominal_capacity_ah=nominal_capacity_ah * case.capacity_scale,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    measured_voltage_v = synthesize_aged_voltage(
        signal=signal,
        true_soc=true_soc,
        temperature_k=fresh_truth["cell_temperature_k"],
        case=case,
        config=config,
        stage7_config=stage7_config,
        repo_root=repo_root,
    )
    return {
        **fresh_truth,
        "truth_source": "synthetic_aging_lpv_on_stage12c_temperature",
        "true_soc": true_soc,
        "measured_voltage_v": measured_voltage_v,
        "noiseless_voltage_v": measured_voltage_v,
    }


def load_or_solve_fresh_truth(
    *,
    case: WideBenchmarkCase,
    signal: ProfileSignal,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    repo_root: Path,
    data_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Load Stage 12C truth cache or solve a Chen2020 lumped-thermal DFN."""

    token = f"{case.profile_name}_{temperature_tag(case.temperature_k)}_{case.fidelity_name}"
    truth_dir = data_dir / "truth_cache"
    truth_report_dir = report_dir / "truth_cache"
    truth_dir.mkdir(parents=True, exist_ok=True)
    truth_report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = truth_dir / f"{token}.csv"
    metadata_path = truth_report_dir / f"{token}_metadata.json"
    signal_hash = profile_signal_sha256(signal)
    if bool(config["truth"].get("cache_truth", True)) and csv_path.exists():
        frame = pd.read_csv(csv_path)
        time_s = np.asarray(frame["time_s"], dtype=float)
        if time_s.shape == signal.time_s.shape and np.allclose(time_s, signal.time_s):
            metadata = read_json(metadata_path) if metadata_path.exists() else {}
            cached_hash = str(metadata.get("profile_signal_sha256", ""))
            voltage_v = np.asarray(frame["dfn_voltage_v"], dtype=float)
            if cached_hash and cached_hash != signal_hash:
                print(f"Stage 12C truth cache profile hash changed; rebuilding {csv_path.name}")
            elif truth_response_is_degenerate(signal=signal, voltage_v=voltage_v):
                print(f"Stage 12C truth cache has degenerate voltage response; rebuilding {csv_path.name}")
            else:
                return {
                    "truth_source": "stage12c_truth_cache",
                    "voltage_v": voltage_v,
                    "cell_temperature_k": np.asarray(frame["cell_temperature_k"], dtype=float),
                    "ambient_temperature_k": np.asarray(frame["ambient_temperature_k"], dtype=float),
                    "metadata": metadata.get("dfn", metadata),
                }
        else:
            print(f"Stage 12C truth cache timebase changed; rebuilding {csv_path.name}")

    solution, metadata = solve_thermal_profile(
        signal=signal,
        config=stage10_config,
        fidelity_name=case.fidelity_name,
        solver_name=case.solver_name,
        ambient_temperature_k=case.temperature_k,
    )
    if not metadata["timebase_aligned"]:
        raise ValueError(f"Thermal truth timebase is not aligned for {case.case_id}")
    outputs = extract_thermal_outputs(
        solution,
        signal.time_s,
        ambient_temperature_k=case.temperature_k,
    )
    if truth_response_is_degenerate(signal=signal, voltage_v=outputs["voltage_v"]):
        raise ValueError(
            "Thermal truth response is degenerate: the current profile contains "
            "nonzero current but DFN terminal voltage is effectively constant. "
            "This usually indicates a solver/input-discontinuity issue."
        )
    frame = pd.DataFrame(
        {
            "time_s": signal.time_s,
            "current_a": signal.current_a,
            "c_rate": signal.c_rate,
            "soc_coulomb_counted": signal.soc,
            "segment_id": signal.segment_id,
            "segment_kind": signal.segment_kind,
            "dfn_voltage_v": outputs["voltage_v"],
            "cell_temperature_k": outputs["cell_temperature_k"],
            "ambient_temperature_k": outputs["ambient_temperature_k"],
        }
    )
    frame.to_csv(csv_path, index=False)
    metadata_payload = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "case": {
            "profile": case.profile_name,
            "temperature_c": case.temperature_c,
            "temperature_k": case.temperature_k,
            "fidelity": case.fidelity_name,
            "solver": case.solver_name,
        },
        "profile_signal_sha256": signal_hash,
        "dfn": metadata,
        "metrics": {
            "temperature_output_name": str(outputs["temperature_output_name"]),
            "voltage_limit_event_hit": bool(metadata.get("voltage_limit_event_hit", False)),
            "voltage_range_v": float(np.ptp(outputs["voltage_v"])),
            "max_abs_current_a": float(np.max(np.abs(signal.current_a))),
        },
    }
    metadata_path.write_text(json.dumps(json_sanitize(metadata_payload), indent=2), encoding="utf-8")
    return {
        "truth_source": "stage12c_solved_dfn",
        "voltage_v": np.asarray(outputs["voltage_v"], dtype=float),
        "cell_temperature_k": np.asarray(outputs["cell_temperature_k"], dtype=float),
        "ambient_temperature_k": np.asarray(outputs["ambient_temperature_k"], dtype=float),
        "metadata": metadata_payload["dfn"],
    }


def synthesize_aged_voltage(
    *,
    signal: ProfileSignal,
    true_soc: np.ndarray,
    temperature_k: np.ndarray,
    case: WideBenchmarkCase,
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
) -> np.ndarray:
    """Use the current fresh thermal LPV model to synthesize aging mismatch voltage."""

    model = load_thermal_lpv_model(repo_root / config["input"]["thermal_lpv_model_dir"])
    apply_online_settings(model, stage7_config, config)
    model.reset(
        initial_bias_current_a=float(signal.current_a[0]),
        initial_temperature_k=float(temperature_k[0]),
    )
    sample_dt = float(signal.time_s[1] - signal.time_s[0])
    voltage = np.empty_like(signal.time_s, dtype=float)
    for index, current in enumerate(signal.current_a):
        output = model.step(
            current_a=float(current),
            soc=float(true_soc[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=0.0 if index == 0 else sample_dt,
        )
        voltage[index] = float(output["baseline_voltage_v"]) + (
            case.resistance_scale * float(output["dynamic_voltage_v"])
        )
    return voltage


def load_or_calibrate_ecm_parameters(
    *,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    repo_root: Path,
    nominal_capacity_ah: float,
    force_recalibration: bool,
) -> ECM2RCParameterTable:
    """Load cached ECM parameters or fit them from HPPC-style DFN calibration traces."""

    calibration_config = config["ecm_2rc"]["calibration"]
    calibration_dir = repo_root / config["output"]["data_dir"] / "ecm_calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    fidelity = str(calibration_config["fidelity"])
    solver = str(calibration_config["solver"])
    param_path = calibration_dir / f"ecm_2rc_parameters_{fidelity}_{solver}.json"
    if param_path.exists() and not force_recalibration:
        cached = read_ecm_parameter_table(param_path)
        requested_soc = np.asarray(calibration_config["soc_grid"], dtype=float)
        requested_temp = np.asarray(calibration_config["temperature_c"], dtype=float) + 273.15
        if np.array_equal(cached.soc_grid, requested_soc) and np.array_equal(
            cached.temperature_k_grid,
            requested_temp,
        ):
            return cached
        print(f"ECM calibration grid changed; rebuilding {param_path.relative_to(repo_root)}")

    print(f"Calibrating 2RC ECM parameters: {param_path.relative_to(repo_root)}")
    soc_grid = np.asarray(calibration_config["soc_grid"], dtype=float)
    temperature_k_grid = np.asarray(calibration_config["temperature_c"], dtype=float) + 273.15
    nt = len(temperature_k_grid)
    ns = len(soc_grid)
    ocv_v = np.empty((nt, ns), dtype=float)
    r0_ohm = np.empty((nt, ns), dtype=float)
    r1_ohm = np.empty((nt, ns), dtype=float)
    c1_f = np.empty((nt, ns), dtype=float)
    r2_ohm = np.empty((nt, ns), dtype=float)
    c2_f = np.empty((nt, ns), dtype=float)
    fit_records: list[dict[str, Any]] = []
    for temp_index, temperature_k in enumerate(temperature_k_grid):
        for soc_index, soc in enumerate(soc_grid):
            signal = build_hppc_calibration_signal(
                soc=float(soc),
                temperature_k=float(temperature_k),
                config=config,
                nominal_capacity_ah=nominal_capacity_ah,
            )
            solution, metadata = solve_thermal_profile(
                signal=signal,
                config=stage10_config,
                fidelity_name=fidelity,
                solver_name=solver,
                ambient_temperature_k=float(temperature_k),
            )
            if not metadata["timebase_aligned"]:
                raise ValueError(f"ECM calibration timebase is not aligned for SOC={soc}, T={temperature_k}")
            outputs = extract_thermal_outputs(
                solution,
                signal.time_s,
                ambient_temperature_k=float(temperature_k),
            )
            fit = fit_2rc_hppc_response(
                time_s=signal.time_s,
                voltage_v=np.asarray(outputs["voltage_v"], dtype=float),
                current_a=signal.current_a,
                calibration_config=calibration_config,
                nominal_capacity_ah=nominal_capacity_ah,
            )
            ocv_v[temp_index, soc_index] = fit["ocv_v"]
            r0_ohm[temp_index, soc_index] = fit["r0_ohm"]
            r1_ohm[temp_index, soc_index] = fit["r1_ohm"]
            c1_f[temp_index, soc_index] = fit["c1_f"]
            r2_ohm[temp_index, soc_index] = fit["r2_ohm"]
            c2_f[temp_index, soc_index] = fit["c2_f"]
            fit_records.append(
                {
                    "soc": float(soc),
                    "temperature_k": float(temperature_k),
                    "temperature_c": float(temperature_k - 273.15),
                    **fit,
                    "dfn_voltage_limit_event_hit": bool(metadata.get("voltage_limit_event_hit", False)),
                }
            )
    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Chen2020 lumped-thermal DFN HPPC-style calibration profiles",
        "fidelity": fidelity,
        "solver": solver,
        "nominal_capacity_ah": float(nominal_capacity_ah),
        "fit_record_count": len(fit_records),
        "parameter_file": relpath(param_path, repo_root),
        "fit_records": fit_records,
    }
    table = ECM2RCParameterTable(
        soc_grid=soc_grid,
        temperature_k_grid=temperature_k_grid,
        ocv_v=ocv_v,
        r0_ohm=r0_ohm,
        r1_ohm=r1_ohm,
        c1_f=c1_f,
        r2_ohm=r2_ohm,
        c2_f=c2_f,
        nominal_capacity_ah=float(nominal_capacity_ah),
        metadata=metadata,
    )
    write_ecm_parameter_table(table, param_path)
    return table


def build_hppc_calibration_signal(
    *,
    soc: float,
    temperature_k: float,
    config: dict[str, Any],
    nominal_capacity_ah: float,
) -> ProfileSignal:
    """Build one short HPPC-style calibration pulse at a fixed initial SOC."""

    del temperature_k
    cal = config["ecm_2rc"]["calibration"]
    profile = {
        "description": "2RC ECM HPPC calibration pulse",
        "initial_soc": float(soc),
        "segments": [
            {"duration_s": float(cal["rest_before_s"]), "c_rate": 0.0},
            {"duration_s": float(cal["pulse_s"]), "c_rate": float(cal["pulse_c_rate"])},
            {"duration_s": float(cal["rest_after_s"]), "c_rate": 0.0},
        ],
    }
    return build_profile_signal(
        name=f"ecm_hppc_soc_{soc:.3f}",
        profile_config=profile,
        dt_s=float(config["sampling"]["dt_s"]),
        nominal_capacity_ah=nominal_capacity_ah,
        rest_c_rate_threshold=float(config["sampling"]["rest_c_rate_threshold"]),
    )


def fit_2rc_hppc_response(
    *,
    time_s: np.ndarray,
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    calibration_config: dict[str, Any],
    nominal_capacity_ah: float,
) -> dict[str, Any]:
    """Fit a 2RC Thevenin response from the discharge pulse part of an HPPC trace."""

    dt_s = float(np.median(np.diff(time_s)))
    rest_before_s = float(calibration_config["rest_before_s"])
    pulse_s = float(calibration_config["pulse_s"])
    start = int(round(rest_before_s / dt_s))
    stop = int(round((rest_before_s + pulse_s) / dt_s))
    pre_start = max(0, start - 5)
    ocv = float(np.mean(voltage_v[pre_start:start]))
    pulse_indices = np.arange(start + 1, stop + 1)
    pulse_indices = pulse_indices[pulse_indices < len(time_s)]
    if len(pulse_indices) < 4:
        raise ValueError("HPPC calibration pulse is too short for 2RC fitting")
    current = float(calibration_config["pulse_c_rate"]) * float(nominal_capacity_ah)
    if abs(current) <= 1.0e-12:
        raise ValueError("HPPC calibration current is zero")
    t = np.asarray(time_s[pulse_indices] - time_s[start], dtype=float)
    drop_per_amp = (ocv - np.asarray(voltage_v[pulse_indices], dtype=float)) / current
    min_r = float(calibration_config["min_resistance_ohm"])
    r_total = max(float(np.median(drop_per_amp[-min(5, len(drop_per_amp)) :])), 3.0 * min_r)
    first_drop = max(float(drop_per_amp[0]), min_r)
    r0 = float(np.clip(0.7 * first_drop, min_r, max(min_r, 0.8 * r_total)))
    target = np.maximum(drop_per_amp - r0, 0.0)
    fallback_tau1, fallback_tau2 = [float(item) for item in calibration_config["fallback_tau_s"]]
    fit_method = "curve_fit"
    try:
        initial_dynamic = max(r_total - r0, 2.0 * min_r)
        p0 = [
            max(0.4 * initial_dynamic, min_r),
            max(0.6 * initial_dynamic, min_r),
            fallback_tau1,
            fallback_tau2,
        ]
        tau_min, tau_max = [float(item) for item in calibration_config["fit_tau_bounds_s"]]
        upper_r = max(0.5, 5.0 * r_total)
        popt, _ = curve_fit(
            two_rc_drop_model,
            t,
            target,
            p0=p0,
            bounds=([min_r, min_r, tau_min, tau_min], [upper_r, upper_r, tau_max, tau_max]),
            maxfev=20000,
        )
        r1, r2, tau1, tau2 = [float(item) for item in popt]
        if tau1 > tau2:
            r1, r2 = r2, r1
            tau1, tau2 = tau2, tau1
    except Exception:
        fit_method = "fixed_tau_lstsq"
        tau1, tau2 = fallback_tau1, fallback_tau2
        basis = np.column_stack(
            [
                1.0 - np.exp(-t / max(tau1, 1.0e-9)),
                1.0 - np.exp(-t / max(tau2, 1.0e-9)),
            ]
        )
        coeffs, *_ = np.linalg.lstsq(basis, target, rcond=None)
        r1 = max(float(coeffs[0]), min_r)
        r2 = max(float(coeffs[1]), min_r)
    r1 = max(float(r1), min_r)
    r2 = max(float(r2), min_r)
    tau1 = max(float(tau1), float(calibration_config["fit_tau_bounds_s"][0]))
    tau2 = max(float(tau2), tau1 + 1.0e-6)
    min_c = float(calibration_config["min_capacitance_f"])
    c1 = max(tau1 / r1, min_c)
    c2 = max(tau2 / r2, min_c)
    fitted = r0 + two_rc_drop_model(t, r1, r2, tau1, tau2)
    residual = drop_per_amp - fitted
    return {
        "ocv_v": float(ocv),
        "r0_ohm": float(r0),
        "r1_ohm": float(r1),
        "c1_f": float(c1),
        "r2_ohm": float(r2),
        "c2_f": float(c2),
        "tau1_s": float(tau1),
        "tau2_s": float(tau2),
        "fit_method": fit_method,
        "fit_rmse_ohm": rmse(residual),
    }


def two_rc_drop_model(t_s: np.ndarray, r1: float, r2: float, tau1: float, tau2: float) -> np.ndarray:
    t = np.asarray(t_s, dtype=float)
    return r1 * (1.0 - np.exp(-t / max(float(tau1), 1.0e-9))) + r2 * (
        1.0 - np.exp(-t / max(float(tau2), 1.0e-9))
    )


def read_ecm_parameter_table(path: Path) -> ECM2RCParameterTable:
    payload = read_json(path)
    return ECM2RCParameterTable(
        soc_grid=np.asarray(payload["soc_grid"], dtype=float),
        temperature_k_grid=np.asarray(payload["temperature_k_grid"], dtype=float),
        ocv_v=np.asarray(payload["ocv_v"], dtype=float),
        r0_ohm=np.asarray(payload["r0_ohm"], dtype=float),
        r1_ohm=np.asarray(payload["r1_ohm"], dtype=float),
        c1_f=np.asarray(payload["c1_f"], dtype=float),
        r2_ohm=np.asarray(payload["r2_ohm"], dtype=float),
        c2_f=np.asarray(payload["c2_f"], dtype=float),
        nominal_capacity_ah=float(payload["nominal_capacity_ah"]),
        metadata=dict(payload.get("metadata", {})),
    )


def write_ecm_parameter_table(table: ECM2RCParameterTable, path: Path) -> None:
    payload = {
        "soc_grid": table.soc_grid.tolist(),
        "temperature_k_grid": table.temperature_k_grid.tolist(),
        "ocv_v": table.ocv_v.tolist(),
        "r0_ohm": table.r0_ohm.tolist(),
        "r1_ohm": table.r1_ohm.tolist(),
        "c1_f": table.c1_f.tolist(),
        "r2_ohm": table.r2_ohm.tolist(),
        "c2_f": table.c2_f.tolist(),
        "nominal_capacity_ah": float(table.nominal_capacity_ah),
        "metadata": table.metadata,
    }
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def run_ecm_ekf_trace(
    *,
    parameter_table: ECM2RCParameterTable,
    config: dict[str, Any],
    time_s: np.ndarray,
    current_a: np.ndarray,
    measured_voltage_v: np.ndarray,
    temperature_k: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the 2RC ECM+EKF reference estimator."""

    ekf = ECM2RCEKF(parameter_table=parameter_table, config=config)
    ekf.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(current_a[0]),
    )
    sample_dt = float(time_s[1] - time_s[0])
    records = []
    for index, current in enumerate(current_a):
        start = perf_counter()
        record = ekf.step(
            current_a=float(current),
            measured_voltage_v=float(measured_voltage_v[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=0.0 if index == 0 else sample_dt,
        )
        record["runtime_s"] = float(perf_counter() - start)
        records.append(record)
    return records_to_trace(records)


def run_voltage_observer_trace(
    *,
    observer: LPVSOCObserver,
    time_s: np.ndarray,
    current_a: np.ndarray,
    measured_voltage_v: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the isothermal voltage observer."""

    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(current_a[0]),
    )
    sample_dt = float(time_s[1] - time_s[0])
    records = []
    for index, current in enumerate(current_a):
        start = perf_counter()
        record = observer.step(
            current_a=float(current),
            measured_voltage_v=float(measured_voltage_v[index]),
            dt_s=0.0 if index == 0 else sample_dt,
        )
        record["runtime_s"] = float(perf_counter() - start)
        records.append(record)
    return records_to_trace(records)


def run_thermal_observer_trace(
    *,
    observer: ThermalLPVSOCObserver,
    time_s: np.ndarray,
    current_a: np.ndarray,
    measured_voltage_v: np.ndarray,
    temperature_k: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the temperature-scheduled LPV voltage observer."""

    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(current_a[0]),
        initial_temperature_k=float(temperature_k[0]),
    )
    sample_dt = float(time_s[1] - time_s[0])
    records = []
    for index, current in enumerate(current_a):
        start = perf_counter()
        record = observer.step(
            current_a=float(current),
            measured_voltage_v=float(measured_voltage_v[index]),
            temperature_k=float(temperature_k[index]),
            dt_s=0.0 if index == 0 else sample_dt,
        )
        record["runtime_s"] = float(perf_counter() - start)
        records.append(record)
    return records_to_trace(records)


def records_to_trace(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Convert observer step records to trace arrays."""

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
            trace[key] = np.asarray([str(value) for value in values], dtype="<U128")
    return trace


def compute_metrics(
    *,
    true_soc: np.ndarray,
    nominal_soc: np.ndarray,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    trace: dict[str, np.ndarray] | None,
    observer_config: LPVSOCObserverConfig,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute SOC, voltage, clip, and warning diagnostics."""

    if trace is None:
        estimated_soc = open_loop_soc
        voltage_residual = np.full_like(measured_voltage_v, np.nan, dtype=float)
        correction_disabled_fraction = np.nan
        lpv_clip_count = 0
        temperature_clip_count = 0
        ecm_parameter_clip_count = 0
        ekf_cov_trace = np.nan
        ekf_diverged = False
        ekf_fallback_count = 0
        ekf_state_limit_count = 0
        ekf_max_abs_voltage_bias_v = np.nan
        ekf_max_abs_temperature_bias_k = np.nan
        ekf_min_capacity_scale_hat = np.nan
        ekf_max_capacity_scale_hat = np.nan
        ekf_min_dynamic_gain = np.nan
        ekf_max_dynamic_gain = np.nan
        runtime_median_us = np.nan
        runtime_p95_us = np.nan
        voltage_available = False
    else:
        estimated_soc = np.asarray(trace["soc_hat"], dtype=float)
        voltage_residual = np.asarray(trace["voltage_residual_v"], dtype=float)
        runtime_s = np.asarray(trace.get("runtime_s", np.array([np.nan])), dtype=float)
        correction_disabled_fraction = float(
            np.mean(np.logical_not(trace["soc_correction_enabled"]))
        )
        lpv_clip_count = int(np.asarray(trace.get("lpv_clip_count", np.array([0])), dtype=int)[-1])
        temperature_clip_count = int(
            np.asarray(trace.get("temperature_clip_count", np.array([0])), dtype=int)[-1]
        )
        ecm_parameter_clip_count = int(
            np.asarray(trace.get("ecm_parameter_clip_count", np.array([0])), dtype=int)[-1]
        )
        ekf_cov_values = np.asarray(trace.get("ekf_cov_trace", np.array([np.nan])), dtype=float)
        ekf_cov_trace = finite_nanmax(ekf_cov_values)
        ekf_diverged = bool(np.any(np.asarray(trace.get("ekf_diverged", np.array([False])), dtype=bool)))
        ekf_fallback_count = int(
            np.asarray(trace.get("ekf_fallback_count", np.array([0])), dtype=int)[-1]
        )
        ekf_state_limit_count = int(
            np.asarray(trace.get("ekf_state_limit_count", np.array([0])), dtype=int)[-1]
        )
        ekf_voltage_bias = np.asarray(
            trace.get("ekf_voltage_bias_v", np.array([np.nan])),
            dtype=float,
        )
        ekf_max_abs_voltage_bias_v = finite_nanmax(np.abs(ekf_voltage_bias))
        ekf_temperature_bias = np.asarray(
            trace.get("ekf_temperature_bias_k", np.array([np.nan])),
            dtype=float,
        )
        ekf_capacity_scale = np.asarray(
            trace.get("ekf_capacity_scale_hat", np.array([np.nan])),
            dtype=float,
        )
        ekf_dynamic_gain = np.asarray(
            trace.get("ekf_dynamic_gain", np.array([np.nan])),
            dtype=float,
        )
        ekf_max_abs_temperature_bias_k = finite_nanmax(np.abs(ekf_temperature_bias))
        ekf_min_capacity_scale_hat = finite_nanmin(ekf_capacity_scale)
        ekf_max_capacity_scale_hat = finite_nanmax(ekf_capacity_scale)
        ekf_min_dynamic_gain = finite_nanmin(ekf_dynamic_gain)
        ekf_max_dynamic_gain = finite_nanmax(ekf_dynamic_gain)
        runtime_median_us = finite_nanmedian(runtime_s * 1.0e6)
        runtime_p95_us = finite_nanpercentile(runtime_s * 1.0e6, 95.0)
        voltage_available = True

    soc_error = estimated_soc - true_soc
    nominal_soc_error = nominal_soc - true_soc
    validation = config["validation"]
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
            and max_voltage_residual > float(validation["max_abs_voltage_residual_warn_v"])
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
            and ekf_cov_trace > float(validation["ekf_max_cov_trace_warn"])
        ),
        "ekf_fallback_count_over_limit": bool(
            ekf_fallback_count > int(validation.get("ekf_fallback_count_warn", 10**12))
        ),
    }
    return {
        "final_soc_error": float(soc_error[-1]),
        "final_abs_soc_error": float(abs(soc_error[-1])),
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
        "lpv_clip_count": int(lpv_clip_count),
        "temperature_clip_count": int(temperature_clip_count),
        "ecm_parameter_clip_count": int(ecm_parameter_clip_count),
        "ekf_max_cov_trace": float(ekf_cov_trace),
        "ekf_diverged": bool(ekf_diverged),
        "ekf_fallback_count": int(ekf_fallback_count),
        "ekf_state_limit_count": int(ekf_state_limit_count),
        "ekf_max_abs_voltage_bias_v": float(ekf_max_abs_voltage_bias_v),
        "ekf_max_abs_temperature_bias_k": float(ekf_max_abs_temperature_bias_k),
        "ekf_min_capacity_scale_hat": float(ekf_min_capacity_scale_hat),
        "ekf_max_capacity_scale_hat": float(ekf_max_capacity_scale_hat),
        "ekf_min_dynamic_gain": float(ekf_min_dynamic_gain),
        "ekf_max_dynamic_gain": float(ekf_max_dynamic_gain),
        "runtime_median_us": float(runtime_median_us),
        "runtime_p95_us": float(runtime_p95_us),
        "soc_min": float(np.min(estimated_soc)),
        "soc_max": float(np.max(estimated_soc)),
        "warning": bool(any(warning_flags.values())),
        "warning_flags_json": json.dumps(warning_flags, ensure_ascii=False),
    }


def write_case_trace(
    *,
    case: WideBenchmarkCase,
    signal: ProfileSignal,
    truth: dict[str, Any],
    observer_current_a: np.ndarray,
    observer_c_rate: np.ndarray,
    observer_temperature_k: np.ndarray,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    traces: dict[str, dict[str, np.ndarray] | None],
    data_dir: Path,
) -> Path:
    """Write one trace CSV with truth, measurements, and all estimator traces."""

    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{case.case_id}.csv"
    payload: dict[str, Any] = {
        "time_s": signal.time_s,
        "true_current_a": signal.current_a,
        "observer_current_a": observer_current_a,
        "c_rate": signal.c_rate,
        "observer_c_rate": observer_c_rate,
        "nominal_soc": signal.soc,
        "true_soc": truth["true_soc"],
        "open_loop_soc": open_loop_soc,
        "measured_voltage_v": measured_voltage_v,
        "noiseless_voltage_v": truth["noiseless_voltage_v"],
        "cell_temperature_k": truth["cell_temperature_k"],
        "observer_temperature_k": observer_temperature_k,
        "ambient_temperature_k": truth["ambient_temperature_k"],
    }
    for method, trace in traces.items():
        if trace is None:
            continue
        for key, values in trace.items():
            if values.ndim == 1 and values.shape == signal.time_s.shape:
                if values.dtype.kind in {"f", "c"} and not np.any(np.isfinite(values)):
                    continue
                payload[f"{method}_{key}"] = values
    pd.DataFrame(payload).to_csv(path, index=False)
    return path


def write_selected_trace_figures(
    *,
    cases: list[WideBenchmarkCase],
    rows: pd.DataFrame,
    trace_paths: dict[str, Path],
    figure_dir: Path,
    config: dict[str, Any],
    run_set: str,
) -> list[Path]:
    """Write representative trace figures."""

    limit = int(config["figures"].get(f"{run_set}_trace_figure_limit", 12))
    selected = select_trace_cases(cases=cases, rows=rows, limit=limit)
    paths = []
    for case in selected:
        trace_path = trace_paths.get(case.case_id)
        if trace_path is None or not trace_path.exists():
            continue
        frame = pd.read_csv(trace_path)
        paths.append(
            write_trace_figure(
                case=case,
                trace=frame,
                figure_dir=figure_dir,
                dpi=int(config["figures"].get("dpi", 180)),
            )
        )
    return paths


def select_trace_cases(
    *,
    cases: list[WideBenchmarkCase],
    rows: pd.DataFrame,
    limit: int,
) -> list[WideBenchmarkCase]:
    """Select traces with broad suite/profile coverage and warning examples."""

    if limit <= 0:
        return []
    case_map = {case.case_id: case for case in cases}
    selected_ids: list[str] = []
    for suite in ("fresh_main", "temperature_bias", "sensor_bias", "aging_stress"):
        for case in cases:
            if case.suite == suite:
                selected_ids.append(case.case_id)
                break
    if "warning" in rows:
        warning_ids = (
            rows[rows["warning"] == True]["case_id"].drop_duplicates().astype(str).tolist()
        )
        for case_id in warning_ids:
            if case_id not in selected_ids:
                selected_ids.append(case_id)
    for case in cases:
        if len(selected_ids) >= limit:
            break
        if case.case_id not in selected_ids:
            selected_ids.append(case.case_id)
    return [case_map[item] for item in selected_ids[:limit] if item in case_map]


def write_trace_figure(
    *,
    case: WideBenchmarkCase,
    trace: pd.DataFrame,
    figure_dir: Path,
    dpi: int,
) -> Path:
    """Write a multi-panel Stage 12C trace figure."""

    figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / f"trace_{case.case_id}.png"
    time_min = np.asarray(trace["time_s"], dtype=float) / 60.0
    fig, axes = plt.subplots(7, 1, figsize=(11.0, 15.0), sharex=True)
    fig.suptitle(case.case_id, fontsize=11)

    axes[0].plot(time_min, trace["c_rate"], label="true C-rate", color="#222222")
    axes[0].plot(time_min, trace["observer_c_rate"], label="observer C-rate", color="#777777", linestyle="--")
    axes[0].set_ylabel("C-rate")
    axes[0].legend(fontsize=8)

    axes[1].plot(time_min, trace["cell_temperature_k"] - 273.15, label="cell")
    axes[1].plot(time_min, trace["observer_temperature_k"] - 273.15, label="observer", linestyle="--")
    axes[1].set_ylabel("Temp [C]")
    axes[1].legend(fontsize=8)

    axes[2].plot(time_min, trace["measured_voltage_v"], label="measured", color="#111111")
    voltage_methods = (
        "ecm_2rc_ekf",
        "isothermal_voltage_observer",
        "thermal_voltage_observer",
        "thermal_voltage_ekf_observer",
        "thermal_voltage_ekf_capacity_observer",
        "thermal_voltage_ekf_temperature_observer",
        "thermal_voltage_ekf_dynamic_observer",
        "thermal_voltage_ekf_dynamic_guarded_observer",
        "thermal_voltage_ekf_dynamic_conservative_observer",
        "thermal_voltage_ekf_dynamic_wide_observer",
        "global_lpv_residual_observer",
        "global_lpv_sid_residual_observer",
        "global_lpv_sid_strict_residual_observer",
    )
    for method in voltage_methods:
        column = f"{method}_voltage_pred_v"
        if column in trace:
            axes[2].plot(time_min, trace[column], label=method_label(method), color=METHOD_COLOURS[method])
    axes[2].set_ylabel("Voltage [V]")
    axes[2].legend(fontsize=8, ncol=2)

    for method in voltage_methods:
        column = f"{method}_voltage_residual_v"
        if column in trace:
            axes[3].plot(time_min, 1000.0 * trace[column], label=method_label(method), color=METHOD_COLOURS[method])
    axes[3].axhline(0.0, color="#888888", linewidth=0.8)
    axes[3].set_ylabel("Residual [mV]")
    axes[3].legend(fontsize=8, ncol=2)

    axes[4].plot(time_min, trace["true_soc"], label="true", color="#111111")
    axes[4].plot(time_min, trace["open_loop_soc"], label="open-loop", color=METHOD_COLOURS["coulomb_integral_baseline"], linestyle="--")
    for method in voltage_methods:
        column = f"{method}_soc_hat"
        if column in trace:
            axes[4].plot(time_min, trace[column], label=method_label(method), color=METHOD_COLOURS[method])
    axes[4].set_ylabel("SOC")
    axes[4].legend(fontsize=8, ncol=2)

    axes[5].plot(time_min, trace["open_loop_soc"] - trace["true_soc"], label="open-loop", color=METHOD_COLOURS["coulomb_integral_baseline"], linestyle="--")
    for method in voltage_methods:
        column = f"{method}_soc_hat"
        if column in trace:
            axes[5].plot(time_min, trace[column] - trace["true_soc"], label=method_label(method), color=METHOD_COLOURS[method])
    axes[5].axhline(0.0, color="#888888", linewidth=0.8)
    axes[5].set_ylabel("SOC error")
    axes[5].legend(fontsize=8, ncol=2)

    if "ecm_2rc_ekf_ekf_cov_trace" in trace:
        axes[6].plot(time_min, trace["ecm_2rc_ekf_ekf_cov_trace"], label="ECM covariance trace", color=METHOD_COLOURS["ecm_2rc_ekf"])
    if "thermal_voltage_ekf_observer_ekf_cov_trace" in trace:
        axes[6].plot(time_min, trace["thermal_voltage_ekf_observer_ekf_cov_trace"], label="thermal EKF covariance trace", color=METHOD_COLOURS["thermal_voltage_ekf_observer"])
    for method in (
        "thermal_voltage_ekf_capacity_observer",
        "thermal_voltage_ekf_temperature_observer",
        "thermal_voltage_ekf_dynamic_observer",
        "thermal_voltage_ekf_dynamic_guarded_observer",
        "thermal_voltage_ekf_dynamic_conservative_observer",
        "thermal_voltage_ekf_dynamic_wide_observer",
    ):
        column = f"{method}_ekf_cov_trace"
        if column in trace:
            axes[6].plot(time_min, trace[column], label=f"{method_label(method)} covariance trace", color=METHOD_COLOURS[method])
    if "thermal_voltage_observer_soc_correction" in trace:
        axes[6].plot(time_min, trace["thermal_voltage_observer_soc_correction"], label="thermal SOC correction", color=METHOD_COLOURS["thermal_voltage_observer"])
    if "thermal_voltage_ekf_observer_soc_correction" in trace:
        axes[6].plot(time_min, trace["thermal_voltage_ekf_observer_soc_correction"], label="thermal EKF SOC correction", color=METHOD_COLOURS["thermal_voltage_ekf_observer"])
    for method in (
        "thermal_voltage_ekf_capacity_observer",
        "thermal_voltage_ekf_temperature_observer",
        "thermal_voltage_ekf_dynamic_observer",
        "thermal_voltage_ekf_dynamic_guarded_observer",
        "thermal_voltage_ekf_dynamic_conservative_observer",
        "thermal_voltage_ekf_dynamic_wide_observer",
    ):
        column = f"{method}_soc_correction"
        if column in trace:
            axes[6].plot(time_min, trace[column], label=f"{method_label(method)} SOC correction", color=METHOD_COLOURS[method])
    if "global_lpv_residual_observer_soc_correction" in trace:
        axes[6].plot(time_min, trace["global_lpv_residual_observer_soc_correction"], label="global LPV SOC correction", color=METHOD_COLOURS["global_lpv_residual_observer"])
    if "global_lpv_sid_residual_observer_soc_correction" in trace:
        axes[6].plot(time_min, trace["global_lpv_sid_residual_observer_soc_correction"], label="global LPV-SID SOC correction", color=METHOD_COLOURS["global_lpv_sid_residual_observer"])
    if "global_lpv_sid_strict_residual_observer_soc_correction" in trace:
        axes[6].plot(time_min, trace["global_lpv_sid_strict_residual_observer_soc_correction"], label="strict LPV-SID SOC correction", color=METHOD_COLOURS["global_lpv_sid_strict_residual_observer"])
    axes[6].axhline(0.0, color="#888888", linewidth=0.8)
    axes[6].set_ylabel("Diagnostics")
    axes[6].set_xlabel("Time [min]")
    axes[6].legend(fontsize=8)

    clip_text = []
    for method in voltage_methods:
        lpv_col = f"{method}_lpv_clip_count"
        temp_col = f"{method}_temperature_clip_count"
        ecm_col = f"{method}_ecm_parameter_clip_count"
        if lpv_col in trace:
            clip_text.append(f"{method_label(method)} lpv={int(trace[lpv_col].iloc[-1])}")
        if temp_col in trace:
            clip_text.append(f"{method_label(method)} temp={int(trace[temp_col].iloc[-1])}")
        if ecm_col in trace:
            clip_text.append(f"{method_label(method)} param={int(trace[ecm_col].iloc[-1])}")
    axes[6].text(0.01, 0.04, ", ".join(clip_text), transform=axes[6].transAxes, fontsize=8, va="bottom")
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_summary_figures(
    *,
    rows: pd.DataFrame,
    figure_dir: Path,
    config: dict[str, Any],
) -> list[Path]:
    """Write Stage 12C aggregate figures."""

    figure_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(config["figures"].get("dpi", 180))
    successful = rows[(rows["success"] == True) & (rows["method"] != "all")].copy()
    if successful.empty:
        return []
    paths: list[Path] = []
    for plotter in (
        plot_soc_rmse_heatmap,
        plot_final_soc_error_heatmap,
        plot_thermal_vs_ecm_improvement,
        plot_initial_error_convergence,
        plot_sensor_bias_sensitivity,
        plot_aging_boxplots,
        plot_warning_matrix,
    ):
        path = plotter(successful, figure_dir=figure_dir, dpi=dpi)
        if path is not None:
            paths.append(path)
    return paths


def plot_soc_rmse_heatmap(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    fresh = rows[rows["suite"] == "fresh_main"]
    return plot_metric_heatmap(
        fresh,
        value="soc_rmse",
        methods=list(METHOD_COLOURS),
        title="Fresh DFN SOC RMSE",
        filename="fresh_soc_rmse_heatmap.png",
        figure_dir=figure_dir,
        dpi=dpi,
    )


def plot_final_soc_error_heatmap(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    fresh = rows[rows["suite"] == "fresh_main"]
    return plot_metric_heatmap(
        fresh,
        value="final_abs_soc_error",
        methods=list(METHOD_COLOURS),
        title="Fresh DFN final abs SOC error",
        filename="fresh_final_soc_error_heatmap.png",
        figure_dir=figure_dir,
        dpi=dpi,
    )


def plot_metric_heatmap(
    rows: pd.DataFrame,
    *,
    value: str,
    methods: list[str],
    title: str,
    filename: str,
    figure_dir: Path,
    dpi: int,
) -> Path | None:
    if rows.empty:
        return None
    methods = [method for method in methods if method in set(rows["method"])]
    if not methods:
        return None
    profiles = list(dict.fromkeys(rows["profile"].astype(str).tolist()))
    temperatures = sorted(float(item) for item in rows["truth_temperature_c"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.8 * len(methods), 4.4))
    if len(methods) == 1:
        axes = [axes]
    for axis, method in zip(axes, methods):
        group = rows[rows["method"] == method]
        pivot = group.pivot_table(
            index="profile",
            columns="truth_temperature_c",
            values=value,
            aggfunc="median",
        ).reindex(index=profiles, columns=temperatures)
        values = pivot.to_numpy(dtype=float)
        image = axis.imshow(values, aspect="auto", cmap="viridis")
        axis.set_title(method_label(method))
        axis.set_xticks(range(len(temperatures)))
        axis.set_xticklabels([f"{temp:g}" for temp in temperatures])
        axis.set_yticks(range(len(profiles)))
        axis.set_yticklabels(profiles)
        axis.set_xlabel("Ambient [C]")
        for row_index in range(values.shape[0]):
            for col_index in range(values.shape[1]):
                item = values[row_index, col_index]
                if np.isfinite(item):
                    axis.text(col_index, row_index, f"{item:.3g}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Profile")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figure_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_thermal_vs_ecm_improvement(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    data = []
    for suite, group in rows.groupby("suite"):
        pivot = group.pivot_table(index="case_id", columns="method", values="soc_rmse")
        if {"ecm_2rc_ekf", "thermal_voltage_observer"}.issubset(pivot):
            data.append(
                {
                    "suite": suite,
                    "thermal_minus_ecm": float(
                        (pivot["ecm_2rc_ekf"] - pivot["thermal_voltage_observer"]).median()
                    ),
                }
            )
    if not data:
        return None
    frame = pd.DataFrame(data)
    fig, axis = plt.subplots(figsize=(8.5, 4.0))
    axis.bar(frame["suite"], frame["thermal_minus_ecm"], color=METHOD_COLOURS["thermal_voltage_observer"])
    axis.axhline(0.0, color="#333333", linewidth=0.8)
    axis.set_ylabel("Median SOC RMSE reduction vs ECM")
    axis.set_title("Thermal LPV observer improvement over 2RC ECM+EKF")
    axis.tick_params(axis="x", rotation=18)
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "thermal_vs_ecm_soc_improvement.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_initial_error_convergence(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    fresh = rows[rows["suite"] == "fresh_main"]
    if fresh.empty:
        return None
    summary = (
        fresh.groupby(["initial_soc_error_requested", "method"])["final_abs_soc_error"]
        .median()
        .reset_index()
    )
    fig, axis = plt.subplots(figsize=(8.0, 4.2))
    for method, group in summary.groupby("method"):
        axis.plot(
            group["initial_soc_error_requested"],
            group["final_abs_soc_error"],
            marker="o",
            label=method_label(method),
            color=METHOD_COLOURS.get(method),
        )
    axis.set_xlabel("Initial SOC error")
    axis.set_ylabel("Median final abs SOC error")
    axis.set_title("Initial SOC error convergence")
    axis.legend(loc="best")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "initial_soc_error_convergence.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_sensor_bias_sensitivity(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    sensor = rows[rows["suite"] == "sensor_bias"]
    temp_bias = rows[rows["suite"] == "temperature_bias"]
    if sensor.empty and temp_bias.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    if not sensor.empty:
        summary = (
            sensor.groupby(["voltage_noise_std_v", "current_bias_c_rate", "method"])["soc_rmse"]
            .median()
            .reset_index()
        )
        summary["scenario"] = summary.apply(
            lambda row: f"v={row['voltage_noise_std_v']:.3f}, i={row['current_bias_c_rate']:+.2f}C",
            axis=1,
        )
        for method, group in summary.groupby("method"):
            axes[0].plot(group["scenario"], group["soc_rmse"], marker="o", label=method_label(method), color=METHOD_COLOURS.get(method))
        axes[0].set_title("Voltage noise / current-bias sensitivity")
        axes[0].set_ylabel("Median SOC RMSE")
        axes[0].tick_params(axis="x", rotation=35)
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)
    else:
        axes[0].axis("off")
    if not temp_bias.empty:
        summary = (
            temp_bias.groupby(["observer_temperature_bias_k", "method"])["soc_rmse"]
            .median()
            .reset_index()
        )
        for method, group in summary.groupby("method"):
            axes[1].plot(group["observer_temperature_bias_k"], group["soc_rmse"], marker="o", label=method_label(method), color=METHOD_COLOURS.get(method))
        axes[1].set_title("Observer temperature-bias sensitivity")
        axes[1].set_xlabel("Temperature bias [K]")
        axes[1].set_ylabel("Median SOC RMSE")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.25)
    else:
        axes[1].axis("off")
    fig.tight_layout()
    path = figure_dir / "sensor_and_temperature_bias_sensitivity.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_aging_boxplots(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    aging = rows[rows["suite"] == "aging_stress"]
    if aging.empty:
        return None
    methods = [method for method in METHOD_COLOURS if method in set(aging["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for axis, metric, ylabel in zip(
        axes,
        ["soc_rmse", "voltage_rmse_v"],
        ["SOC RMSE", "Voltage RMSE [V]"],
    ):
        data = [
            aging[aging["method"] == method][metric].dropna().to_numpy(dtype=float)
            for method in methods
        ]
        axis.boxplot(data, labels=[method_label(method) for method in methods], showfliers=False)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Synthetic aging-stress distribution")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = figure_dir / "aging_stress_boxplot.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_warning_matrix(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    if rows.empty:
        return None
    pivot = rows.pivot_table(
        index="suite",
        columns="method",
        values="warning",
        aggfunc="sum",
        fill_value=0,
    )
    values = pivot.to_numpy(dtype=float)
    fig, axis = plt.subplots(figsize=(2.0 + 2.0 * len(pivot.columns), 4.5))
    image = axis.imshow(values, aspect="auto", cmap="magma")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels([method_label(method) for method in pivot.columns], rotation=18)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index)
    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            axis.text(col_index, row_index, f"{int(values[row_index, col_index])}", ha="center", va="center", color="white")
    axis.set_title("Warning count matrix")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figure_dir / "warning_matrix.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_ecm_parameter_figures(
    *,
    ecm_params: ECM2RCParameterTable,
    figure_dir: Path,
    dpi: int,
) -> list[Path]:
    """Write SOC/temperature parameter surface figures for the ECM."""

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table, label in (
        ("r0_ohm", ecm_params.r0_ohm, "R0 [ohm]"),
        ("r1_ohm", ecm_params.r1_ohm, "R1 [ohm]"),
        ("c1_f", ecm_params.c1_f, "C1 [F]"),
        ("r2_ohm", ecm_params.r2_ohm, "R2 [ohm]"),
        ("c2_f", ecm_params.c2_f, "C2 [F]"),
    ):
        fig, axis = plt.subplots(figsize=(6.0, 4.2))
        image = axis.imshow(table, aspect="auto", cmap="viridis")
        axis.set_title(f"2RC ECM {label}")
        axis.set_xticks(range(len(ecm_params.soc_grid)))
        axis.set_xticklabels([f"{item:.1f}" for item in ecm_params.soc_grid])
        temps_c = ecm_params.temperature_k_grid - 273.15
        axis.set_yticks(range(len(temps_c)))
        axis.set_yticklabels([f"{item:g}" for item in temps_c])
        axis.set_xlabel("SOC")
        axis.set_ylabel("Temperature [C]")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        path = figure_dir / f"ecm_{name}_surface.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def compute_dynamic_gain_case_diagnostics(
    *,
    case: WideBenchmarkCase,
    config: dict[str, Any],
    signal: ProfileSignal,
    truth: dict[str, Any],
    traces: dict[str, dict[str, np.ndarray] | None],
) -> list[dict[str, Any]]:
    """Compute per-case dynamic-gain boundary diagnostics from in-memory traces."""

    diagnostic_config = config.get("dynamic_gain_diagnostics", {})
    lower_tolerance = float(diagnostic_config.get("lower_bound_tolerance", 1.0e-9))
    reference_lower_bound = float(
        diagnostic_config.get("reference_lower_bound", 0.7)
    )
    min_abs_delta_current_a = float(
        diagnostic_config.get("min_abs_delta_current_a", MIN_DYNAMIC_CURRENT_A)
    )
    time_s = np.asarray(signal.time_s, dtype=float)
    interval_s = sample_interval_weights(time_s)
    true_soc = np.asarray(truth["true_soc"], dtype=float)
    thermal_trace = traces.get("thermal_voltage_observer")
    thermal_soc_rmse = float("nan")
    thermal_voltage_rmse = float("nan")
    if thermal_trace is not None:
        thermal_soc_rmse = rmse(np.asarray(thermal_trace["soc_hat"], dtype=float) - true_soc)
        thermal_voltage_rmse = rmse(
            np.asarray(thermal_trace["voltage_residual_v"], dtype=float)
        )

    rows: list[dict[str, Any]] = []
    for method in config["methods"]:
        method = str(method)
        if not method_is_dynamic_gain_ekf(config, method):
            continue
        trace = traces.get(method)
        if trace is None or "ekf_dynamic_gain" not in trace:
            continue
        method_config = thermal_lpv_ekf_config_for_method(config, method)
        dynamic_bounds = method_config.get("dynamic_gain_bounds", (0.7, 1.5))
        lower_bound = float(dynamic_bounds[0])
        dynamic_gain = np.asarray(trace["ekf_dynamic_gain"], dtype=float)
        lower_mask = dynamic_gain <= lower_bound + lower_tolerance
        below_reference_mask = dynamic_gain < reference_lower_bound - lower_tolerance
        voltage_residual = np.asarray(trace["voltage_residual_v"], dtype=float)
        soc_error = np.asarray(trace["soc_hat"], dtype=float) - true_soc
        delta_current_a = np.asarray(
            trace.get("delta_current_a", np.zeros_like(dynamic_gain)),
            dtype=float,
        )
        high_dynamic_mask = np.abs(delta_current_a) >= min_abs_delta_current_a
        lower_duration_s = weighted_duration(lower_mask, interval_s)
        below_reference_duration_s = weighted_duration(below_reference_mask, interval_s)
        lower_high_dynamic_duration_s = weighted_duration(
            lower_mask & high_dynamic_mask,
            interval_s,
        )
        lower_static_duration_s = weighted_duration(
            lower_mask & np.logical_not(high_dynamic_mask),
            interval_s,
        )
        total_duration_s = float(np.sum(interval_s))
        lower_high_dynamic_share = safe_fraction(
            lower_high_dynamic_duration_s,
            lower_duration_s,
        )
        lower_static_share = safe_fraction(lower_static_duration_s, lower_duration_s)
        method_soc_rmse = rmse(soc_error)
        method_voltage_rmse = rmse(voltage_residual)
        soc_improvement = (
            thermal_soc_rmse - method_soc_rmse if np.isfinite(thermal_soc_rmse) else np.nan
        )
        voltage_improvement = (
            thermal_voltage_rmse - method_voltage_rmse
            if np.isfinite(thermal_voltage_rmse)
            else np.nan
        )
        rows.append(
            {
                "case_id": case.case_id,
                "method": method,
                "suite": case.suite,
                "profile": case.profile_name,
                "truth_temperature_c": float(case.temperature_c),
                "initial_soc_error_requested": float(case.initial_soc_error),
                "observer_temperature_bias_k": float(case.observer_temperature_bias_k),
                "voltage_noise_std_v": float(case.voltage_noise_std_v),
                "current_bias_c_rate": float(case.current_bias_c_rate),
                "capacity_scale": float(case.capacity_scale),
                "lli_initial_soc_offset": float(case.lli_initial_soc_offset),
                "resistance_scale": float(case.resistance_scale),
                "dynamic_gain_lower_bound": lower_bound,
                "dynamic_gain_upper_bound": float(dynamic_bounds[1]),
                "dynamic_gain_min": finite_nanmin(dynamic_gain),
                "dynamic_gain_max": finite_nanmax(dynamic_gain),
                "dynamic_gain_final": float(dynamic_gain[-1]),
                "state_clip_count": int(
                    np.asarray(
                        trace.get("ekf_state_limit_count", np.array([0])),
                        dtype=int,
                    )[-1]
                ),
                "lower_bound_hit_count": int(np.count_nonzero(lower_mask)),
                "lower_bound_time_fraction": safe_fraction(
                    lower_duration_s,
                    total_duration_s,
                ),
                "below_reference_0p7_time_fraction": safe_fraction(
                    below_reference_duration_s,
                    total_duration_s,
                ),
                "longest_lower_bound_s": longest_true_duration(lower_mask, interval_s),
                "lower_bound_high_dynamic_share": lower_high_dynamic_share,
                "lower_bound_static_share": lower_static_share,
                "overall_soc_rmse": method_soc_rmse,
                "overall_voltage_rmse_v": method_voltage_rmse,
                "lower_bound_soc_rmse": masked_rmse(soc_error, lower_mask),
                "lower_bound_voltage_rmse_v": masked_rmse(voltage_residual, lower_mask),
                "nonlower_bound_soc_rmse": masked_rmse(
                    soc_error,
                    np.logical_not(lower_mask),
                ),
                "nonlower_bound_voltage_rmse_v": masked_rmse(
                    voltage_residual,
                    np.logical_not(lower_mask),
                ),
                "soc_rmse_improvement_vs_thermal": float(soc_improvement),
                "voltage_rmse_improvement_vs_thermal_v": float(voltage_improvement),
                "clip_explainability": classify_dynamic_gain_clip(
                    lower_bound_time_fraction=safe_fraction(
                        lower_duration_s,
                        total_duration_s,
                    ),
                    lower_bound_high_dynamic_share=lower_high_dynamic_share,
                    lower_bound_static_share=lower_static_share,
                    soc_improvement=soc_improvement,
                    voltage_improvement=voltage_improvement,
                ),
            }
        )
    return rows


def write_dynamic_gain_diagnostics(
    *,
    diagnostic_rows: list[dict[str, Any]],
    summary_rows: pd.DataFrame,
    config: dict[str, Any],
    report_dir: Path,
    repo_root: Path,
    run_set: str,
) -> dict[str, Any]:
    """Write dynamic-gain case diagnostics, grouped summaries, and markdown report."""

    case_csv = report_dir / "dynamic_gain_clip_diagnostics.csv"
    group_csv = report_dir / "dynamic_gain_clip_group_summary.csv"
    report_path = report_dir / "dynamic_gain_clip_report.md"
    diagnostic_frame = pd.DataFrame(diagnostic_rows)
    diagnostic_frame.to_csv(case_csv, index=False)
    if diagnostic_frame.empty:
        group_frame = pd.DataFrame()
    else:
        group_frame = build_dynamic_gain_group_summary(diagnostic_frame)
    group_frame.to_csv(group_csv, index=False)
    method_gate_rows = build_dynamic_gain_gate_summary(summary_rows, config)
    write_dynamic_gain_clip_report(
        diagnostic_frame=diagnostic_frame,
        group_frame=group_frame,
        method_gate_rows=method_gate_rows,
        report_path=report_path,
        case_csv=case_csv,
        group_csv=group_csv,
        repo_root=repo_root,
        run_set=run_set,
    )
    return {
        "case_csv": case_csv,
        "group_csv": group_csv,
        "report_path": report_path,
        "summary": {
            "case_row_count": int(len(diagnostic_frame)),
            "group_row_count": int(len(group_frame)),
            "method_gate_summary": method_gate_rows,
        },
    }


def build_dynamic_gain_group_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate case diagnostics by method, suite, profile, temperature, and initial error."""

    group_columns = [
        "method",
        "suite",
        "profile",
        "truth_temperature_c",
        "initial_soc_error_requested",
    ]
    rows = []
    for key, group in frame.groupby(group_columns, dropna=False):
        prefix = dict(zip(group_columns, key))
        rows.append(
            {
                **prefix,
                "case_count": int(len(group)),
                "state_clip_count_sum": int(group["state_clip_count"].sum()),
                "state_clip_count_max": int(group["state_clip_count"].max()),
                "median_lower_bound_time_fraction": nanmedian(
                    group["lower_bound_time_fraction"]
                ),
                "max_longest_lower_bound_s": finite_nanmax(
                    group["longest_lower_bound_s"].to_numpy(dtype=float)
                ),
                "median_lower_bound_high_dynamic_share": nanmedian(
                    group["lower_bound_high_dynamic_share"]
                ),
                "median_lower_bound_static_share": nanmedian(
                    group["lower_bound_static_share"]
                ),
                "median_lower_bound_voltage_rmse_v": nanmedian(
                    group["lower_bound_voltage_rmse_v"]
                ),
                "median_lower_bound_soc_rmse": nanmedian(
                    group["lower_bound_soc_rmse"]
                ),
                "median_soc_rmse_improvement_vs_thermal": nanmedian(
                    group["soc_rmse_improvement_vs_thermal"]
                ),
                "median_voltage_rmse_improvement_vs_thermal_v": nanmedian(
                    group["voltage_rmse_improvement_vs_thermal_v"]
                ),
                "below_reference_0p7_case_count": int(
                    (group["below_reference_0p7_time_fraction"] > 0.0).sum()
                ),
                "dominant_clip_explainability": dominant_label(
                    group["clip_explainability"]
                ),
            }
        )
    return pd.DataFrame(rows)


def build_dynamic_gain_gate_summary(
    summary_rows: pd.DataFrame,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Summarize Stage16 full/pilot acceptance gates for dynamic-gain methods."""

    if summary_rows.empty or "success" not in summary_rows:
        return []
    successful = summary_rows[
        (summary_rows["success"] == True) & (summary_rows["method"] != "all")
    ].copy()
    thermal = successful[successful["method"] == "thermal_voltage_observer"]
    if thermal.empty:
        return []
    thermal_soc = float(thermal["soc_rmse"].median())
    thermal_voltage = float(thermal["voltage_rmse_v"].median())
    thermal_warning_count = int(thermal["warning"].sum())
    rows = []
    for method in config["methods"]:
        method = str(method)
        if not method_is_dynamic_gain_ekf(config, method):
            continue
        group = successful[successful["method"] == method]
        if group.empty:
            continue
        soc_rmse = float(group["soc_rmse"].median())
        voltage_rmse = float(group["voltage_rmse_v"].median())
        warning_count = int(group["warning"].sum())
        fallback_count = int(group.get("ekf_fallback_count", pd.Series([0])).max())
        soc_improvement_ratio = safe_fraction(thermal_soc - soc_rmse, thermal_soc)
        voltage_degradation_ratio = safe_fraction(
            voltage_rmse - thermal_voltage,
            thermal_voltage,
        )
        passes_soc = bool(soc_improvement_ratio >= 0.05)
        passes_voltage = bool(voltage_degradation_ratio <= 0.10)
        passes_warning = bool(warning_count <= thermal_warning_count)
        passes_fallback = bool(fallback_count == 0)
        rows.append(
            {
                "method": method,
                "case_count": int(len(group)),
                "warning_count": warning_count,
                "median_soc_rmse": soc_rmse,
                "median_voltage_rmse_v": voltage_rmse,
                "soc_improvement_ratio_vs_thermal": float(soc_improvement_ratio),
                "voltage_degradation_ratio_vs_thermal": float(
                    voltage_degradation_ratio
                ),
                "max_state_clip_count": int(
                    group.get("ekf_state_limit_count", pd.Series([0])).max()
                ),
                "max_fallback_count": fallback_count,
                "min_dynamic_gain": finite_nanmin(
                    group.get("ekf_min_dynamic_gain", pd.Series([np.nan])).to_numpy(
                        dtype=float
                    )
                ),
                "max_dynamic_gain": finite_nanmax(
                    group.get("ekf_max_dynamic_gain", pd.Series([np.nan])).to_numpy(
                        dtype=float
                    )
                ),
                "passes_soc_gate": passes_soc,
                "passes_voltage_gate": passes_voltage,
                "passes_warning_gate": passes_warning,
                "passes_fallback_gate": passes_fallback,
                "passes_all_metric_gates": bool(
                    passes_soc and passes_voltage and passes_warning and passes_fallback
                ),
            }
        )
    return rows


def write_dynamic_gain_clip_report(
    *,
    diagnostic_frame: pd.DataFrame,
    group_frame: pd.DataFrame,
    method_gate_rows: list[dict[str, Any]],
    report_path: Path,
    case_csv: Path,
    group_csv: Path,
    repo_root: Path,
    run_set: str,
) -> None:
    """Write a concise markdown interpretation of dynamic-gain boundary behavior."""

    lines = [
        f"# Dynamic Gain Clip Diagnostics ({run_set})",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Inputs",
        "",
        f"- Case diagnostics: `{relpath(case_csv, repo_root)}`",
        f"- Group summary: `{relpath(group_csv, repo_root)}`",
        "- `dynamic_gain` is interpreted as an empirical dynamic-polarization mismatch gain, not a resistance or SOH identifier.",
        "",
        "## Metric Gates",
        "",
        markdown_table(
            method_gate_rows,
            [
                "method",
                "case_count",
                "warning_count",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "soc_improvement_ratio_vs_thermal",
                "voltage_degradation_ratio_vs_thermal",
                "max_state_clip_count",
                "max_fallback_count",
                "min_dynamic_gain",
                "max_dynamic_gain",
                "passes_all_metric_gates",
            ],
        ),
        "",
        "## Clip Explainability Summary",
        "",
    ]
    if diagnostic_frame.empty:
        lines.append("_No dynamic-gain methods were run._")
    else:
        explainability = (
            diagnostic_frame.groupby(["method", "clip_explainability"])
            .size()
            .reset_index(name="case_count")
            .to_dict("records")
        )
        lines.append(
            markdown_table(
                explainability,
                ["method", "clip_explainability", "case_count"],
            )
        )
        lines.extend(["", "## Group Summary", ""])
        lines.append(
            markdown_table(
                group_frame.to_dict("records"),
                [
                    "method",
                    "suite",
                    "profile",
                    "truth_temperature_c",
                    "initial_soc_error_requested",
                    "case_count",
                    "state_clip_count_sum",
                    "median_lower_bound_time_fraction",
                    "max_longest_lower_bound_s",
                    "median_lower_bound_high_dynamic_share",
                    "median_lower_bound_static_share",
                    "below_reference_0p7_case_count",
                    "dominant_clip_explainability",
                ],
            )
        )
        lines.extend(["", "## Decision Notes", ""])
        lines.extend(dynamic_gain_decision_notes(diagnostic_frame, method_gate_rows))
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dynamic_gain_decision_notes(
    diagnostic_frame: pd.DataFrame,
    method_gate_rows: list[dict[str, Any]],
) -> list[str]:
    """Return markdown notes applying the configured decision rule."""

    notes: list[str] = []
    gate_by_method = {str(row["method"]): row for row in method_gate_rows}
    for method, group in diagnostic_frame.groupby("method"):
        gate = gate_by_method.get(str(method), {})
        passes_gates = bool(gate.get("passes_all_metric_gates", False))
        static_case_count = int(
            (group["clip_explainability"] == "static_or_rest_saturation").sum()
        )
        no_gain_case_count = int(
            (group["clip_explainability"] == "saturation_without_metric_gain").sum()
        )
        below_reference_count = int(
            (group["below_reference_0p7_time_fraction"] > 0.0).sum()
        )
        if "wide" in str(method) and below_reference_count > 0:
            conclusion = (
                "diagnostic only: the wide-bound run shows demand below 0.7, "
                "so do not promote it directly."
            )
        elif passes_gates and static_case_count == 0 and no_gain_case_count == 0:
            conclusion = "passes metric gates and clip behavior is explainable."
        elif passes_gates:
            conclusion = (
                "passes metric gates but still needs clip review before mainline promotion."
            )
        else:
            conclusion = "does not pass all metric gates."
        notes.append(
            "- "
            f"`{method}`: {conclusion} "
            f"static/rest saturation cases={static_case_count}, "
            f"no-gain saturation cases={no_gain_case_count}, "
            f"below-0.7 cases={below_reference_count}."
        )
    return notes


def method_is_dynamic_gain_ekf(config: dict[str, Any], method: str) -> bool:
    values = thermal_lpv_ekf_config_for_method(config, method)
    return str(values.get("adaptive_state", "none")) == "dynamic_gain"


def sample_interval_weights(time_s: np.ndarray) -> np.ndarray:
    time = np.asarray(time_s, dtype=float)
    if time.size == 0:
        return np.asarray([], dtype=float)
    weights = np.zeros_like(time, dtype=float)
    if time.size > 1:
        weights[1:] = np.maximum(np.diff(time), 0.0)
    return weights


def weighted_duration(mask: np.ndarray, interval_s: np.ndarray) -> float:
    mask_array = np.asarray(mask, dtype=bool)
    weights = np.asarray(interval_s, dtype=float)
    if mask_array.size == 0 or weights.size == 0:
        return 0.0
    return float(np.sum(weights[mask_array]))


def longest_true_duration(mask: np.ndarray, interval_s: np.ndarray) -> float:
    mask_array = np.asarray(mask, dtype=bool)
    weights = np.asarray(interval_s, dtype=float)
    best = 0.0
    current = 0.0
    for is_true, weight in zip(mask_array, weights):
        if is_true:
            current += float(weight)
            best = max(best, current)
        else:
            current = 0.0
    return float(best)


def masked_rmse(values: np.ndarray, mask: np.ndarray) -> float:
    values_array = np.asarray(values, dtype=float)
    mask_array = np.asarray(mask, dtype=bool)
    if values_array.size == 0 or not np.any(mask_array):
        return float("nan")
    return rmse(values_array[mask_array])


def safe_fraction(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def classify_dynamic_gain_clip(
    *,
    lower_bound_time_fraction: float,
    lower_bound_high_dynamic_share: float,
    lower_bound_static_share: float,
    soc_improvement: float,
    voltage_improvement: float,
) -> str:
    if lower_bound_time_fraction <= 0.0:
        return "no_lower_bound_contact"
    improves_both = bool(soc_improvement > 0.0 and voltage_improvement > 0.0)
    if lower_bound_high_dynamic_share >= 0.67 and improves_both:
        return "explainable_dynamic_contact"
    if lower_bound_static_share > 0.33:
        return "static_or_rest_saturation"
    if not improves_both:
        return "saturation_without_metric_gain"
    return "mixed_contact"


def dominant_label(values: pd.Series) -> str:
    if values.empty:
        return ""
    counts = values.astype(str).value_counts()
    return str(counts.index[0]) if not counts.empty else ""


def build_summaries(
    rows: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build method, suite, and thermal-vs-ECM paired summaries."""

    if rows.empty or "success" not in rows:
        return [], [], {}
    successful = rows[(rows["success"] == True) & (rows["method"] != "all")].copy()
    if successful.empty:
        return [], [], {}
    method_summary = []
    for method, group in successful.groupby("method"):
        method_summary.append(summary_row({"method": method}, group))
    suite_summary = []
    for (suite, method), group in successful.groupby(["suite", "method"]):
        suite_summary.append(summary_row({"suite": suite, "method": method}, group))
    pair_summary = paired_thermal_vs_ecm_summary(successful)
    return method_summary, suite_summary, pair_summary


def summary_row(prefix: dict[str, Any], group: pd.DataFrame) -> dict[str, Any]:
    return {
        **prefix,
        "case_count": int(len(group)),
        "warning_count": int(group["warning"].sum()),
        "median_abs_final_soc_error": nanmedian(group["final_abs_soc_error"]),
        "median_soc_rmse": nanmedian(group["soc_rmse"]),
        "median_voltage_rmse_v": nanmedian(group["voltage_rmse_v"]),
        "max_lpv_clip_count": int(group["lpv_clip_count"].max()),
        "max_temperature_clip_count": int(group["temperature_clip_count"].max()),
        "max_ecm_parameter_clip_count": int(group["ecm_parameter_clip_count"].max()),
        "max_ekf_cov_trace": finite_nanmax(group["ekf_max_cov_trace"].to_numpy(dtype=float)),
        "max_ekf_fallback_count": int(group.get("ekf_fallback_count", pd.Series([0])).max()),
        "max_ekf_state_limit_count": int(
            group.get("ekf_state_limit_count", pd.Series([0])).max()
        ),
        "max_abs_ekf_voltage_bias_v": finite_nanmax(
            group.get("ekf_max_abs_voltage_bias_v", pd.Series([np.nan])).to_numpy(
                dtype=float
            )
        ),
        "max_abs_ekf_temperature_bias_k": finite_nanmax(
            group.get(
                "ekf_max_abs_temperature_bias_k",
                pd.Series([np.nan]),
            ).to_numpy(dtype=float)
        ),
        "min_ekf_capacity_scale_hat": finite_nanmin(
            group.get("ekf_min_capacity_scale_hat", pd.Series([np.nan])).to_numpy(
                dtype=float
            )
        ),
        "max_ekf_capacity_scale_hat": finite_nanmax(
            group.get("ekf_max_capacity_scale_hat", pd.Series([np.nan])).to_numpy(
                dtype=float
            )
        ),
        "min_ekf_dynamic_gain": finite_nanmin(
            group.get("ekf_min_dynamic_gain", pd.Series([np.nan])).to_numpy(dtype=float)
        ),
        "max_ekf_dynamic_gain": finite_nanmax(
            group.get("ekf_max_dynamic_gain", pd.Series([np.nan])).to_numpy(dtype=float)
        ),
    }


def paired_thermal_vs_ecm_summary(rows: pd.DataFrame) -> dict[str, Any]:
    pivot = rows.pivot_table(index="case_id", columns="method", values=["soc_rmse", "voltage_rmse_v", "warning"], aggfunc="first")
    required = {"ecm_2rc_ekf", "thermal_voltage_observer"}
    if not required.issubset(set(pivot["soc_rmse"].columns)):
        return {"available": False}
    ecm_soc = pivot["soc_rmse"]["ecm_2rc_ekf"]
    thermal_soc = pivot["soc_rmse"]["thermal_voltage_observer"]
    ecm_voltage = pivot["voltage_rmse_v"]["ecm_2rc_ekf"]
    thermal_voltage = pivot["voltage_rmse_v"]["thermal_voltage_observer"]
    return {
        "available": True,
        "case_count": int(len(pivot)),
        "median_soc_rmse_ecm": nanmedian(ecm_soc),
        "median_soc_rmse_thermal": nanmedian(thermal_soc),
        "median_soc_rmse_reduction_thermal_vs_ecm": nanmedian(ecm_soc - thermal_soc),
        "thermal_better_case_count": int((thermal_soc < ecm_soc).sum()),
        "ecm_better_case_count": int((ecm_soc < thermal_soc).sum()),
        "median_voltage_rmse_ecm_v": nanmedian(ecm_voltage),
        "median_voltage_rmse_thermal_v": nanmedian(thermal_voltage),
        "median_voltage_rmse_reduction_thermal_vs_ecm_v": nanmedian(ecm_voltage - thermal_voltage),
    }


def write_markdown_report(
    *,
    rows: pd.DataFrame,
    method_summary: list[dict[str, Any]],
    suite_summary: list[dict[str, Any]],
    pair_summary: dict[str, Any],
    ecm_params: ECM2RCParameterTable | None,
    figure_paths: dict[str, list[Path]],
    dynamic_gain_report_path: Path | None,
    run_set: str,
    report_dir: Path,
) -> Path:
    """Write the Stage 12C markdown report."""

    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "wide_soc_benchmark_report.md"
    successful = rows[(rows["success"] == True) & (rows["method"] != "all")] if "success" in rows else rows.iloc[0:0]
    failed = rows[rows["success"] == False] if "success" in rows else rows.iloc[0:0]
    fresh_thermal = successful[
        (successful["suite"] == "fresh_main")
        & (successful["method"] == "thermal_voltage_observer")
    ]
    fresh_thermal_max_temp_clip = (
        int(fresh_thermal["temperature_clip_count"].max()) if not fresh_thermal.empty else 0
    )
    fresh_thermal_max_lpv_clip = (
        int(fresh_thermal["lpv_clip_count"].max()) if not fresh_thermal.empty else 0
    )
    ecm_scope_line = (
        "- Academic simplified baseline: 2RC Thevenin ECM + EKF calibrated from HPPC-style DFN traces."
        if ecm_params is not None
        else "- ECM+EKF is excluded from this run; historical Stage 12C ECM code and reports are retained for reproduction."
    )
    if ecm_params is not None:
        ecm_section = markdown_table(
            [
                {
                    "source": ecm_params.metadata.get("source", ""),
                    "fidelity": ecm_params.metadata.get("fidelity", ""),
                    "solver": ecm_params.metadata.get("solver", ""),
                    "fit_record_count": ecm_params.metadata.get("fit_record_count", ""),
                    "nominal_capacity_ah": ecm_params.nominal_capacity_ah,
                }
            ],
            ["source", "fidelity", "solver", "fit_record_count", "nominal_capacity_ah"],
        )
    else:
        ecm_section = "_Not run in this configuration._"
    lines = [
        f"# Stage 12C Wide SOC Benchmark ({run_set})",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Scope",
        "",
        "- Truth: Chen2020 lumped-thermal DFN generated from in-repo current profiles.",
        "- Mainline: thermal LPV voltage observer with nominal-capacity SOC integration and voltage residual correction.",
        ecm_scope_line,
        "- EKF candidates: terminal-voltage EKF with optional one-at-a-time slow adaptive states.",
        "- SOC residual compensation is intentionally excluded.",
        "",
        "## Counts",
        "",
        f"- Rows: {len(rows)}",
        f"- Successful method rows: {len(successful)}",
        f"- Failed rows: {len(failed)}",
        f"- Fresh thermal observer max temperature clip count: {fresh_thermal_max_temp_clip}",
        f"- Fresh thermal observer max LPV clip count: {fresh_thermal_max_lpv_clip}",
        "",
        "## ECM Calibration",
        "",
        ecm_section,
        "",
        "## Method Summary",
        "",
        markdown_table(
            method_summary,
            [
                "method",
                "case_count",
                "warning_count",
                "median_abs_final_soc_error",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "max_lpv_clip_count",
                "max_temperature_clip_count",
                "max_ecm_parameter_clip_count",
                "max_ekf_cov_trace",
                "max_ekf_fallback_count",
                "max_ekf_state_limit_count",
                "max_abs_ekf_voltage_bias_v",
                "max_abs_ekf_temperature_bias_k",
                "min_ekf_capacity_scale_hat",
                "max_ekf_capacity_scale_hat",
                "min_ekf_dynamic_gain",
                "max_ekf_dynamic_gain",
            ],
        ),
        "",
        "## Thermal vs ECM Paired Summary",
        "",
        markdown_table([pair_summary], sorted(pair_summary.keys())),
        "",
        "## Dynamic Gain Diagnostics",
        "",
        f"- [{dynamic_gain_report_path.name}]({markdown_relpath(dynamic_gain_report_path, report_dir)})"
        if dynamic_gain_report_path is not None
        else "_No dynamic-gain diagnostic report._",
        "",
        "## Suite Summary",
        "",
        markdown_table(
            suite_summary,
            [
                "suite",
                "method",
                "case_count",
                "warning_count",
                "median_abs_final_soc_error",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "max_lpv_clip_count",
                "max_temperature_clip_count",
                "max_ecm_parameter_clip_count",
                "max_ekf_fallback_count",
                "max_ekf_state_limit_count",
                "max_abs_ekf_voltage_bias_v",
                "max_abs_ekf_temperature_bias_k",
                "min_ekf_capacity_scale_hat",
                "max_ekf_capacity_scale_hat",
                "min_ekf_dynamic_gain",
                "max_ekf_dynamic_gain",
            ],
        ),
        "",
        "## Figures",
        "",
    ]
    for group in ("summary", "ecm"):
        for figure in figure_paths.get(group, []):
            lines.append(f"- [{figure.name}]({markdown_relpath(figure, report_dir)})")
    lines.extend(["", "## Representative Traces", ""])
    for figure in figure_paths.get("trace", []):
        lines.append(f"- [{figure.name}]({markdown_relpath(figure, report_dir)})")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- External battery voltage/SOC labels are not used; external cycles should only be imported as current-profile templates in a later stage.",
            "- Voltage RMSE is undefined for the open-loop coulomb baseline because it has no voltage prediction channel.",
            "- Fresh DFN, sensor stress, temperature-bias stress, and synthetic-aging rows are separated by `suite`.",
        ]
    )
    if not failed.empty:
        lines.extend(["", "## Failed Rows", ""])
        lines.append(
            markdown_table(
                failed.to_dict("records"),
                ["case_id", "suite", "profile", "error_type", "error_message"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_signal(
    *,
    profile_name: str,
    config: dict[str, Any],
    nominal_capacity_ah: float,
) -> ProfileSignal:
    """Build one Stage 12C current profile."""

    return build_profile_signal(
        name=profile_name,
        profile_config=config["profiles"][profile_name],
        dt_s=float(config["sampling"]["dt_s"]),
        nominal_capacity_ah=nominal_capacity_ah,
        rest_c_rate_threshold=float(config["sampling"]["rest_c_rate_threshold"]),
    )


def apply_online_settings(
    model: Any,
    stage7_config: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Apply shared online filter settings to LPV models."""

    online = stage7_config.get("online", {})
    if "current_bias_filter_tau_s" in online:
        model.current_bias_filter_tau_s = float(online["current_bias_filter_tau_s"])
    thermal_online = config.get("thermal_online", {})
    if "temperature_filter_tau_s" in thermal_online and hasattr(model, "temperature_filter_tau_s"):
        model.temperature_filter_tau_s = float(thermal_online["temperature_filter_tau_s"])


def thermal_lpv_ekf_config_for_method(
    config: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    """Return base EKF settings plus a method-specific variant override."""

    values = dict(config.get("thermal_lpv_ekf", {}))
    variants = config.get("thermal_lpv_ekf_variants", {})
    values.update(dict(variants.get(str(method), {})))
    return values


def apply_voltage_noise(
    *,
    voltage_v: np.ndarray,
    case: WideBenchmarkCase,
    seed: int,
) -> np.ndarray:
    """Add deterministic Gaussian voltage noise."""

    voltage = np.asarray(voltage_v, dtype=float)
    if case.voltage_noise_std_v <= 0.0:
        return voltage.copy()
    digest = hashlib.sha256(case.case_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(seed + offset)
    return voltage + rng.normal(
        loc=0.0,
        scale=float(case.voltage_noise_std_v),
        size=voltage.shape,
    )


def profile_signal_sha256(signal: ProfileSignal) -> str:
    """Return a stable fingerprint for cache invalidation."""

    digest = hashlib.sha256()
    for values in (
        signal.time_s,
        signal.current_a,
        signal.soc,
        signal.segment_id.astype(np.float64),
    ):
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
    digest.update(str(float(signal.initial_soc)).encode("ascii"))
    return digest.hexdigest()


def truth_response_is_degenerate(
    *,
    signal: ProfileSignal,
    voltage_v: np.ndarray,
) -> bool:
    """Detect a solved truth trace where a dynamic current produced no voltage response."""

    current = np.asarray(signal.current_a, dtype=float)
    voltage = np.asarray(voltage_v, dtype=float)
    if current.size == 0 or voltage.size == 0:
        return False
    if float(np.max(np.abs(current))) < MIN_DYNAMIC_CURRENT_A:
        return False
    if not np.all(np.isfinite(voltage)):
        return False
    throughput_ah = float(np.trapezoid(np.abs(current), signal.time_s) / 3600.0)
    if throughput_ah < 1.0e-5:
        return False
    return float(np.ptp(voltage)) < MIN_DYNAMIC_VOLTAGE_RANGE_V


def interpolation_weights_2d(
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x: float,
    y: float,
) -> dict[str, Any]:
    """Return bilinear weights for tables shaped [temperature, SOC]."""

    x_clipped = float(np.clip(x, x_grid[0], x_grid[-1]))
    y_clipped = float(np.clip(y, y_grid[0], y_grid[-1]))
    x0, x1, xt = bracket_grid(x_grid, x_clipped)
    y0, y1, yt = bracket_grid(y_grid, y_clipped)
    return {
        "x": x_clipped,
        "y": y_clipped,
        "x_clipped": bool(x_clipped != float(x)),
        "y_clipped": bool(y_clipped != float(y)),
        "entries": [
            (y0, x0, (1.0 - yt) * (1.0 - xt)),
            (y0, x1, (1.0 - yt) * xt),
            (y1, x0, yt * (1.0 - xt)),
            (y1, x1, yt * xt),
        ],
    }


def bracket_grid(grid: np.ndarray, value: float) -> tuple[int, int, float]:
    """Find bracketing grid indices and interpolation fraction."""

    if len(grid) == 1:
        return 0, 0, 0.0
    upper = int(np.searchsorted(grid, value, side="right"))
    upper = min(max(upper, 1), len(grid) - 1)
    lower = upper - 1
    span = float(grid[upper] - grid[lower])
    frac = 0.0 if span == 0.0 else (float(value) - float(grid[lower])) / span
    return lower, upper, float(np.clip(frac, 0.0, 1.0))


def interpolate_2d(table: np.ndarray, weights: dict[str, Any]) -> float:
    value = 0.0
    for y_index, x_index, weight in weights["entries"]:
        value += float(weight) * float(table[int(y_index), int(x_index)])
    return float(value)


def symmetrize_covariance(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)


def output_paths(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def selected_strings(value: str, configured: list[Any]) -> list[str]:
    if value == "all":
        return [str(item) for item in configured]
    value = str(value)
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rmse(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.sqrt(np.nanmean(array**2)))


def nanmedian(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmedian(array))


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


def temperature_tag(temperature_k: float) -> str:
    return f"temp_{float(temperature_k):.2f}".replace(".", "p")


def signed_tag(value: float, prefix: str) -> str:
    sign = "p" if float(value) >= 0.0 else "m"
    return f"{prefix}_{sign}{abs(float(value)):.3f}".replace(".", "p")


def value_tag(value: float, prefix: str) -> str:
    return f"{prefix}_{float(value):.3f}".replace(".", "p")


def method_label(method: str) -> str:
    labels = {
        "coulomb_integral_baseline": "open-loop",
        "ecm_2rc_ekf": "2RC ECM+EKF",
        "isothermal_voltage_observer": "isothermal",
        "thermal_voltage_observer": "thermal LPV",
        "thermal_voltage_ekf_observer": "thermal LPV+EKF",
        "thermal_voltage_ekf_capacity_observer": "thermal LPV+EKF capacity",
        "thermal_voltage_ekf_temperature_observer": "thermal LPV+EKF temp-bias",
        "thermal_voltage_ekf_dynamic_observer": "thermal LPV+EKF dynamic-gain",
        "thermal_voltage_ekf_dynamic_guarded_observer": "thermal LPV+EKF dynamic guarded",
        "thermal_voltage_ekf_dynamic_conservative_observer": "thermal LPV+EKF dynamic conservative",
        "thermal_voltage_ekf_dynamic_wide_observer": "thermal LPV+EKF dynamic wide",
        "global_lpv_residual_observer": "global LPV residual",
        "global_lpv_sid_residual_observer": "global LPV-SID residual",
        "global_lpv_sid_strict_residual_observer": "strict LPV-SID residual",
    }
    return labels.get(method, method)


def markdown_table(records: list[dict[str, Any]], columns: list[str]) -> str:
    if not records or not columns:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, divider]
    for record in records:
        lines.append("| " + " | ".join(format_markdown_cell(record.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def format_markdown_cell(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def markdown_relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path, start=start).replace(os.sep, "/")


def relpath(path: Path | None, repo_root: Path) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(repo_root)).replace("\\", "/")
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
