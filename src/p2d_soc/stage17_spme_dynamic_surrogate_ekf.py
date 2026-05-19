"""Stage 17 SPMe dynamic-surrogate EKF benchmark.

This stage intentionally stays isolated from Stage 12C/13 artifacts.  It trains
a low-order dynamic surrogate from PyBaMM SPMe traces, then replays existing
Stage 12C DFN-truth traces with a compact EKF:

    x = [SOC, z_1, ..., z_n, V_bias]
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybamm

from p2d_soc.lpv import load_lpv_model
from p2d_soc.soc_estimator import LPVSOCObserver, LPVSOCObserverConfig, ThermalLPVSOCObserver
from p2d_soc.thermal import TEMPERATURE_OUTPUT_CANDIDATES, thermal_parameter_values
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.time_domain_validation import ProfileSignal, build_profile_signal, coulomb_count_soc


METHOD_LABELS = {
    "coulomb_integral_baseline": "库仑积分",
    "isothermal_voltage_observer": "二维等温LPV",
    "spme_dynamic_surrogate_ekf": "SPMe动态EKF",
    "thermal_voltage_observer": "本文热调度LPV",
}

METHOD_COLOURS = {
    "coulomb_integral_baseline": "#666666",
    "isothermal_voltage_observer": "#c75146",
    "spme_dynamic_surrogate_ekf": "#7b5fb2",
    "thermal_voltage_observer": "#2c6fbb",
}

SURROGATE_VERSION = 2


@dataclass(frozen=True)
class SPMeSurrogateModel:
    """Low-order scheduled dynamic voltage surrogate."""

    feature_names: list[str]
    static_coef: np.ndarray
    dynamic_coef: np.ndarray
    tau_s: np.ndarray
    current_bias_filter_tau_s: float
    nominal_capacity_ah: float
    temperature_center_k: float
    temperature_scale_k: float
    metadata: dict[str, Any]

    @property
    def order(self) -> int:
        return int(len(self.tau_s))

    @property
    def parameter_count(self) -> int:
        return int(self.static_coef.size + self.dynamic_coef.size + self.tau_s.size)

    @property
    def feature_count(self) -> int:
        return int(len(self.feature_names))

    def features(self, soc: float, c_rate: float, temperature_k: float) -> np.ndarray:
        return build_feature_matrix(
            soc=np.asarray([soc], dtype=float),
            c_rate=np.asarray([c_rate], dtype=float),
            temperature_k=np.asarray([temperature_k], dtype=float),
            temp_center=self.temperature_center_k,
            temp_scale=self.temperature_scale_k,
        )[0]

    def static_voltage(self, soc: float, c_rate: float, temperature_k: float) -> float:
        return float(self.features(soc, c_rate, temperature_k) @ self.static_coef)

    def dynamic_coefficients(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> tuple[np.ndarray, float]:
        phi = self.features(soc, c_rate, temperature_k)
        chunks = []
        offset = 0
        for _ in range(self.order):
            chunks.append(float(phi @ self.dynamic_coef[offset : offset + phi.size]))
            offset += phi.size
        d_gain = float(phi @ self.dynamic_coef[offset : offset + phi.size])
        return np.asarray(chunks, dtype=float), d_gain

    def voltage(
        self,
        *,
        soc: float,
        z: np.ndarray,
        delta_current_a: float,
        scheduled_c_rate: float,
        temperature_k: float,
    ) -> float:
        c_vec, d_gain = self.dynamic_coefficients(soc, scheduled_c_rate, temperature_k)
        return self.static_voltage(soc, scheduled_c_rate, temperature_k) + float(
            c_vec @ np.asarray(z, dtype=float) + d_gain * float(delta_current_a)
        )

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            model_dir / "spme_dynamic_surrogate_model.npz",
            static_coef=self.static_coef,
            dynamic_coef=self.dynamic_coef,
            tau_s=self.tau_s,
            nominal_capacity_ah=np.asarray([self.nominal_capacity_ah]),
            current_bias_filter_tau_s=np.asarray([self.current_bias_filter_tau_s]),
            temperature_center_k=np.asarray([self.temperature_center_k]),
            temperature_scale_k=np.asarray([self.temperature_scale_k]),
            feature_names=np.asarray(self.feature_names),
        )
        (model_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def load_spme_surrogate_model(model_dir: Path) -> SPMeSurrogateModel:
    payload = np.load(model_dir / "spme_dynamic_surrogate_model.npz", allow_pickle=True)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return SPMeSurrogateModel(
        feature_names=[str(item) for item in payload["feature_names"].tolist()],
        static_coef=np.asarray(payload["static_coef"], dtype=float),
        dynamic_coef=np.asarray(payload["dynamic_coef"], dtype=float),
        tau_s=np.asarray(payload["tau_s"], dtype=float),
        nominal_capacity_ah=float(payload["nominal_capacity_ah"][0]),
        current_bias_filter_tau_s=float(payload["current_bias_filter_tau_s"][0]),
        temperature_center_k=float(payload["temperature_center_k"][0]),
        temperature_scale_k=float(payload["temperature_scale_k"][0]),
        metadata=metadata,
    )


class SPMeDynamicSurrogateEKF:
    """Four-state EKF on top of the SPMe dynamic surrogate."""

    def __init__(self, model: SPMeSurrogateModel, config: dict[str, Any]) -> None:
        self.model = model
        self.config = config
        self.ekf = config["ekf"]
        self.reset(initial_soc=0.5, initial_current_a=0.0, initial_temperature_k=298.15)

    def reset(
        self,
        *,
        initial_soc: float,
        initial_current_a: float,
        initial_temperature_k: float,
    ) -> None:
        self.x = np.zeros(2 + self.model.order, dtype=float)
        self.x[0] = np.clip(float(initial_soc), 0.0, 1.0)
        self.bias_current_slow_a = float(initial_current_a)
        self.filtered_temperature_k = float(initial_temperature_k)
        std = [
            float(self.ekf["initial_soc_std"]),
            *([float(self.ekf["initial_dynamic_state_std_v"])] * self.model.order),
            float(self.ekf["initial_voltage_bias_std_v"]),
        ]
        self.p_cov = np.diag(np.asarray(std, dtype=float) ** 2)
        self.previous_current_a = float(initial_current_a)
        self.step_count = 0
        self.ekf_fallback_count = 0
        self.bias_limit_count = 0

    def step(
        self,
        *,
        current_a: float,
        measured_voltage_v: float,
        temperature_k: float,
        dt_s: float,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        current = float(current_a)
        measured_voltage = float(measured_voltage_v)
        dt = max(float(dt_s), 0.0)
        average_current = 0.5 * (self.previous_current_a + current)

        if dt > 0.0:
            tau_i = self.model.current_bias_filter_tau_s
            alpha_i = 1.0 if tau_i <= 0.0 else dt / (tau_i + dt)
            self.bias_current_slow_a += alpha_i * (current - self.bias_current_slow_a)
            tau_t = float(self.config.get("thermal_online", {}).get("temperature_filter_tau_s", 30.0))
            alpha_t = 1.0 if tau_t <= 0.0 else dt / (tau_t + dt)
            self.filtered_temperature_k += alpha_t * (float(temperature_k) - self.filtered_temperature_k)

        scheduled_c_rate = self.bias_current_slow_a / self.model.nominal_capacity_ah
        delta_current = current - self.bias_current_slow_a
        soc_pred = float(self.x[0]) - average_current * dt / (
            3600.0 * self.model.nominal_capacity_ah
        )
        soc_pred = float(np.clip(soc_pred, 0.0, 1.0))
        a_diag = np.exp(-dt / np.maximum(self.model.tau_s, 1.0e-9)) if dt > 0.0 else np.ones(self.model.order)
        z_pred = a_diag * self.x[1 : 1 + self.model.order] + (1.0 - a_diag) * delta_current
        bias_pred = float(self.x[-1])
        x_pred = np.concatenate(([soc_pred], z_pred, [bias_pred]))

        f_jac = np.eye(x_pred.size, dtype=float)
        for index, a_value in enumerate(a_diag):
            f_jac[1 + index, 1 + index] = float(a_value)
        p_pred = f_jac @ self.p_cov @ f_jac.T + self._process_noise(dt)

        voltage_base = self.model.voltage(
            soc=soc_pred,
            z=z_pred,
            delta_current_a=delta_current,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=self.filtered_temperature_k,
        )
        voltage_pred = float(voltage_base + bias_pred)
        residual = float(measured_voltage - voltage_pred)
        innovation = float(
            np.clip(
                residual,
                -float(self.ekf["innovation_clip_v"]),
                float(self.ekf["innovation_clip_v"]),
            )
        )
        c_vec, _ = self.model.dynamic_coefficients(
            soc_pred,
            scheduled_c_rate,
            self.filtered_temperature_k,
        )
        h = np.zeros((1, x_pred.size), dtype=float)
        h[0, 0] = self._dv_dsoc(
            soc=soc_pred,
            z=z_pred,
            delta_current=delta_current,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=self.filtered_temperature_k,
        )
        h[0, 1 : 1 + self.model.order] = c_vec
        h[0, -1] = 1.0

        fallback_reason = self._fallback_reason(p_pred, h, voltage_pred, residual)
        kalman_gain = np.zeros((x_pred.size, 1), dtype=float)
        update_applied = False
        if fallback_reason is None:
            if abs(h[0, 0]) < float(self.ekf["min_abs_dv_dsoc_v"]):
                h[0, 0] = 0.0
            s_value = float((h @ p_pred @ h.T)[0, 0] + float(self.ekf["measurement_voltage_std_v"]) ** 2)
            if not np.isfinite(s_value) or s_value <= 0.0:
                fallback_reason = "invalid_innovation_covariance"
            else:
                kalman_gain = (p_pred @ h.T) / s_value
                dx = kalman_gain.reshape(-1) * innovation
                dx[0] = float(
                    np.clip(
                        dx[0],
                        -float(self.ekf["max_abs_soc_correction_per_step"]),
                        float(self.ekf["max_abs_soc_correction_per_step"]),
                    )
                )
                x_new = x_pred + dx
                x_new[0] = np.clip(x_new[0], 0.0, 1.0)
                if abs(float(x_new[-1])) > float(self.ekf["max_abs_voltage_bias_v"]):
                    self.bias_limit_count += 1
                    x_new[-1] = np.clip(
                        x_new[-1],
                        -float(self.ekf["max_abs_voltage_bias_v"]),
                        float(self.ekf["max_abs_voltage_bias_v"]),
                    )
                identity = np.eye(x_pred.size)
                p_new = (identity - kalman_gain @ h) @ p_pred
                if np.all(np.isfinite(x_new)) and self._covariance_ok(p_new):
                    self.x = x_new
                    self.p_cov = self._symmetrize(p_new)
                    update_applied = True
                else:
                    fallback_reason = "invalid_updated_state_or_covariance"
        if not update_applied:
            self.ekf_fallback_count += 1
            self.x = x_pred
            self.p_cov = self._symmetrize(p_pred)

        self.previous_current_a = current
        self.step_count += 1
        elapsed_s = time.perf_counter() - t0
        return {
            "soc_hat": float(self.x[0]),
            "soc_pred": float(soc_pred),
            "soc_correction": float(self.x[0] - soc_pred),
            "soc_correction_enabled": bool(update_applied),
            "soc_correction_disabled_reason": "ekf_update" if update_applied else f"ekf_fallback_{fallback_reason}",
            "voltage_pred_v": voltage_pred,
            "measured_voltage_v": measured_voltage,
            "voltage_residual_v": residual,
            "filtered_residual_v": residual,
            "baseline_slope_v_per_soc": float(h[0, 0]),
            "scheduled_c_rate": float(scheduled_c_rate),
            "actual_c_rate": float(current / self.model.nominal_capacity_ah),
            "bias_current_slow_a": float(self.bias_current_slow_a),
            "delta_current_a": float(delta_current),
            "temperature_k": float(temperature_k),
            "scheduled_temperature_k": float(self.filtered_temperature_k),
            "lpv_clip_count": 0,
            "temperature_clip_count": 0,
            "ekf_cov_trace": float(np.trace(self.p_cov)),
            "ekf_innovation_v": residual,
            "ekf_innovation_used_v": innovation,
            "ekf_gain_soc": float(kalman_gain[0, 0]),
            "ekf_voltage_bias_v": float(self.x[-1]),
            "ekf_fallback_count": int(self.ekf_fallback_count),
            "ekf_bias_limit_count": int(self.bias_limit_count),
            "ekf_diverged": bool(not np.all(np.isfinite(self.x)) or not self._covariance_ok(self.p_cov)),
            "runtime_s": float(elapsed_s),
        }

    def _dv_dsoc(
        self,
        *,
        soc: float,
        z: np.ndarray,
        delta_current: float,
        scheduled_c_rate: float,
        temperature_k: float,
    ) -> float:
        h = float(self.ekf["slope_step_soc"])
        low = max(0.0, float(soc) - h)
        high = min(1.0, float(soc) + h)
        if high <= low:
            return 0.0
        v_low = self.model.voltage(
            soc=low,
            z=z,
            delta_current_a=delta_current,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=temperature_k,
        )
        v_high = self.model.voltage(
            soc=high,
            z=z,
            delta_current_a=delta_current,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=temperature_k,
        )
        return float((v_high - v_low) / (high - low))

    def _process_noise(self, dt_s: float) -> np.ndarray:
        dt = max(float(dt_s), 0.0)
        values = [
            float(self.ekf["process_soc_std_per_sqrt_s"]) ** 2 * dt,
            *(
                [float(self.ekf["process_dynamic_state_std_v_per_sqrt_s"]) ** 2 * dt]
                * self.model.order
            ),
            float(self.ekf["process_voltage_bias_std_v_per_sqrt_s"]) ** 2 * dt,
        ]
        return np.diag(np.asarray(values, dtype=float))

    def _fallback_reason(self, p_pred: np.ndarray, h: np.ndarray, voltage: float, residual: float) -> str | None:
        if not np.isfinite(voltage):
            return "nonfinite_voltage_prediction"
        if not np.isfinite(residual):
            return "nonfinite_voltage_residual"
        if not np.all(np.isfinite(h)):
            return "nonfinite_measurement_jacobian"
        if not self._covariance_ok(p_pred):
            return "invalid_predicted_covariance"
        return None

    def _covariance_ok(self, matrix: np.ndarray) -> bool:
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
            return False
        try:
            eigenvalues = np.linalg.eigvalsh(self._symmetrize(matrix))
        except np.linalg.LinAlgError:
            return False
        return bool(np.all(eigenvalues >= float(self.ekf["covariance_floor"])))

    @staticmethod
    def _symmetrize(matrix: np.ndarray) -> np.ndarray:
        return 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)


def run_stage17(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    force_train: bool,
    write_figures: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    """Run Stage 17 end to end."""

    paths = output_paths(config, repo_root, run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    model_dir = paths["model_dir"]
    model_path = model_dir / "spme_dynamic_surrogate_model.npz"
    if force_train or not model_path.exists():
        model = train_spme_surrogate(config=config, repo_root=repo_root, run_set=run_set)
        model.save(model_dir)
    else:
        model = load_spme_surrogate_model(model_dir)
        if not model_is_compatible(model, config):
            model = train_spme_surrogate(config=config, repo_root=repo_root, run_set=run_set)
            model.save(model_dir)
    rows, traces = replay_stage12c_traces(
        config=config,
        repo_root=repo_root,
        run_set=run_set,
        model=model,
        fail_fast=fail_fast,
    )
    summary = write_reports(
        rows=rows,
        traces=traces,
        model=model,
        config=config,
        repo_root=repo_root,
        paths=paths,
        write_figures=write_figures,
    )
    return summary


def model_is_compatible(model: SPMeSurrogateModel, config: dict[str, Any]) -> bool:
    expected_tau = np.asarray(config["surrogate"]["tau_s"], dtype=float)
    return bool(
        model.metadata.get("surrogate_version") == SURROGATE_VERSION
        and model.feature_names == feature_names()
        and model.order == len(expected_tau)
        and np.allclose(model.tau_s, expected_tau)
    )


def train_spme_surrogate(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
) -> SPMeSurrogateModel:
    """Generate SPMe traces and fit static + dynamic residual models."""

    stage12c_config = read_yaml(repo_root / config["reference"]["stage12c_config"])
    parameter_values = pybamm.ParameterValues(str(config["spme"]["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    train_cfg = config["training"][run_set]
    trace_rows = []
    trace_summaries = []
    trace_dir = output_paths(config, repo_root, run_set)["data_dir"] / "spme_training"
    trace_dir.mkdir(parents=True, exist_ok=True)
    for profile_name in train_cfg["profiles"]:
        base_profile = dict(stage12c_config["profiles"][profile_name])
        for initial_soc in train_cfg["initial_soc"]:
            profile_cfg = {**base_profile, "initial_soc": float(initial_soc)}
            signal = build_profile_signal(
                name=profile_name,
                profile_config=profile_cfg,
                dt_s=float(train_cfg["dt_s"]),
                nominal_capacity_ah=nominal_capacity_ah,
                rest_c_rate_threshold=float(config["surrogate"]["rest_c_rate_threshold"]),
            )
            for temp_c in train_cfg["temperature_c"]:
                trace = solve_spme_trace(
                    signal=signal,
                    config=config,
                    ambient_temperature_k=float(temp_c) + 273.15,
                )
                tag = f"{profile_name}_soc_{float(initial_soc):.2f}_temp_{float(temp_c):.1f}".replace(".", "p")
                trace = trace.assign(
                    trace_id=tag,
                    profile=profile_name,
                    initial_soc_start=float(initial_soc),
                    ambient_temperature_c=float(temp_c),
                )
                path = trace_dir / f"{tag}.csv"
                trace.to_csv(path, index=False)
                trace_rows.append(trace)
                trace_summaries.append(
                    {
                        "trace": tag,
                        "row_count": int(len(trace)),
                        "voltage_rmse_self_v": 0.0,
                        "temperature_c": float(temp_c),
                        "initial_soc": float(initial_soc),
                        "profile": profile_name,
                        "csv": relpath(path, repo_root),
                    }
                )
    training = pd.concat(trace_rows, ignore_index=True)
    model = fit_surrogate(training=training, config=config, nominal_capacity_ah=nominal_capacity_ah)
    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "17",
        "surrogate_version": SURROGATE_VERSION,
        "model_role": "spme_dynamic_surrogate",
        "source_model": "pybamm.lithium_ion.SPMe(options={'thermal': 'lumped'})",
        "parameter_set": config["spme"]["parameter_set"],
        "run_set": run_set,
        "training_trace_count": len(trace_summaries),
        "training_sample_count": int(len(training)),
        "training_traces": trace_summaries,
        "surrogate": config["surrogate"],
        "feature_names": feature_names(),
        "fit": evaluate_surrogate_fit(model, training),
    }
    return SPMeSurrogateModel(
        feature_names=feature_names(),
        static_coef=model.static_coef,
        dynamic_coef=model.dynamic_coef,
        tau_s=model.tau_s,
        current_bias_filter_tau_s=model.current_bias_filter_tau_s,
        nominal_capacity_ah=model.nominal_capacity_ah,
        temperature_center_k=model.temperature_center_k,
        temperature_scale_k=model.temperature_scale_k,
        metadata=metadata,
    )


def solve_spme_trace(
    *,
    signal: ProfileSignal,
    config: dict[str, Any],
    ambient_temperature_k: float,
) -> pd.DataFrame:
    """Solve one PyBaMM SPMe training trace."""

    values = thermal_parameter_values(
        parameter_set=str(config["spme"]["parameter_set"]),
        ambient_temperature_k=ambient_temperature_k,
    )
    values.update(
        {"Current function [A]": pybamm.Interpolant(signal.time_s, signal.current_a, pybamm.t)},
        check_already_exists=False,
    )
    model = pybamm.lithium_ion.SPMe(options=dict(config["spme"]["model_options"]))
    solver_cfg = config["spme"]["solver"]
    solver = pybamm.CasadiSolver(
        mode=str(solver_cfg["mode"]),
        rtol=float(solver_cfg["rtol"]),
        atol=float(solver_cfg["atol"]),
    )
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts={key: int(value) for key, value in config["spme"]["var_pts"].items()},
        solver=solver,
    )
    solution = simulation.solve(t_eval=signal.time_s, initial_soc=signal.initial_soc)
    if not np.array_equal(solution.t, signal.time_s):
        raise ValueError(f"SPMe solution timebase mismatch for {signal.name}")
    voltage = np.asarray(solution["Terminal voltage [V]"](signal.time_s), dtype=float).reshape(-1)
    temperature = None
    for name in TEMPERATURE_OUTPUT_CANDIDATES:
        try:
            candidate = np.asarray(solution[name](signal.time_s), dtype=float).reshape(-1)
        except KeyError:
            continue
        if candidate.shape == signal.time_s.shape and np.all(np.isfinite(candidate)):
            temperature = candidate
            break
    if temperature is None:
        temperature = np.full_like(signal.time_s, float(ambient_temperature_k), dtype=float)
    return pd.DataFrame(
        {
            "time_s": signal.time_s,
            "current_a": signal.current_a,
            "c_rate": signal.c_rate,
            "soc": signal.soc,
            "cell_temperature_k": temperature,
            "spme_voltage_v": voltage,
            "segment_kind": signal.segment_kind,
        }
    )


def fit_surrogate(
    *,
    training: pd.DataFrame,
    config: dict[str, Any],
    nominal_capacity_ah: float,
) -> SPMeSurrogateModel:
    """Fit scheduled static and dynamic voltage terms in one ridge problem."""

    temp_center = float(config["surrogate"]["temperature_center_k"])
    temp_scale = float(config["surrogate"]["temperature_scale_k"])
    tau_s = np.asarray(config["surrogate"]["tau_s"], dtype=float)
    configured_order = int(config["surrogate"].get("order", len(tau_s)))
    if configured_order != len(tau_s):
        raise ValueError(f"surrogate.order={configured_order} does not match tau_s length={len(tau_s)}")
    ridge = float(config["surrogate"]["ridge_lambda"])
    z_matrix, delta_current, scheduled_c_rate = compute_dynamic_states(
        training=training,
        tau_s=tau_s,
        current_bias_filter_tau_s=float(config["surrogate"]["current_bias_filter_tau_s"]),
        nominal_capacity_ah=nominal_capacity_ah,
    )
    features_matrix = build_feature_matrix(
        soc=training["soc"].to_numpy(dtype=float),
        c_rate=scheduled_c_rate,
        temperature_k=training["cell_temperature_k"].to_numpy(dtype=float),
        temp_center=temp_center,
        temp_scale=temp_scale,
    )
    dynamic_features = []
    for state_index in range(len(tau_s)):
        dynamic_features.append(features_matrix * z_matrix[:, [state_index]])
    dynamic_features.append(features_matrix * delta_current[:, None])
    design_matrix = np.hstack([features_matrix, *dynamic_features])
    coefficients = ridge_solve(
        design_matrix,
        training["spme_voltage_v"].to_numpy(dtype=float),
        ridge,
    )
    feature_count = features_matrix.shape[1]
    static_coef = coefficients[:feature_count]
    dynamic_coef = coefficients[feature_count:]
    metadata = {
        "fit_created": True,
        "surrogate_version": SURROGATE_VERSION,
        "fit_strategy": "joint_scheduled_ridge",
        "feature_count": int(feature_count),
        "dynamic_column_count": int(design_matrix.shape[1] - feature_count),
        "scheduled_c_rate_min": float(np.min(scheduled_c_rate)),
        "scheduled_c_rate_max": float(np.max(scheduled_c_rate)),
    }
    return SPMeSurrogateModel(
        feature_names=feature_names(),
        static_coef=static_coef,
        dynamic_coef=dynamic_coef,
        tau_s=tau_s,
        current_bias_filter_tau_s=float(config["surrogate"]["current_bias_filter_tau_s"]),
        nominal_capacity_ah=nominal_capacity_ah,
        temperature_center_k=temp_center,
        temperature_scale_k=temp_scale,
        metadata=metadata,
    )


def compute_dynamic_states(
    *,
    training: pd.DataFrame,
    tau_s: np.ndarray,
    current_bias_filter_tau_s: float,
    nominal_capacity_ah: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute slow-bias current and fixed-pole dynamic states per trace."""

    z_all = np.zeros((len(training), len(tau_s)), dtype=float)
    delta_all = np.zeros(len(training), dtype=float)
    scheduled_all = np.zeros(len(training), dtype=float)
    cursor = 0
    for frame in iter_training_traces(training):
        current = frame["current_a"].to_numpy(dtype=float)
        time_s = frame["time_s"].to_numpy(dtype=float)
        bias = current[0]
        z = np.zeros(len(tau_s), dtype=float)
        for local_index in range(len(frame)):
            dt = 0.0 if local_index == 0 else float(time_s[local_index] - time_s[local_index - 1])
            if dt > 0.0:
                alpha = 1.0 if current_bias_filter_tau_s <= 0.0 else dt / (current_bias_filter_tau_s + dt)
                bias += alpha * (current[local_index] - bias)
                a_diag = np.exp(-dt / np.maximum(tau_s, 1.0e-9))
                z = a_diag * z + (1.0 - a_diag) * (current[local_index] - bias)
            row = cursor + local_index
            z_all[row, :] = z
            delta_all[row] = current[local_index] - bias
            scheduled_all[row] = bias / nominal_capacity_ah
        cursor += len(frame)
    return z_all, delta_all, scheduled_all


def iter_training_traces(training: pd.DataFrame) -> Any:
    if "trace_id" in training.columns:
        for _, frame in training.groupby("trace_id", sort=False):
            yield frame
    else:
        for _, frame in training.groupby((training["time_s"] == 0.0).cumsum(), sort=False):
            yield frame


def replay_stage12c_traces(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    model: SPMeSurrogateModel,
    fail_fast: bool,
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    """Replay existing Stage 12C traces and add SPMe surrogate EKF rows."""

    source_run_set = str(config["benchmark"][run_set]["source_run_set"])
    trace_dir = repo_root / config["input"]["stage12c_trace_dir"] / source_run_set
    paths = sorted(trace_dir.glob("*.csv"))
    max_cases = config["benchmark"][run_set].get("max_cases")
    if max_cases is not None:
        paths = paths[: int(max_cases)]
    rows = []
    traces: dict[str, pd.DataFrame] = {}
    data_dir = output_paths(config, repo_root, run_set)["data_dir"] / "replay_traces"
    data_dir.mkdir(parents=True, exist_ok=True)
    stage12c_config = read_yaml(repo_root / config["reference"]["stage12c_config"])
    stage7_config = read_yaml(repo_root / config["reference"]["stage7_config"])
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    for path in paths:
        try:
            frame = pd.read_csv(path)
            case_id = path.stem
            trace = replay_one_trace(
                frame=frame,
                model=model,
                config=config,
                repo_root=repo_root,
                stage12c_config=stage12c_config,
                stage7_config=stage7_config,
                observer_config=observer_config,
            )
            out_path = data_dir / f"{case_id}.csv"
            trace.to_csv(out_path, index=False)
            traces[case_id] = trace
            for method in config["methods"]:
                rows.append(metrics_for_method(case_id, trace, str(method), config))
        except Exception as exc:
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": path.stem,
                    "method": "all",
                    "success": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
    return rows, traces


def replay_one_trace(
    *,
    frame: pd.DataFrame,
    model: SPMeSurrogateModel,
    config: dict[str, Any],
    repo_root: Path,
    stage12c_config: dict[str, Any],
    stage7_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
) -> pd.DataFrame:
    """Run SPMe surrogate EKF on one Stage 12C trace and append outputs."""

    result = frame.copy()
    current = result.get("observer_current_a", result["true_current_a"]).to_numpy(dtype=float)
    measured_voltage = result["measured_voltage_v"].to_numpy(dtype=float)
    temperature = result.get("observer_temperature_k", result["cell_temperature_k"]).to_numpy(dtype=float)
    time_s = result["time_s"].to_numpy(dtype=float)
    initial_soc = float(result["open_loop_soc"].iloc[0])
    observer = SPMeDynamicSurrogateEKF(model, config)
    observer.reset(
        initial_soc=initial_soc,
        initial_current_a=float(current[0]),
        initial_temperature_k=float(temperature[0]),
    )
    records = []
    for index in range(len(result)):
        dt = 0.0 if index == 0 else float(time_s[index] - time_s[index - 1])
        records.append(
            observer.step(
                current_a=float(current[index]),
                measured_voltage_v=float(measured_voltage[index]),
                temperature_k=float(temperature[index]),
                dt_s=dt,
            )
        )
    for key in sorted({key for record in records for key in record}):
        result[f"spme_dynamic_surrogate_ekf_{key}"] = [record.get(key) for record in records]
    existing_runtime = time_existing_lpv_observers(
        frame=result,
        repo_root=repo_root,
        stage12c_config=stage12c_config,
        stage7_config=stage7_config,
        observer_config=observer_config,
    )
    for method, values in existing_runtime.items():
        result[f"{method}_runtime_s"] = values
    return result


def time_existing_lpv_observers(
    *,
    frame: pd.DataFrame,
    repo_root: Path,
    stage12c_config: dict[str, Any],
    stage7_config: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
) -> dict[str, np.ndarray]:
    """Replay existing LPV observers only to obtain comparable Python step times."""

    current = frame.get("observer_current_a", frame["true_current_a"]).to_numpy(dtype=float)
    voltage = frame["measured_voltage_v"].to_numpy(dtype=float)
    temperature = frame.get("observer_temperature_k", frame["cell_temperature_k"]).to_numpy(dtype=float)
    time_s = frame["time_s"].to_numpy(dtype=float)
    initial_soc = float(frame["open_loop_soc"].iloc[0])
    outputs: dict[str, np.ndarray] = {}

    iso_model = load_lpv_model(repo_root / stage12c_config["input"]["isothermal_lpv_model_dir"])
    apply_stage17_online_settings(iso_model, stage7_config, stage12c_config)
    iso_observer = LPVSOCObserver(lpv_model=iso_model, config=observer_config)
    iso_observer.reset(initial_soc=initial_soc, initial_current_a=float(current[0]))
    outputs["isothermal_voltage_observer"] = time_observer_loop(
        observer=iso_observer,
        current=current,
        voltage=voltage,
        temperature=None,
        time_s=time_s,
    )

    thermal_model = load_thermal_lpv_model(repo_root / stage12c_config["input"]["thermal_lpv_model_dir"])
    apply_stage17_online_settings(thermal_model, stage7_config, stage12c_config)
    thermal_observer = ThermalLPVSOCObserver(
        thermal_lpv_model=thermal_model,
        config=observer_config,
    )
    thermal_observer.reset(
        initial_soc=initial_soc,
        initial_current_a=float(current[0]),
        initial_temperature_k=float(temperature[0]),
    )
    outputs["thermal_voltage_observer"] = time_observer_loop(
        observer=thermal_observer,
        current=current,
        voltage=voltage,
        temperature=temperature,
        time_s=time_s,
    )
    return outputs


def time_observer_loop(
    *,
    observer: Any,
    current: np.ndarray,
    voltage: np.ndarray,
    temperature: np.ndarray | None,
    time_s: np.ndarray,
) -> np.ndarray:
    runtimes = np.empty_like(time_s, dtype=float)
    for index in range(len(time_s)):
        dt = 0.0 if index == 0 else float(time_s[index] - time_s[index - 1])
        start = time.perf_counter()
        if temperature is None:
            observer.step(
                current_a=float(current[index]),
                measured_voltage_v=float(voltage[index]),
                dt_s=dt,
            )
        else:
            observer.step(
                current_a=float(current[index]),
                measured_voltage_v=float(voltage[index]),
                temperature_k=float(temperature[index]),
                dt_s=dt,
            )
        runtimes[index] = time.perf_counter() - start
    return runtimes


def apply_stage17_online_settings(model: Any, stage7_config: dict[str, Any], stage12c_config: dict[str, Any]) -> None:
    online = stage7_config.get("online", {})
    if "current_bias_filter_tau_s" in online:
        model.current_bias_filter_tau_s = float(online["current_bias_filter_tau_s"])
    thermal_online = stage12c_config.get("thermal_online", {})
    if "temperature_filter_tau_s" in thermal_online and hasattr(model, "temperature_filter_tau_s"):
        model.temperature_filter_tau_s = float(thermal_online["temperature_filter_tau_s"])


def metrics_for_method(
    case_id: str,
    frame: pd.DataFrame,
    method: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    true_soc = frame["true_soc"].to_numpy(dtype=float)
    measured_voltage = frame["measured_voltage_v"].to_numpy(dtype=float)
    if method == "coulomb_integral_baseline":
        soc_hat = frame["open_loop_soc"].to_numpy(dtype=float)
        voltage_residual = np.full_like(soc_hat, np.nan)
        correction_enabled = np.full(soc_hat.shape, False)
        lpv_clip = 0
        temperature_clip = 0
        ekf_cov = np.nan
        runtime = np.zeros(soc_hat.shape)
        voltage_available = False
        fallback_count = 0
    else:
        prefix = f"{method}_"
        soc_hat = frame[f"{prefix}soc_hat"].to_numpy(dtype=float)
        voltage_residual = frame[f"{prefix}voltage_residual_v"].to_numpy(dtype=float)
        correction_enabled = frame.get(f"{prefix}soc_correction_enabled", pd.Series([True] * len(frame))).to_numpy(dtype=bool)
        lpv_clip = int(frame.get(f"{prefix}lpv_clip_count", pd.Series([0])).iloc[-1])
        temperature_clip = int(frame.get(f"{prefix}temperature_clip_count", pd.Series([0])).iloc[-1])
        ekf_cov = finite_nanmax(frame.get(f"{prefix}ekf_cov_trace", pd.Series([np.nan])).to_numpy(dtype=float))
        runtime = frame.get(f"{prefix}runtime_s", pd.Series([np.nan] * len(frame))).to_numpy(dtype=float)
        voltage_available = True
        fallback_count = int(frame.get(f"{prefix}ekf_fallback_count", pd.Series([0])).iloc[-1])
    soc_error = soc_hat - true_soc
    voltage_rmse = rmse(voltage_residual) if voltage_available else np.nan
    max_voltage_residual = finite_nanmax(np.abs(voltage_residual)) if voltage_available else np.nan
    validation = config["validation"]
    warning_flags = {
        "voltage_rmse_over_limit": bool(voltage_available and voltage_rmse > float(validation["voltage_rmse_warn_v"])),
        "max_voltage_residual_over_limit": bool(voltage_available and max_voltage_residual > float(validation["max_abs_voltage_residual_warn_v"])),
        "soc_rmse_over_limit": bool(rmse(soc_error) > float(validation["soc_rmse_warn"])),
        "soc_out_of_bounds": bool(np.any(soc_hat < 0.0) or np.any(soc_hat > 1.0)),
        "nonfinite_soc": bool(not np.all(np.isfinite(soc_hat))),
        "nonfinite_voltage_residual": bool(voltage_available and not np.all(np.isfinite(voltage_residual))),
        "ekf_covariance_over_limit": bool(np.isfinite(ekf_cov) and ekf_cov > float(validation["ekf_max_cov_trace_warn"])),
        "ekf_fallback_count_over_limit": bool(fallback_count > int(validation.get("ekf_fallback_count_warn", 10**9))),
    }
    return {
        "case_id": case_id,
        "method": method,
        "success": True,
        "final_soc_error": float(soc_error[-1]),
        "final_abs_soc_error": float(abs(soc_error[-1])),
        "soc_rmse": rmse(soc_error),
        "mean_abs_soc_error": float(np.mean(np.abs(soc_error))),
        "voltage_rmse_v": float(voltage_rmse),
        "max_abs_voltage_residual_v": float(max_voltage_residual),
        "mean_abs_voltage_residual_v": float(np.nanmean(np.abs(voltage_residual))) if voltage_available else float("nan"),
        "correction_disabled_fraction": float(np.mean(np.logical_not(correction_enabled))) if voltage_available else float("nan"),
        "lpv_clip_count": lpv_clip,
        "temperature_clip_count": temperature_clip,
        "ekf_max_cov_trace": float(ekf_cov),
        "ekf_fallback_count": fallback_count,
        "runtime_mean_us": finite_nanmean(runtime * 1.0e6),
        "runtime_p95_us": finite_nanpercentile(runtime * 1.0e6, 95.0),
        "warning": bool(any(warning_flags.values())),
        "warning_flags_json": json.dumps(warning_flags, ensure_ascii=False),
    }


def write_reports(
    *,
    rows: list[dict[str, Any]],
    traces: dict[str, pd.DataFrame],
    model: SPMeSurrogateModel,
    config: dict[str, Any],
    repo_root: Path,
    paths: dict[str, Path],
    write_figures: bool,
) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    if not frame.empty and "case_id" in frame.columns:
        labels = frame["case_id"].map(lambda case_id: infer_case_labels(str(case_id), config))
        frame["suite"] = [item["suite"] for item in labels]
        frame["profile"] = [item["profile"] for item in labels]
    report_dir = paths["report_dir"]
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    frame.to_csv(csv_path, index=False)
    successful = frame[(frame["success"] == True) & (frame["method"] != "all")] if not frame.empty else frame
    method_summary = []
    if not successful.empty:
        for method in config["methods"]:
            group = successful[successful["method"] == method]
            if group.empty:
                continue
            method_summary.append(
                {
                    "method": method,
                    "method_label_zh": METHOD_LABELS.get(method, method),
                    "case_count": int(len(group)),
                    "warning_count": int(group["warning"].sum()),
                    "median_soc_rmse": float(group["soc_rmse"].median()),
                    "median_voltage_rmse_v": float(group["voltage_rmse_v"].median()),
                    "median_runtime_mean_us": finite_nanmedian(group["runtime_mean_us"].to_numpy(dtype=float)),
                    "runtime_p95_us": finite_nanpercentile(group["runtime_p95_us"].to_numpy(dtype=float), 95.0),
                }
            )
    diagnostic_paths = write_diagnostic_tables(
        successful=successful,
        model=model,
        report_dir=report_dir,
        repo_root=repo_root,
    )
    resource_summary = resource_estimate(model)
    figure_paths = []
    if write_figures:
        figure_paths = write_figures_zh(
            rows=successful,
            traces=traces,
            model=model,
            resources=resource_summary,
            config=config,
            figure_dir=paths["figure_dir"],
        )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "17",
        "config": config,
        "model_metadata": model.metadata,
        "method_summary": method_summary,
        "resource_summary": resource_summary,
        "row_count": int(len(frame)),
        "summary_csv": relpath(csv_path, repo_root),
        "summary_json": relpath(json_path, repo_root),
        "diagnostic_csvs": [relpath(path, repo_root) for path in diagnostic_paths],
        "figures": [relpath(path, repo_root) for path in figure_paths],
    }
    json_path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload=payload, report_dir=report_dir)
    return payload


def write_diagnostic_tables(
    *,
    successful: pd.DataFrame,
    model: SPMeSurrogateModel,
    report_dir: Path,
    repo_root: Path,
) -> list[Path]:
    paths: list[Path] = []
    if not successful.empty:
        grouped = (
            successful.groupby(["suite", "profile", "method"], dropna=False)
            .agg(
                case_count=("case_id", "count"),
                warning_count=("warning", "sum"),
                median_soc_rmse=("soc_rmse", "median"),
                p90_soc_rmse=("soc_rmse", lambda values: values.quantile(0.9)),
                median_voltage_rmse_v=("voltage_rmse_v", "median"),
                median_runtime_mean_us=("runtime_mean_us", "median"),
            )
            .reset_index()
        )
        path = report_dir / "summary_by_suite_profile.csv"
        grouped.to_csv(path, index=False)
        paths.append(path)
    fit_records = model.metadata.get("fit", {}).get("records", [])
    if fit_records:
        path = report_dir / "surrogate_fit_by_trace.csv"
        pd.DataFrame(fit_records).to_csv(path, index=False)
        paths.append(path)
    return paths


def infer_case_labels(case_id: str, config: dict[str, Any]) -> dict[str, str]:
    suites = ["fresh_main", "temperature_bias", "sensor_bias", "aging_stress"]
    suite = "unknown"
    remainder = case_id
    for candidate in suites:
        prefix = f"{candidate}_"
        if case_id.startswith(prefix):
            suite = candidate
            remainder = case_id[len(prefix) :]
            break
    profiles = sorted(
        {str(profile) for run_cfg in config.get("training", {}).values() for profile in run_cfg.get("profiles", [])},
        key=len,
        reverse=True,
    )
    profile = "unknown"
    for candidate in profiles:
        if remainder == candidate or remainder.startswith(f"{candidate}_"):
            profile = candidate
            break
    return {"suite": suite, "profile": profile}


def write_figures_zh(
    *,
    rows: pd.DataFrame,
    traces: dict[str, pd.DataFrame],
    model: SPMeSurrogateModel,
    resources: dict[str, Any],
    config: dict[str, Any],
    figure_dir: Path,
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    configure_chinese_matplotlib()
    dpi = int(config["figures"]["dpi"])
    paths = []
    paths.append(plot_metric_bar(rows, "soc_rmse", "SOC RMSE", "SPMe动态EKF_SOC误差对比.png", figure_dir, dpi))
    paths.append(plot_metric_bar(rows, "voltage_rmse_v", "电压RMSE / V", "SPMe动态EKF_电压误差对比.png", figure_dir, dpi))
    paths.append(plot_warning_bar(rows, figure_dir, dpi))
    paths.append(plot_runtime_bar(rows, figure_dir, dpi))
    paths.append(plot_resource_bar(resources, figure_dir, dpi))
    tradeoff = plot_tradeoff(rows, resources, figure_dir, dpi)
    if tradeoff is not None:
        paths.append(tradeoff)
    trace_limit = int(config["figures"]["trace_limit"])
    for case_id in select_trace_cases(rows, traces, trace_limit):
        trace = traces[case_id]
        paths.append(plot_trace(case_id, trace, figure_dir, dpi))
    return [path for path in paths if path is not None]


def select_trace_cases(rows: pd.DataFrame, traces: dict[str, pd.DataFrame], trace_limit: int) -> list[str]:
    if trace_limit <= 0 or not traces:
        return []
    selected: list[str] = []
    spme_rows = rows[rows["method"] == "spme_dynamic_surrogate_ekf"].copy() if not rows.empty else pd.DataFrame()

    def add(case_id: str | None) -> None:
        if case_id and case_id in traces and case_id not in selected and len(selected) < trace_limit:
            selected.append(case_id)

    def worst_matching(predicate: Any) -> str | None:
        if spme_rows.empty:
            return None
        candidates = spme_rows[spme_rows["case_id"].map(lambda value: predicate(str(value)))]
        if candidates.empty:
            return None
        return str(candidates.sort_values("soc_rmse", ascending=False).iloc[0]["case_id"])

    add(worst_matching(lambda value: value.startswith("fresh_main_") and "constant_1c_discharge" in value))
    add(worst_matching(lambda value: value.startswith("fresh_main_") and any(name in value for name in ("dst_like_dynamic", "fuds_like_dynamic", "udds_like_mild"))))
    add(worst_matching(lambda value: value.startswith("aging_stress_")))
    add(worst_matching(lambda value: value.startswith("temperature_bias_")))
    if len(selected) < trace_limit and not spme_rows.empty:
        for case_id in spme_rows.sort_values("soc_rmse", ascending=False)["case_id"]:
            add(str(case_id))
            if len(selected) >= trace_limit:
                break
    if len(selected) < trace_limit:
        for case_id in traces:
            add(case_id)
            if len(selected) >= trace_limit:
                break
    return selected


def plot_metric_bar(rows: pd.DataFrame, column: str, ylabel: str, filename: str, figure_dir: Path, dpi: int) -> Path:
    summary = rows.groupby("method")[column].median().reindex(METHOD_LABELS.keys())
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    colors = [METHOD_COLOURS.get(method, "#777777") for method in summary.index]
    axis.bar([METHOD_LABELS.get(method, method) for method in summary.index], summary.values, color=colors)
    axis.set_ylabel(ylabel)
    axis.set_title(filename.replace(".png", "").replace("_", " "))
    axis.grid(True, axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    path = figure_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_warning_bar(rows: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    summary = rows.groupby("method")["warning"].sum().reindex(METHOD_LABELS.keys())
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.bar([METHOD_LABELS.get(method, method) for method in summary.index], summary.values, color=[METHOD_COLOURS.get(method, "#777777") for method in summary.index])
    axis.set_ylabel("告警数量")
    axis.set_title("SPMe动态EKF_宽工况告警对比")
    axis.grid(True, axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    path = figure_dir / "SPMe动态EKF_宽工况告警对比.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_runtime_bar(rows: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    summary = rows.groupby("method")["runtime_mean_us"].median().reindex(METHOD_LABELS.keys())
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.bar([METHOD_LABELS.get(method, method) for method in summary.index], summary.values, color=[METHOD_COLOURS.get(method, "#777777") for method in summary.index])
    axis.set_ylabel("平均单步时间 / us")
    axis.set_title("SPMe动态EKF_运行时间对比")
    axis.grid(True, axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    path = figure_dir / "SPMe动态EKF_运行时间对比.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_resource_bar(resources: dict[str, Any], figure_dir: Path, dpi: int) -> Path:
    rows = resources["methods"]
    labels = [item["method_label_zh"] for item in rows]
    flash = [item["flash_bytes_float64"] / 1024.0 for item in rows]
    ram = [item["ram_bytes_float64"] / 1024.0 for item in rows]
    x = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(8.8, 4.8))
    axis.bar(x - 0.18, flash, width=0.36, label="Flash/参数 KB", color="#4c78a8")
    axis.bar(x + 0.18, ram, width=0.36, label="运行RAM KB", color="#f58518")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=12)
    axis.set_ylabel("资源占用 / KB")
    axis.set_title("SPMe动态EKF_资源占用对比")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "SPMe动态EKF_资源占用对比.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_tradeoff(rows: pd.DataFrame, resources: dict[str, Any], figure_dir: Path, dpi: int) -> Path | None:
    metric = rows.groupby("method")["soc_rmse"].median()
    resource_map = {item["method"]: item for item in resources["methods"]}
    records = []
    for method, soc_rmse in metric.items():
        if method in resource_map:
            records.append((method, resource_map[method]["ram_bytes_float64"] / 1024.0, soc_rmse))
    if not records:
        return None
    fig, axis = plt.subplots(figsize=(7.5, 5.0))
    for method, ram_kb, soc_rmse in records:
        axis.scatter(ram_kb, soc_rmse, s=90, color=METHOD_COLOURS.get(method, "#777777"))
        axis.text(ram_kb, soc_rmse, METHOD_LABELS.get(method, method), fontsize=9, ha="left", va="bottom")
    axis.set_xlabel("运行RAM估算 / KB")
    axis.set_ylabel("median SOC RMSE")
    axis.set_title("精度_资源_运行时间权衡图")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "精度_资源_运行时间权衡图.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_trace(case_id: str, trace: pd.DataFrame, figure_dir: Path, dpi: int) -> Path:
    time_min = trace["time_s"].to_numpy(dtype=float) / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 8.0), sharex=True)
    axes[0].step(time_min, trace["true_current_a"], where="post", color="#111111")
    axes[0].set_ylabel("电流 / A")
    axes[1].plot(time_min, trace["true_soc"], label="真实SOC", color="#111111", linewidth=2)
    for method in ("coulomb_integral_baseline", "isothermal_voltage_observer", "spme_dynamic_surrogate_ekf", "thermal_voltage_observer"):
        column = "open_loop_soc" if method == "coulomb_integral_baseline" else f"{method}_soc_hat"
        if column in trace:
            axes[1].plot(time_min, trace[column], label=METHOD_LABELS[method], color=METHOD_COLOURS[method], alpha=0.9)
    axes[1].set_ylabel("SOC")
    axes[1].legend(loc="best", ncol=2)
    for method in ("isothermal_voltage_observer", "spme_dynamic_surrogate_ekf", "thermal_voltage_observer"):
        column = f"{method}_voltage_residual_v"
        if column in trace:
            axes[2].plot(time_min, trace[column], label=METHOD_LABELS[method], color=METHOD_COLOURS[method])
    axes[2].set_ylabel("电压残差 / V")
    axes[2].set_xlabel("时间 / min")
    axes[2].legend(loc="best", ncol=2)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.suptitle(f"SPMe动态EKF_典型时域跟踪\n{case_id}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    digest = hashlib.sha1(case_id.encode("utf-8")).hexdigest()[:8]
    safe_case_id = "".join(char if char.isalnum() else "_" for char in case_id)[:72]
    path = figure_dir / f"SPMe动态EKF_典型时域跟踪_{safe_case_id}_{digest}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def resource_estimate(model: SPMeSurrogateModel) -> dict[str, Any]:
    """Estimate embedded parameter Flash and runtime RAM in bytes."""

    spme_state_count = 2 + model.order
    spme_cov_count = spme_state_count * spme_state_count
    spme_temp_count = 24 + model.order + 2 * model.feature_count
    methods = [
        {
            "method": "coulomb_integral_baseline",
            "method_label_zh": METHOD_LABELS["coulomb_integral_baseline"],
            "flash_bytes_float64": 8 * 4,
            "ram_bytes_float64": 8 * 4,
        },
        {
            "method": "isothermal_voltage_observer",
            "method_label_zh": METHOD_LABELS["isothermal_voltage_observer"],
            "flash_bytes_float64": 8970,
            "ram_bytes_float64": 8 * (140 + 16),
        },
        {
            "method": "spme_dynamic_surrogate_ekf",
            "method_label_zh": METHOD_LABELS["spme_dynamic_surrogate_ekf"],
            "flash_bytes_float64": 8 * model.parameter_count,
            "ram_bytes_float64": 8 * (spme_state_count + spme_cov_count + spme_temp_count),
        },
        {
            "method": "thermal_voltage_observer",
            "method_label_zh": METHOD_LABELS["thermal_voltage_observer"],
            "flash_bytes_float64": 31951,
            "ram_bytes_float64": 8 * (700 + 24),
        },
    ]
    for item in methods:
        item["flash_bytes_float32"] = int(math.ceil(item["flash_bytes_float64"] / 2.0))
        item["ram_bytes_float32"] = int(math.ceil(item["ram_bytes_float64"] / 2.0))
    return {
        "note": "Estimates include model parameters and dominant online states; linker/runtime overhead is not included.",
        "methods": methods,
    }


def build_feature_matrix(
    *,
    soc: np.ndarray,
    c_rate: np.ndarray,
    temperature_k: np.ndarray,
    temp_center: float,
    temp_scale: float,
) -> np.ndarray:
    s = 2.0 * np.asarray(soc, dtype=float) - 1.0
    c = np.asarray(c_rate, dtype=float)
    t = (np.asarray(temperature_k, dtype=float) - float(temp_center)) / float(temp_scale)
    s2 = s * s
    c2 = c * c
    t2 = t * t
    return np.column_stack(
        [
            np.ones_like(s),
            s,
            c,
            t,
            s2,
            c2,
            t2,
            s2 * s,
            c2 * c,
            t2 * t,
            s * c,
            s * t,
            c * t,
            s2 * c,
            s * c2,
            s2 * t,
            s * t2,
            c2 * t,
            c * t2,
            s * c * t,
        ]
    )


def feature_names() -> list[str]:
    return [
        "1",
        "soc_scaled",
        "scheduled_c_rate",
        "temperature_scaled",
        "soc_scaled^2",
        "scheduled_c_rate^2",
        "temperature_scaled^2",
        "soc_scaled^3",
        "scheduled_c_rate^3",
        "temperature_scaled^3",
        "soc_scaled*scheduled_c_rate",
        "soc_scaled*temperature_scaled",
        "scheduled_c_rate*temperature_scaled",
        "soc_scaled^2*scheduled_c_rate",
        "soc_scaled*scheduled_c_rate^2",
        "soc_scaled^2*temperature_scaled",
        "soc_scaled*temperature_scaled^2",
        "scheduled_c_rate^2*temperature_scaled",
        "scheduled_c_rate*temperature_scaled^2",
        "soc_scaled*scheduled_c_rate*temperature_scaled",
    ]


def ridge_solve(x: np.ndarray, y: np.ndarray, ridge_lambda: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    penalty = float(ridge_lambda) * np.eye(x.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def evaluate_surrogate_fit(model: SPMeSurrogateModel, training: pd.DataFrame) -> dict[str, Any]:
    records = []
    for frame in iter_training_traces(training):
        predicted = surrogate_predict_trace(model, frame)
        error = predicted - frame["spme_voltage_v"].to_numpy(dtype=float)
        records.append(
            {
                "trace_id": str(frame["trace_id"].iloc[0]) if "trace_id" in frame else f"trace_{len(records):03d}",
                "profile": str(frame["profile"].iloc[0]) if "profile" in frame else "",
                "ambient_temperature_c": float(frame["ambient_temperature_c"].iloc[0]) if "ambient_temperature_c" in frame else float("nan"),
                "initial_soc_start": float(frame["initial_soc_start"].iloc[0]) if "initial_soc_start" in frame else float(frame["soc"].iloc[0]),
                "rmse_v": rmse(error),
                "max_abs_error_v": float(np.max(np.abs(error))),
            }
        )
    records_frame = pd.DataFrame(records)
    return {
        "trace_count": len(records),
        "median_voltage_rmse_v": float(np.median([item["rmse_v"] for item in records])),
        "max_trace_voltage_rmse_v": float(np.max([item["rmse_v"] for item in records])),
        "max_abs_error_v": float(np.max([item["max_abs_error_v"] for item in records])),
        "by_profile": summarize_fit_group(records_frame, "profile"),
        "by_temperature_c": summarize_fit_group(records_frame, "ambient_temperature_c"),
        "by_initial_soc": summarize_fit_group(records_frame, "initial_soc_start"),
        "records": records,
    }


def summarize_fit_group(records: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    if records.empty or column not in records:
        return []
    summary = []
    for value, group in records.groupby(column, sort=True, dropna=False):
        summary.append(
            {
                column: float(value) if isinstance(value, (float, np.floating)) else str(value),
                "trace_count": int(len(group)),
                "median_voltage_rmse_v": float(group["rmse_v"].median()),
                "max_trace_voltage_rmse_v": float(group["rmse_v"].max()),
                "max_abs_error_v": float(group["max_abs_error_v"].max()),
            }
        )
    return summary


def surrogate_predict_trace(model: SPMeSurrogateModel, frame: pd.DataFrame) -> np.ndarray:
    current = frame["current_a"].to_numpy(dtype=float)
    time_s = frame["time_s"].to_numpy(dtype=float)
    soc = frame["soc"].to_numpy(dtype=float)
    temperature = frame["cell_temperature_k"].to_numpy(dtype=float)
    voltage = np.empty(len(frame), dtype=float)
    bias = current[0]
    z = np.zeros(model.order, dtype=float)
    for index in range(len(frame)):
        dt = 0.0 if index == 0 else float(time_s[index] - time_s[index - 1])
        if dt > 0.0:
            alpha = 1.0 if model.current_bias_filter_tau_s <= 0.0 else dt / (model.current_bias_filter_tau_s + dt)
            bias += alpha * (current[index] - bias)
            a_diag = np.exp(-dt / np.maximum(model.tau_s, 1.0e-9))
            z = a_diag * z + (1.0 - a_diag) * (current[index] - bias)
        voltage[index] = model.voltage(
            soc=float(soc[index]),
            z=z,
            delta_current_a=float(current[index] - bias),
            scheduled_c_rate=float(bias / model.nominal_capacity_ah),
            temperature_k=float(temperature[index]),
        )
    return voltage


def output_paths(config: dict[str, Any], repo_root: Path, run_set: str) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "model_dir": repo_root / config["output"]["model_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def configure_chinese_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def write_markdown_report(payload: dict[str, Any], report_dir: Path) -> Path:
    path = report_dir / "stage17_spme_dynamic_surrogate_ekf_report.md"
    fit = payload.get("model_metadata", {}).get("fit", {})
    lines = [
        "# Stage 17 SPMe Dynamic Surrogate EKF",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Surrogate Fit",
        "",
        markdown_table(
            [
                {
                    "trace_count": fit.get("trace_count", ""),
                    "median_voltage_rmse_v": fit.get("median_voltage_rmse_v", ""),
                    "max_trace_voltage_rmse_v": fit.get("max_trace_voltage_rmse_v", ""),
                    "max_abs_error_v": fit.get("max_abs_error_v", ""),
                }
            ],
            ["trace_count", "median_voltage_rmse_v", "max_trace_voltage_rmse_v", "max_abs_error_v"],
        ),
        "",
        "## Method Summary",
        "",
        markdown_table(
            payload["method_summary"],
            ["method_label_zh", "case_count", "warning_count", "median_soc_rmse", "median_voltage_rmse_v", "median_runtime_mean_us"],
        ),
        "",
        "## Resource Summary",
        "",
        markdown_table(
            payload["resource_summary"]["methods"],
            ["method_label_zh", "flash_bytes_float64", "ram_bytes_float64", "flash_bytes_float32", "ram_bytes_float32"],
        ),
        "",
        "## Figures",
        "",
    ]
    for diagnostic in payload.get("diagnostic_csvs", []):
        lines.append(f"- diagnostic: `{diagnostic}`")
    for figure in payload["figures"]:
        lines.append(f"- `{figure}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def markdown_table(records: list[dict[str, Any]], columns: list[str]) -> str:
    if not records:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for record in records:
        lines.append("| " + " | ".join(format_cell(record.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def format_cell(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def read_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def rmse(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def finite_nanmax(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.max(finite))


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
