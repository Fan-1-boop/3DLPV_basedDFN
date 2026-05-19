"""Stage 14B global LPV-SID residual voltage model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from p2d_soc.global_lpv_residual import (
    ResidualTrace,
    apply_online_settings,
    first_available_column,
    json_sanitize,
    normalize,
    rmse,
    schedule_basis,
    simulate_base_trace,
)
from p2d_soc.thermal_lpv import ThermalLPVVoltageModel, load_thermal_lpv_model


ERROR_TOKEN_RE = re.compile(r"_err_[pm][0-9]+p[0-9]+")


@dataclass(frozen=True)
class SIDPreparedTrace:
    """One residual trajectory with base-model and SID regressors attached."""

    trace: ResidualTrace
    base_voltage_v: np.ndarray
    residual_v: np.ndarray
    input_u: np.ndarray
    mu: np.ndarray
    scheduled_c_rate: np.ndarray
    scheduled_temperature_k: np.ndarray
    delta_current_a: np.ndarray


@dataclass(frozen=True)
class SIDStateDataset:
    """Subspace state sequence and aligned samples for LPV state-space fitting."""

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    mu: np.ndarray
    x_next: np.ndarray
    u_next: np.ndarray
    mu_next: np.ndarray
    trace_ids: list[str]
    sample_indices: np.ndarray
    projection_mean: np.ndarray
    projection_scale: np.ndarray
    projection_vt: np.ndarray
    past_window: int
    future_window: int
    construction_method: str
    singular_values: np.ndarray
    projection_condition_uf: float
    projection_condition_zp: float
    hankel_row_count: int


class GlobalLPVSIDResidualModel:
    """Global LPV state-space model for dynamic voltage residuals."""

    def __init__(
        self,
        *,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        projection_mean: np.ndarray,
        projection_scale: np.ndarray,
        projection_vt: np.ndarray,
        schedule_min: dict[str, float],
        schedule_max: dict[str, float],
        nominal_capacity_ah: float,
        residual_clip_abs_v: float,
        max_state_norm: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.c = np.asarray(c, dtype=float)
        self.d = np.asarray(d, dtype=float)
        self.projection_mean = np.asarray(projection_mean, dtype=float)
        self.projection_scale = np.asarray(projection_scale, dtype=float)
        self.projection_vt = np.asarray(projection_vt, dtype=float)
        self.schedule_min = {str(key): float(value) for key, value in schedule_min.items()}
        self.schedule_max = {str(key): float(value) for key, value in schedule_max.items()}
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.residual_clip_abs_v = float(residual_clip_abs_v)
        self.max_state_norm = float(max_state_norm)
        self.metadata = metadata or {}
        self.order = int(self.a.shape[1])
        self.input_dim = int(self.b.shape[2])
        self.reset()

    def reset(self, initial_current_a: float | None = None) -> None:
        """Reset recursive LPV-SID state."""

        current = 0.0 if initial_current_a is None else float(initial_current_a)
        self.state = np.zeros(self.order, dtype=float)
        self.previous_current_c_rate = current / self.nominal_capacity_ah
        self.step_count = 0
        self.clip_count = 0
        self.fallback_count = 0
        self.state_reset_count = 0
        self.max_observed_state_norm = 0.0

    def predict_step(
        self,
        *,
        current_a: float,
        soc: float,
        temperature_k: float,
        scheduled_c_rate: float,
        delta_current_a: float | None = None,
    ) -> dict[str, Any]:
        """Predict one residual sample and advance the LPV state."""

        u, current_c_rate, delta_c_rate = self._input_vector(
            current_a=current_a,
            delta_current_a=delta_current_a,
        )
        mu = schedule_basis(
            soc=float(soc),
            scheduled_c_rate=float(scheduled_c_rate),
            temperature_k=float(temperature_k),
            schedule_min=self.schedule_min,
            schedule_max=self.schedule_max,
        )
        raw = float((self.c @ self.state + self.d @ u).reshape(-1)[0])
        fallback = bool(not np.isfinite(raw))
        if fallback:
            residual = 0.0
            self.fallback_count += 1
        else:
            residual = float(np.clip(raw, -self.residual_clip_abs_v, self.residual_clip_abs_v))
            if residual != raw:
                self.clip_count += 1

        next_state = self._state_step(mu=mu, u=u)
        state_norm = float(np.linalg.norm(next_state))
        if not np.all(np.isfinite(next_state)) or state_norm > self.max_state_norm:
            next_state = np.zeros_like(self.state)
            state_norm = 0.0
            self.state_reset_count += 1
            self.fallback_count += 1
        self.state = next_state
        self.previous_current_c_rate = current_c_rate
        self.max_observed_state_norm = max(self.max_observed_state_norm, state_norm)
        self.step_count += 1
        return {
            "residual_v": residual,
            "raw_residual_v": raw,
            "fallback": fallback,
            "clip_count": int(self.clip_count),
            "fallback_count": int(self.fallback_count),
            "state_reset_count": int(self.state_reset_count),
            "state_norm": float(state_norm),
            "max_state_norm": float(self.max_observed_state_norm),
            "order": int(self.order),
        }

    def simulate_trace(
        self,
        *,
        current_a: np.ndarray,
        soc: np.ndarray,
        temperature_k: np.ndarray,
        scheduled_c_rate: np.ndarray,
        delta_current_a: np.ndarray,
    ) -> dict[str, np.ndarray | int | float]:
        """Run recursive one-step simulation on a full trace."""

        current = np.asarray(current_a, dtype=float)
        residual = np.empty_like(current, dtype=float)
        raw = np.empty_like(current, dtype=float)
        state_norm = np.empty_like(current, dtype=float)
        self.reset(initial_current_a=float(current[0]))
        for index in range(current.size):
            result = self.predict_step(
                current_a=float(current[index]),
                soc=float(soc[index]),
                temperature_k=float(temperature_k[index]),
                scheduled_c_rate=float(scheduled_c_rate[index]),
                delta_current_a=float(delta_current_a[index]),
            )
            residual[index] = float(result["residual_v"])
            raw[index] = float(result["raw_residual_v"])
            state_norm[index] = float(result["state_norm"])
        return {
            "residual_v": residual,
            "raw_residual_v": raw,
            "state_norm": state_norm,
            "fallback_count": int(self.fallback_count),
            "clip_count": int(self.clip_count),
            "state_reset_count": int(self.state_reset_count),
            "max_state_norm": float(self.max_observed_state_norm),
        }

    def _input_vector(
        self,
        *,
        current_a: float,
        delta_current_a: float | None,
    ) -> tuple[np.ndarray, float, float]:
        current_c_rate = float(current_a) / self.nominal_capacity_ah
        if delta_current_a is None:
            delta_c_rate = current_c_rate - self.previous_current_c_rate
        else:
            delta_c_rate = float(delta_current_a) / self.nominal_capacity_ah
        return (
            np.asarray([1.0, current_c_rate, delta_c_rate], dtype=float),
            current_c_rate,
            delta_c_rate,
        )

    def _state_step(self, *, mu: np.ndarray, u: np.ndarray) -> np.ndarray:
        next_state = np.zeros(self.order, dtype=float)
        for index, weight in enumerate(mu):
            next_state += float(weight) * (self.a[index] @ self.state + self.b[index] @ u)
        return next_state


class ThermalLPVGlobalSIDResidualVoltageModel:
    """Thermal LPV voltage model with a global LPV-SID residual branch."""

    def __init__(
        self,
        *,
        thermal_lpv_model: ThermalLPVVoltageModel,
        residual_model: GlobalLPVSIDResidualModel,
    ) -> None:
        self.thermal_lpv_model = thermal_lpv_model
        self.residual_model = residual_model
        self.nominal_capacity_ah = float(thermal_lpv_model.nominal_capacity_ah)
        self.metadata = {
            "thermal_lpv_metadata": thermal_lpv_model.metadata,
            "global_lpv_sid_residual_metadata": residual_model.metadata,
        }

    @property
    def current_bias_filter_tau_s(self) -> float:
        return float(self.thermal_lpv_model.current_bias_filter_tau_s)

    @current_bias_filter_tau_s.setter
    def current_bias_filter_tau_s(self, value: float) -> None:
        self.thermal_lpv_model.current_bias_filter_tau_s = float(value)

    @property
    def temperature_filter_tau_s(self) -> float:
        return float(self.thermal_lpv_model.temperature_filter_tau_s)

    @temperature_filter_tau_s.setter
    def temperature_filter_tau_s(self, value: float) -> None:
        self.thermal_lpv_model.temperature_filter_tau_s = float(value)

    def reset(
        self,
        initial_bias_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        """Reset the base voltage model and SID residual state."""

        self.thermal_lpv_model.reset(
            initial_bias_current_a=initial_bias_current_a,
            initial_temperature_k=initial_temperature_k,
        )
        self.residual_model.reset(initial_current_a=initial_bias_current_a)

    def step(
        self,
        current_a: float,
        soc: float,
        temperature_k: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        """Return base thermal LPV voltage plus LPV-SID residual voltage."""

        base = self.thermal_lpv_model.step(
            current_a=current_a,
            soc=soc,
            temperature_k=temperature_k,
            dt_s=dt_s,
        )
        residual = self.residual_model.predict_step(
            current_a=float(current_a),
            soc=float(soc),
            temperature_k=float(base["scheduled_temperature_k"]),
            scheduled_c_rate=float(base["scheduled_c_rate"]),
            delta_current_a=float(base["delta_current_a"]),
        )
        base_voltage = float(base["voltage_terminal_v"])
        residual_v = float(residual["residual_v"])
        output = dict(base)
        output.update(
            {
                "voltage_terminal_v": float(base_voltage + residual_v),
                "dynamic_voltage_v": float(base["dynamic_voltage_v"] + residual_v),
                "thermal_lpv_voltage_pred_v": base_voltage,
                "thermal_lpv_dynamic_voltage_v": float(base["dynamic_voltage_v"]),
                "global_lpv_sid_residual_v": residual_v,
                "global_lpv_sid_raw_residual_v": float(residual["raw_residual_v"]),
                "global_lpv_sid_residual_fallback": bool(residual["fallback"]),
                "global_lpv_sid_residual_clip_count": int(residual["clip_count"]),
                "global_lpv_sid_residual_fallback_count": int(residual["fallback_count"]),
                "global_lpv_sid_state_reset_count": int(residual["state_reset_count"]),
                "global_lpv_sid_state_norm": float(residual["state_norm"]),
                "global_lpv_sid_max_state_norm": float(residual["max_state_norm"]),
            }
        )
        return output

    def baseline_voltage_at(self, soc: float, c_rate: float, temperature_k: float) -> float:
        """Delegate dVbase/dSOC support to the existing thermal LPV baseline table."""

        return self.thermal_lpv_model.baseline_voltage_at(soc, c_rate, temperature_k)

    def scheduling_weights(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> dict[str, Any]:
        """Delegate scheduling diagnostics to the base thermal LPV model."""

        return self.thermal_lpv_model.scheduling_weights(
            soc=soc,
            c_rate=c_rate,
            temperature_k=temperature_k,
        )


def fit_global_lpv_sid_residual_model(
    *,
    traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14b_config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Fit candidate LPV-SID residual models and write the best one."""

    if not traces:
        raise ValueError("No residual training traces were selected")
    thermal_model = load_thermal_lpv_model(thermal_model_dir)
    nominal_capacity_ah = float(thermal_model.nominal_capacity_ah)
    train_traces, validation_traces = split_traces_by_group(traces, stage14b_config)
    schedule_min, schedule_max = schedule_bounds(
        train_traces,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    prepared_train = prepare_sid_traces(
        traces=train_traces,
        thermal_model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage14b_config=stage14b_config,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    prepared_validation = prepare_sid_traces(
        traces=validation_traces,
        thermal_model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage14b_config=stage14b_config,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
    )

    candidates = []
    for order in [int(item) for item in stage14b_config["model"]["order_candidates"]]:
        candidate = fit_sid_candidate(
            order=order,
            prepared_train=prepared_train,
            prepared_validation=prepared_validation,
            schedule_min=schedule_min,
            schedule_max=schedule_max,
            nominal_capacity_ah=nominal_capacity_ah,
            stage14b_config=stage14b_config,
        )
        candidates.append(candidate)
    selected = select_candidate(candidates)
    metadata = write_global_lpv_sid_outputs(
        selected=selected,
        candidates=candidates,
        train_traces=train_traces,
        validation_traces=validation_traces,
        thermal_model_dir=thermal_model_dir,
        stage14b_config=stage14b_config,
        repo_root=repo_root,
    )
    return metadata


def collect_stage12c_sid_traces(
    *,
    config: dict[str, Any],
    repo_root: Path,
) -> list[ResidualTrace]:
    """Load Stage 12C trace CSVs for Stage 14B SID fitting."""

    trace_config = config["training_data"]
    traces: list[ResidualTrace] = []
    seen_groups: set[str] = set()
    for trace_dir_text in trace_config["trace_dirs"]:
        trace_dir = repo_root / trace_dir_text
        if not trace_dir.exists():
            continue
        for path in sorted(trace_dir.glob("*.csv")):
            if not include_trace_path(path, trace_config):
                continue
            trace = load_sid_trace(path, trace_config)
            if bool(trace_config.get("deduplicate_groups", True)):
                if trace.group_id in seen_groups:
                    continue
                seen_groups.add(trace.group_id)
            traces.append(trace)
    max_traces = trace_config.get("max_traces")
    if max_traces is not None:
        traces = traces[: int(max_traces)]
    return traces


def include_trace_path(path: Path, trace_config: dict[str, Any]) -> bool:
    """Return true if a Stage 12C trace path matches configured filters."""

    stem = path.stem
    include_suites = [str(item) for item in trace_config.get("include_suites", [])]
    if include_suites and not any(stem.startswith(f"{suite}_") for suite in include_suites):
        return False
    exclude_substrings = [str(item) for item in trace_config.get("exclude_substrings", [])]
    return not any(item in stem for item in exclude_substrings)


def load_sid_trace(path: Path, trace_config: dict[str, Any]) -> ResidualTrace:
    """Load the required columns from one Stage 12C trace CSV."""

    frame = pd.read_csv(path)
    voltage_column = first_available_column(frame, trace_config["voltage_column_priority"])
    return ResidualTrace(
        trace_id=path.stem,
        group_id=stage12c_group_id(path.stem),
        source_path=path,
        time_s=np.asarray(frame[str(trace_config["time_column"])], dtype=float),
        current_a=np.asarray(frame[str(trace_config["current_column"])], dtype=float),
        soc=np.asarray(frame[str(trace_config["soc_column"])], dtype=float),
        temperature_k=np.asarray(frame[str(trace_config["temperature_column"])], dtype=float),
        voltage_target_v=np.asarray(frame[voltage_column], dtype=float),
    )


def stage12c_group_id(stem: str) -> str:
    """Remove requested initial-error token while keeping profile/aging scenario identity."""

    return ERROR_TOKEN_RE.sub("", str(stem))


def split_traces_by_group(
    traces: list[ResidualTrace],
    config: dict[str, Any],
) -> tuple[list[ResidualTrace], list[ResidualTrace]]:
    """Split traces by group id for leakage-resistant validation."""

    split_config = config["split"]
    validation_fraction = float(split_config["validation_fraction"])
    validation_modulo = max(2, int(round(1.0 / validation_fraction)))
    seed = str(split_config.get("seed", "stage14b"))
    validation: list[ResidualTrace] = []
    train: list[ResidualTrace] = []
    for trace in traces:
        digest = hashlib.sha256(f"{seed}:{trace.group_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % validation_modulo
        if bucket == 0:
            validation.append(trace)
        else:
            train.append(trace)
    if not validation and len(train) > 1:
        validation = [train.pop()]
    if not train:
        raise ValueError("Training split is empty")
    return train, validation


def schedule_bounds(
    traces: list[ResidualTrace],
    *,
    nominal_capacity_ah: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Build min/max normalization bounds from selected traces."""

    soc = np.concatenate([trace.soc for trace in traces])
    c_rate = np.concatenate([trace.current_a / float(nominal_capacity_ah) for trace in traces])
    temperature = np.concatenate([trace.temperature_k for trace in traces])
    return (
        {
            "soc": float(np.nanmin(soc)),
            "scheduled_c_rate": float(np.nanmin(c_rate)),
            "temperature_k": float(np.nanmin(temperature)),
        },
        {
            "soc": float(np.nanmax(soc)),
            "scheduled_c_rate": float(np.nanmax(c_rate)),
            "temperature_k": float(np.nanmax(temperature)),
        },
    )


def prepare_sid_traces(
    *,
    traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14b_config: dict[str, Any],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
    nominal_capacity_ah: float,
) -> list[SIDPreparedTrace]:
    """Build residual, input, and scheduling arrays for SID fitting."""

    prepared = []
    for trace in traces:
        base = simulate_base_trace(
            trace=trace,
            thermal_model_dir=thermal_model_dir,
            stage7_config=stage7_config,
            stage14_config=stage14b_config,
        )
        current_c_rate = trace.current_a / float(nominal_capacity_ah)
        delta_current_c_rate = np.asarray(base["delta_current_a"], dtype=float) / float(
            nominal_capacity_ah
        )
        input_u = np.column_stack(
            [
                np.ones_like(current_c_rate),
                current_c_rate,
                delta_current_c_rate,
            ]
        )
        mu = np.vstack(
            [
                schedule_basis(
                    soc=float(trace.soc[index]),
                    scheduled_c_rate=float(np.asarray(base["scheduled_c_rate"])[index]),
                    temperature_k=float(np.asarray(base["scheduled_temperature_k"])[index]),
                    schedule_min=schedule_min,
                    schedule_max=schedule_max,
                )
                for index in range(trace.time_s.size)
            ]
        )
        prepared.append(
            SIDPreparedTrace(
                trace=trace,
                base_voltage_v=np.asarray(base["voltage_base_v"], dtype=float),
                residual_v=trace.voltage_target_v - np.asarray(base["voltage_base_v"], dtype=float),
                input_u=input_u,
                mu=mu,
                scheduled_c_rate=np.asarray(base["scheduled_c_rate"], dtype=float),
                scheduled_temperature_k=np.asarray(base["scheduled_temperature_k"], dtype=float),
                delta_current_a=np.asarray(base["delta_current_a"], dtype=float),
            )
        )
    return prepared


def fit_sid_candidate(
    *,
    order: int,
    prepared_train: list[SIDPreparedTrace],
    prepared_validation: list[SIDPreparedTrace],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
    nominal_capacity_ah: float,
    stage14b_config: dict[str, Any],
) -> dict[str, Any]:
    """Fit one LPV-SID candidate order and evaluate it recursively."""

    model_config = stage14b_config["model"]
    construction_method = str(model_config.get("state_construction", "past_pca"))
    if construction_method == "predictor_moesp":
        dataset = build_predictor_moesp_state_dataset(
            traces=prepared_train,
            order=order,
            past_window=int(model_config["past_window"]),
            future_window=int(model_config["future_window"]),
            projection_ridge_lambda=float(model_config.get("projection_ridge_lambda", 1.0e-8)),
        )
    elif construction_method == "past_pca":
        dataset = build_sid_state_dataset(
            traces=prepared_train,
            order=order,
            past_window=int(model_config["past_window"]),
        )
    else:
        raise ValueError(f"Unsupported SID state construction method: {construction_method}")
    c, d = fit_output_matrices(
        x=dataset.x,
        u=dataset.u,
        y=dataset.y,
        ridge_lambda=float(model_config["output_ridge_lambda"]),
    )
    a, b = fit_lpv_state_matrices(
        x=dataset.x,
        u=dataset.u,
        mu=dataset.mu,
        x_next=dataset.x_next,
        ridge_lambda=float(model_config["state_ridge_lambda"]),
    )
    model = GlobalLPVSIDResidualModel(
        a=a,
        b=b,
        c=c,
        d=d,
        projection_mean=dataset.projection_mean,
        projection_scale=dataset.projection_scale,
        projection_vt=dataset.projection_vt,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
        residual_clip_abs_v=float(model_config["residual_clip_abs_v"]),
        max_state_norm=float(model_config["max_state_norm"]),
    )
    train_metrics = validate_sid_model(model=model, traces=prepared_train)
    validation_metrics = validate_sid_model(model=model, traces=prepared_validation)
    max_pole_abs = max_scheduled_pole_abs(
        a=a,
        prepared_traces=prepared_train + prepared_validation,
        sample_stride=int(model_config["stability_sample_stride"]),
    )
    passed_stability = bool(max_pole_abs <= float(model_config["max_discrete_pole_abs"]))
    passed_validation = bool(
        validation_metrics["trace_count"] > 0
        and validation_metrics["median_corrected_voltage_rmse_v"]
        < validation_metrics["median_base_voltage_rmse_v"]
        and validation_metrics["total_fallback_count"] == 0
        and passed_stability
    )
    return {
        "order": int(order),
        "model": model,
        "dataset": dataset,
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "max_scheduled_pole_abs": float(max_pole_abs),
        "passed_stability": passed_stability,
        "passed_validation": passed_validation,
    }


def build_sid_state_dataset(
    *,
    traces: list[SIDPreparedTrace],
    order: int,
    past_window: int,
) -> SIDStateDataset:
    """Estimate a low-order state sequence from past input/output Hankel blocks."""

    z_rows = []
    row_refs: list[tuple[int, int]] = []
    for trace_index, trace in enumerate(traces):
        for sample_index in range(past_window, trace.residual_v.size):
            z_rows.append(past_feature(trace, sample_index, past_window))
            row_refs.append((trace_index, sample_index))
    if not z_rows:
        raise ValueError("No SID Hankel rows were generated")
    z = np.vstack(z_rows)
    mean = np.mean(z, axis=0)
    scale = np.std(z, axis=0)
    scale[scale < 1.0e-12] = 1.0
    z_scaled = (z - mean) / scale
    _, singular_values, vt = np.linalg.svd(z_scaled, full_matrices=False)
    projection_vt = vt[:order].copy()
    states = z_scaled @ projection_vt.T
    if singular_values.size >= order:
        normalizer = np.maximum(np.sqrt(singular_values[:order]), 1.0e-12)
        states = states / normalizer

    state_by_ref = {
        (trace_index, sample_index): states[row_index]
        for row_index, (trace_index, sample_index) in enumerate(row_refs)
    }
    x = []
    y = []
    u = []
    mu = []
    x_next = []
    u_next = []
    mu_next = []
    trace_ids = []
    sample_indices = []
    for trace_index, trace in enumerate(traces):
        for sample_index in range(past_window, trace.residual_v.size - 1):
            current_key = (trace_index, sample_index)
            next_key = (trace_index, sample_index + 1)
            if current_key not in state_by_ref or next_key not in state_by_ref:
                continue
            x.append(state_by_ref[current_key])
            x_next.append(state_by_ref[next_key])
            y.append(float(trace.residual_v[sample_index]))
            u.append(trace.input_u[sample_index])
            mu.append(trace.mu[sample_index])
            u_next.append(trace.input_u[sample_index + 1])
            mu_next.append(trace.mu[sample_index + 1])
            trace_ids.append(trace.trace.trace_id)
            sample_indices.append(sample_index)
    return SIDStateDataset(
        x=np.asarray(x, dtype=float),
        y=np.asarray(y, dtype=float),
        u=np.asarray(u, dtype=float),
        mu=np.asarray(mu, dtype=float),
        x_next=np.asarray(x_next, dtype=float),
        u_next=np.asarray(u_next, dtype=float),
        mu_next=np.asarray(mu_next, dtype=float),
        trace_ids=trace_ids,
        sample_indices=np.asarray(sample_indices, dtype=int),
        projection_mean=mean,
        projection_scale=scale,
        projection_vt=projection_vt,
        past_window=int(past_window),
        future_window=0,
        construction_method="past_pca",
        singular_values=np.asarray(singular_values, dtype=float),
        projection_condition_uf=0.0,
        projection_condition_zp=float(np.linalg.cond(z_scaled.T @ z_scaled)),
        hankel_row_count=int(z.shape[0]),
    )


def past_feature(trace: SIDPreparedTrace, sample_index: int, past_window: int) -> np.ndarray:
    """Return one past-window block-Hankel feature row."""

    blocks = []
    for lag in range(1, past_window + 1):
        index = sample_index - lag
        blocks.append(np.asarray([trace.residual_v[index]], dtype=float))
        blocks.append(np.asarray(trace.input_u[index], dtype=float))
        blocks.append(np.asarray(trace.mu[index], dtype=float))
    return np.concatenate(blocks)


def build_predictor_moesp_state_dataset(
    *,
    traces: list[SIDPreparedTrace],
    order: int,
    past_window: int,
    future_window: int,
    projection_ridge_lambda: float,
) -> SIDStateDataset:
    """Estimate state sequence with a predictor-form MOESP-style projection."""

    z_rows = []
    uf_rows = []
    yf_rows = []
    row_refs: list[tuple[int, int]] = []
    for trace_index, trace in enumerate(traces):
        lifted_input = lifted_lpv_input(trace)
        last_state_index = trace.residual_v.size - int(future_window)
        if last_state_index < int(past_window):
            continue
        for sample_index in range(int(past_window), last_state_index + 1):
            z_rows.append(
                past_predictor_feature(
                    residual_v=trace.residual_v,
                    lifted_input=lifted_input,
                    sample_index=sample_index,
                    past_window=int(past_window),
                )
            )
            uf_rows.append(window_feature(lifted_input, sample_index, int(future_window)))
            yf_rows.append(
                np.asarray(
                    trace.residual_v[sample_index : sample_index + int(future_window)],
                    dtype=float,
                )
            )
            row_refs.append((trace_index, sample_index))

    if not z_rows:
        raise ValueError("No strict SID Hankel rows were generated")

    z = np.vstack(z_rows)
    uf = np.vstack(uf_rows)
    yf = np.vstack(yf_rows)
    z_scaled, z_mean, z_scale = standardize_columns(z)
    uf_scaled, _, _ = standardize_columns(uf)
    yf_mean = np.mean(yf, axis=0)
    yf_centered = yf - yf_mean

    y_perp = residualize_against(yf_centered, uf_scaled, projection_ridge_lambda)
    z_perp = residualize_against(z_scaled, uf_scaled, projection_ridge_lambda)
    y_projected = z_perp @ ridge_solve(
        z_perp,
        y_perp,
        ridge_lambda=float(projection_ridge_lambda),
    )
    u_svd, singular_values, vt = np.linalg.svd(y_projected, full_matrices=False)
    if order > u_svd.shape[1]:
        raise ValueError(
            f"Requested SID order {order} exceeds projected output rank {u_svd.shape[1]}"
        )
    states = u_svd[:, :order] * np.sqrt(np.maximum(singular_values[:order], 1.0e-18))
    projection_vt = vt[:order].copy()

    state_by_ref = {
        (trace_index, sample_index): states[row_index]
        for row_index, (trace_index, sample_index) in enumerate(row_refs)
    }
    x = []
    y = []
    u = []
    mu = []
    x_next = []
    u_next = []
    mu_next = []
    trace_ids = []
    sample_indices = []
    for trace_index, trace in enumerate(traces):
        last_transition_index = trace.residual_v.size - int(future_window)
        for sample_index in range(int(past_window), last_transition_index):
            current_key = (trace_index, sample_index)
            next_key = (trace_index, sample_index + 1)
            if current_key not in state_by_ref or next_key not in state_by_ref:
                continue
            x.append(state_by_ref[current_key])
            x_next.append(state_by_ref[next_key])
            y.append(float(trace.residual_v[sample_index]))
            u.append(trace.input_u[sample_index])
            mu.append(trace.mu[sample_index])
            u_next.append(trace.input_u[sample_index + 1])
            mu_next.append(trace.mu[sample_index + 1])
            trace_ids.append(trace.trace.trace_id)
            sample_indices.append(sample_index)

    if not x:
        raise ValueError("No strict SID transition rows were generated")

    return SIDStateDataset(
        x=np.asarray(x, dtype=float),
        y=np.asarray(y, dtype=float),
        u=np.asarray(u, dtype=float),
        mu=np.asarray(mu, dtype=float),
        x_next=np.asarray(x_next, dtype=float),
        u_next=np.asarray(u_next, dtype=float),
        mu_next=np.asarray(mu_next, dtype=float),
        trace_ids=trace_ids,
        sample_indices=np.asarray(sample_indices, dtype=int),
        projection_mean=yf_mean,
        projection_scale=np.ones_like(yf_mean, dtype=float),
        projection_vt=projection_vt,
        past_window=int(past_window),
        future_window=int(future_window),
        construction_method="predictor_moesp",
        singular_values=np.asarray(singular_values, dtype=float),
        projection_condition_uf=design_condition(uf_scaled),
        projection_condition_zp=design_condition(z_perp),
        hankel_row_count=int(yf.shape[0]),
    )


def lifted_lpv_input(trace: SIDPreparedTrace) -> np.ndarray:
    """Return kron(mu[k], u[k]) rows used as LPV lifted inputs."""

    return np.hstack(
        [trace.mu[:, [index]] * trace.input_u for index in range(trace.mu.shape[1])]
    )


def past_predictor_feature(
    *,
    residual_v: np.ndarray,
    lifted_input: np.ndarray,
    sample_index: int,
    past_window: int,
) -> np.ndarray:
    """Return the past instrumental-variable Hankel row for one sample."""

    start = int(sample_index) - int(past_window)
    stop = int(sample_index)
    past_y = np.asarray(residual_v[start:stop], dtype=float).reshape(-1, 1)
    past_u = np.asarray(lifted_input[start:stop], dtype=float)
    return np.column_stack([past_y, past_u]).reshape(-1)


def window_feature(values: np.ndarray, sample_index: int, window: int) -> np.ndarray:
    """Flatten one future Hankel block in chronological order."""

    return np.asarray(values[sample_index : sample_index + window], dtype=float).reshape(-1)


def standardize_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standardized matrix plus column mean/scale."""

    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale[scale < 1.0e-12] = 1.0
    return (values - mean) / scale, mean, scale


def residualize_against(
    values: np.ndarray,
    basis: np.ndarray,
    ridge_lambda: float,
) -> np.ndarray:
    """Remove the ridge projection of values onto basis columns."""

    coefficients = ridge_solve(
        basis,
        values,
        ridge_lambda=float(ridge_lambda),
    )
    return values - basis @ coefficients


def design_condition(values: np.ndarray) -> float:
    """Return a finite-ish condition diagnostic for a design matrix."""

    if values.size == 0:
        return 0.0
    singular_values = np.linalg.svd(values, compute_uv=False)
    if singular_values.size == 0:
        return 0.0
    smallest = float(np.min(singular_values))
    largest = float(np.max(singular_values))
    if smallest <= 1.0e-15:
        return float("inf")
    return float(largest / smallest)


def fit_output_matrices(
    *,
    x: np.ndarray,
    u: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit y = Cx + Du."""

    phi = np.column_stack([x, u])
    theta = ridge_solve(phi, y.reshape(-1, 1), ridge_lambda=float(ridge_lambda))
    order = x.shape[1]
    c = theta[:order].T
    d = theta[order:].T
    return c, d


def fit_lpv_state_matrices(
    *,
    x: np.ndarray,
    u: np.ndarray,
    mu: np.ndarray,
    x_next: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit x[k+1] = sum_i mu_i[k] (A_i x[k] + B_i u[k])."""

    order = x.shape[1]
    input_dim = u.shape[1]
    basis_count = mu.shape[1]
    block = np.column_stack([x, u])
    phi = np.hstack([mu[:, [i]] * block for i in range(basis_count)])
    theta = ridge_solve(phi, x_next, ridge_lambda=float(ridge_lambda))
    a = np.empty((basis_count, order, order), dtype=float)
    b = np.empty((basis_count, order, input_dim), dtype=float)
    width = order + input_dim
    for index in range(basis_count):
        coeff = theta[index * width : (index + 1) * width, :]
        a[index] = coeff[:order, :].T
        b[index] = coeff[order:, :].T
    return a, b


def ridge_solve(x: np.ndarray, y: np.ndarray, *, ridge_lambda: float) -> np.ndarray:
    """Solve ridge-regularized least squares."""

    xtx = x.T @ x
    penalty = float(ridge_lambda) * np.eye(xtx.shape[0], dtype=float)
    return np.linalg.solve(xtx + penalty, x.T @ y)


def validate_sid_model(
    *,
    model: GlobalLPVSIDResidualModel,
    traces: list[SIDPreparedTrace],
) -> dict[str, Any]:
    """Compute recursive voltage-residual metrics for one split."""

    if not traces:
        return {
            "trace_count": 0,
            "median_base_voltage_rmse_v": float("nan"),
            "median_corrected_voltage_rmse_v": float("nan"),
            "median_residual_rmse_v": float("nan"),
            "median_voltage_rmse_delta_v": float("nan"),
            "corrected_better_count": 0,
            "total_fallback_count": 0,
            "total_clip_count": 0,
            "total_state_reset_count": 0,
            "max_state_norm": 0.0,
            "rows": [],
        }
    rows = []
    for trace in traces:
        simulation = model.simulate_trace(
            current_a=trace.trace.current_a,
            soc=trace.trace.soc,
            temperature_k=trace.scheduled_temperature_k,
            scheduled_c_rate=trace.scheduled_c_rate,
            delta_current_a=trace.delta_current_a,
        )
        residual_hat = np.asarray(simulation["residual_v"], dtype=float)
        corrected_error = trace.residual_v - residual_hat
        rows.append(
            {
                "trace_id": trace.trace.trace_id,
                "group_id": trace.trace.group_id,
                "base_voltage_rmse_v": rmse(trace.residual_v),
                "corrected_voltage_rmse_v": rmse(corrected_error),
                "residual_rmse_v": rmse(corrected_error),
                "fallback_count": int(simulation["fallback_count"]),
                "clip_count": int(simulation["clip_count"]),
                "state_reset_count": int(simulation["state_reset_count"]),
                "max_state_norm": float(simulation["max_state_norm"]),
            }
        )
    frame = pd.DataFrame(rows)
    return {
        "trace_count": int(len(rows)),
        "median_base_voltage_rmse_v": float(frame["base_voltage_rmse_v"].median()),
        "median_corrected_voltage_rmse_v": float(
            frame["corrected_voltage_rmse_v"].median()
        ),
        "median_residual_rmse_v": float(frame["residual_rmse_v"].median()),
        "median_voltage_rmse_delta_v": float(
            (frame["base_voltage_rmse_v"] - frame["corrected_voltage_rmse_v"]).median()
        ),
        "corrected_better_count": int(
            (frame["corrected_voltage_rmse_v"] < frame["base_voltage_rmse_v"]).sum()
        ),
        "total_fallback_count": int(frame["fallback_count"].sum()),
        "total_clip_count": int(frame["clip_count"].sum()),
        "total_state_reset_count": int(frame["state_reset_count"].sum()),
        "max_state_norm": float(frame["max_state_norm"].max()),
        "rows": rows,
    }


def max_scheduled_pole_abs(
    *,
    a: np.ndarray,
    prepared_traces: list[SIDPreparedTrace],
    sample_stride: int,
) -> float:
    """Compute the largest sampled pole magnitude of the scheduled A matrix."""

    max_abs = 0.0
    stride = max(1, int(sample_stride))
    for trace in prepared_traces:
        for mu in trace.mu[::stride]:
            scheduled_a = np.einsum("i,ijk->jk", mu, a)
            if scheduled_a.size == 0:
                continue
            poles = np.linalg.eigvals(scheduled_a)
            max_abs = max(max_abs, float(np.max(np.abs(poles))))
    return max_abs


def select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the stable candidate with the lowest validation RMSE, tie-breaking by order."""

    passed = [candidate for candidate in candidates if candidate["passed_validation"]]
    pool = passed if passed else candidates
    return sorted(
        pool,
        key=lambda item: (
            float(item["validation_metrics"]["median_corrected_voltage_rmse_v"]),
            int(item["order"]),
        ),
    )[0]


def load_global_lpv_sid_residual_model(path: str | Path) -> GlobalLPVSIDResidualModel:
    """Load a saved Stage 14B global LPV-SID residual model."""

    base_path = Path(path)
    if base_path.is_dir():
        npz_path = base_path / "global_lpv_sid_residual_model.npz"
        metadata_path = base_path / "metadata.json"
    else:
        npz_path = base_path
        metadata_path = base_path.with_name("metadata.json")
    data = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return GlobalLPVSIDResidualModel(
        a=data["A"],
        b=data["B"],
        c=data["C"],
        d=data["D"],
        projection_mean=data["projection_mean"],
        projection_scale=data["projection_scale"],
        projection_vt=data["projection_vt"],
        schedule_min={
            "soc": float(data["schedule_min_soc"]),
            "scheduled_c_rate": float(data["schedule_min_scheduled_c_rate"]),
            "temperature_k": float(data["schedule_min_temperature_k"]),
        },
        schedule_max={
            "soc": float(data["schedule_max_soc"]),
            "scheduled_c_rate": float(data["schedule_max_scheduled_c_rate"]),
            "temperature_k": float(data["schedule_max_temperature_k"]),
        },
        nominal_capacity_ah=float(data["nominal_capacity_ah"]),
        residual_clip_abs_v=float(data["residual_clip_abs_v"]),
        max_state_norm=float(data["max_state_norm"]),
        metadata=metadata,
    )


def load_global_lpv_sid_residual_voltage_model(
    *,
    residual_model_dir: str | Path,
    thermal_lpv_model_dir: str | Path,
) -> ThermalLPVGlobalSIDResidualVoltageModel:
    """Load the Stage 14B wrapper voltage model used by SOC observers."""

    return ThermalLPVGlobalSIDResidualVoltageModel(
        thermal_lpv_model=load_thermal_lpv_model(thermal_lpv_model_dir),
        residual_model=load_global_lpv_sid_residual_model(residual_model_dir),
    )


def write_global_lpv_sid_outputs(
    *,
    selected: dict[str, Any],
    candidates: list[dict[str, Any]],
    train_traces: list[ResidualTrace],
    validation_traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage14b_config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Write selected model and candidate reports."""

    output = stage14b_config["output"]
    model_dir = repo_root / output["model_dir"]
    report_dir = repo_root / output["report_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model: GlobalLPVSIDResidualModel = selected["model"]
    dataset: SIDStateDataset = selected["dataset"]
    npz_path = model_dir / "global_lpv_sid_residual_model.npz"
    np.savez_compressed(
        npz_path,
        A=model.a,
        B=model.b,
        C=model.c,
        D=model.d,
        projection_mean=dataset.projection_mean,
        projection_scale=dataset.projection_scale,
        projection_vt=dataset.projection_vt,
        schedule_min_soc=np.array(model.schedule_min["soc"], dtype=float),
        schedule_min_scheduled_c_rate=np.array(
            model.schedule_min["scheduled_c_rate"],
            dtype=float,
        ),
        schedule_min_temperature_k=np.array(
            model.schedule_min["temperature_k"],
            dtype=float,
        ),
        schedule_max_soc=np.array(model.schedule_max["soc"], dtype=float),
        schedule_max_scheduled_c_rate=np.array(
            model.schedule_max["scheduled_c_rate"],
            dtype=float,
        ),
        schedule_max_temperature_k=np.array(
            model.schedule_max["temperature_k"],
            dtype=float,
        ),
        nominal_capacity_ah=np.array(model.nominal_capacity_ah, dtype=float),
        residual_clip_abs_v=np.array(model.residual_clip_abs_v, dtype=float),
        max_state_norm=np.array(model.max_state_norm, dtype=float),
        order=np.array(model.order, dtype=int),
        input_dim=np.array(model.input_dim, dtype=int),
        past_window=np.array(dataset.past_window, dtype=int),
        future_window=np.array(dataset.future_window, dtype=int),
        singular_values=dataset.singular_values,
    )
    candidate_rows = [candidate_summary(candidate) for candidate in candidates]
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_role": "global_lpv_sid_dynamic_residual_voltage_branch",
        "stage": "14B",
        "target": "V_truth - V_base_existing_thermal_lpv_voltage",
        "does_not_use_loewner": True,
        "source_thermal_lpv_model_dir": str(thermal_model_dir.relative_to(repo_root)),
        "selected_order": int(selected["order"]),
        "model": {
            "type": str(stage14b_config["model"].get("type", "global_lpv_sid_residual")),
            "state_construction": dataset.construction_method,
            "state_equation": "x_next=sum_i mu_i*(A_i*x+B_i*u)",
            "output_equation": "y=C*x+D*u",
            "basis": [
                "1",
                "soc",
                "scheduled_c_rate",
                "temperature_k",
                "soc*scheduled_c_rate",
                "soc*temperature_k",
                "scheduled_c_rate*temperature_k",
            ],
            "input": ["1", "current_c_rate", "delta_current_c_rate"],
            "order": int(model.order),
            "past_window": int(dataset.past_window),
            "future_window": int(dataset.future_window),
            "residual_clip_abs_v": float(model.residual_clip_abs_v),
            "max_state_norm": float(model.max_state_norm),
            "max_scheduled_pole_abs": float(selected["max_scheduled_pole_abs"]),
            "hankel_row_count": int(dataset.hankel_row_count),
            "projection_condition_uf": float(dataset.projection_condition_uf),
            "projection_condition_zp": float(dataset.projection_condition_zp),
            "singular_values": [float(value) for value in dataset.singular_values[:12]],
        },
        "training": {
            "train_trace_count": int(len(train_traces)),
            "validation_trace_count": int(len(validation_traces)),
            "train_trace_ids": [trace.trace_id for trace in train_traces],
            "validation_trace_ids": [trace.trace_id for trace in validation_traces],
        },
        "selected_metrics": {
            "train": without_rows(selected["train_metrics"]),
            "validation": without_rows(selected["validation_metrics"]),
        },
        "candidate_summary": candidate_rows,
        "output_files": {
            "model_npz": str(npz_path.relative_to(repo_root)),
            "metadata_json": str((model_dir / "metadata.json").relative_to(repo_root)),
            "model_py": str((model_dir / "model.py").relative_to(repo_root)),
            "summary_json": str((report_dir / "summary.json").relative_to(repo_root)),
            "summary_csv": str((report_dir / "summary.csv").relative_to(repo_root)),
            "candidates_csv": str((report_dir / "candidates.csv").relative_to(repo_root)),
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(json_sanitize(metadata), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (model_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")
    pd.DataFrame(candidate_rows).to_csv(report_dir / "candidates.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train", **without_rows(selected["train_metrics"])},
            {"split": "validation", **without_rows(selected["validation_metrics"])},
        ]
    ).to_csv(report_dir / "summary.csv", index=False)
    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": stage14b_config,
        "model_metadata": metadata,
        "candidates": [
            {
                **candidate_summary(candidate),
                "train_rows": candidate["train_metrics"]["rows"],
                "validation_rows": candidate["validation_metrics"]["rows"],
            }
            for candidate in candidates
        ],
    }
    (report_dir / "summary.json").write_text(
        json.dumps(json_sanitize(summary_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def candidate_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    """Return one compact candidate report row."""

    dataset: SIDStateDataset = candidate["dataset"]
    return {
        "order": int(candidate["order"]),
        "state_construction": dataset.construction_method,
        "hankel_row_count": int(dataset.hankel_row_count),
        "projection_condition_uf": float(dataset.projection_condition_uf),
        "projection_condition_zp": float(dataset.projection_condition_zp),
        "leading_singular_value": float(dataset.singular_values[0])
        if dataset.singular_values.size
        else 0.0,
        "passed_validation": bool(candidate["passed_validation"]),
        "passed_stability": bool(candidate["passed_stability"]),
        "max_scheduled_pole_abs": float(candidate["max_scheduled_pole_abs"]),
        "train_trace_count": int(candidate["train_metrics"]["trace_count"]),
        "train_median_base_voltage_rmse_v": float(
            candidate["train_metrics"]["median_base_voltage_rmse_v"]
        ),
        "train_median_corrected_voltage_rmse_v": float(
            candidate["train_metrics"]["median_corrected_voltage_rmse_v"]
        ),
        "train_total_fallback_count": int(candidate["train_metrics"]["total_fallback_count"]),
        "validation_trace_count": int(candidate["validation_metrics"]["trace_count"]),
        "validation_median_base_voltage_rmse_v": float(
            candidate["validation_metrics"]["median_base_voltage_rmse_v"]
        ),
        "validation_median_corrected_voltage_rmse_v": float(
            candidate["validation_metrics"]["median_corrected_voltage_rmse_v"]
        ),
        "validation_total_fallback_count": int(
            candidate["validation_metrics"]["total_fallback_count"]
        ),
        "validation_corrected_better_count": int(
            candidate["validation_metrics"]["corrected_better_count"]
        ),
    }


def without_rows(metrics: dict[str, Any]) -> dict[str, Any]:
    """Drop per-trace rows from compact metadata sections."""

    return {key: value for key, value in metrics.items() if key != "rows"}


def _model_py_source() -> str:
    return '''"""Global LPV-SID residual voltage model facade."""

from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.global_lpv_sid import load_global_lpv_sid_residual_model


_MODEL = load_global_lpv_sid_residual_model(HERE)
METADATA = _MODEL.metadata


def load_model():
    return load_global_lpv_sid_residual_model(HERE)


def reset(initial_current_a=None):
    return _MODEL.reset(initial_current_a=initial_current_a)


def predict_step(current_a, soc, temperature_k, scheduled_c_rate, delta_current_a=None):
    return _MODEL.predict_step(
        current_a=current_a,
        soc=soc,
        temperature_k=temperature_k,
        scheduled_c_rate=scheduled_c_rate,
        delta_current_a=delta_current_a,
    )
'''
