"""Stage 15 fully time-domain global LPV voltage branch.

This module deliberately does not use Stage 11 frequency-response data,
Loewner ROMs, or a thermal LPV voltage base when fitting the Stage 15 model.
The thermal and Stage 14 models are used only as optional benchmark baselines.
"""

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
import pybamm

from p2d_soc.global_lpv_residual import (
    apply_online_settings,
    json_sanitize,
    normalize,
    rmse,
)
from p2d_soc.global_lpv_residual import (
    load_global_lpv_residual_voltage_model,
)
from p2d_soc.global_lpv_sid import load_global_lpv_sid_residual_voltage_model
from p2d_soc.soc_estimator import LPVSOCObserverConfig, ThermalLPVSOCObserver
from p2d_soc.thermal import extract_thermal_outputs, solve_thermal_profile
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.time_domain_validation import build_profile_signal, coulomb_count_soc


ERROR_TOKEN_RE = re.compile(r"_err_[pm][0-9]+p[0-9]+")


@dataclass(frozen=True)
class Stage15Trace:
    """One time-domain voltage-identification trace."""

    trace_id: str
    group_id: str
    source_path: Path
    time_s: np.ndarray
    current_a: np.ndarray
    soc: np.ndarray
    temperature_k: np.ndarray
    voltage_v: np.ndarray
    c_rate: np.ndarray
    segment_kind: np.ndarray


@dataclass(frozen=True)
class PreparedTrace:
    """Trace arrays with online scheduling signals attached."""

    trace: Stage15Trace
    scheduled_c_rate: np.ndarray
    delta_current_a: np.ndarray
    residual_v: np.ndarray


class StaticVoltageSurface:
    """Global static voltage surface fitted from time-domain data."""

    def __init__(
        self,
        *,
        coefficients: np.ndarray,
        schedule_min: dict[str, float],
        schedule_max: dict[str, float],
    ) -> None:
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.schedule_min = {str(key): float(value) for key, value in schedule_min.items()}
        self.schedule_max = {str(key): float(value) for key, value in schedule_max.items()}

    def predict(self, *, soc: float, temperature_k: float, scheduled_c_rate: float) -> float:
        return float(
            self.feature_vector(
                soc=soc,
                temperature_k=temperature_k,
                scheduled_c_rate=scheduled_c_rate,
            )
            @ self.coefficients
        )

    def predict_array(
        self,
        *,
        soc: np.ndarray,
        temperature_k: np.ndarray,
        scheduled_c_rate: np.ndarray,
    ) -> np.ndarray:
        rows = [
            self.feature_vector(
                soc=float(soc[index]),
                temperature_k=float(temperature_k[index]),
                scheduled_c_rate=float(scheduled_c_rate[index]),
            )
            for index in range(np.asarray(soc).size)
        ]
        return np.vstack(rows) @ self.coefficients

    def feature_vector(
        self,
        *,
        soc: float,
        temperature_k: float,
        scheduled_c_rate: float,
    ) -> np.ndarray:
        soc_n, temp_n, crate_n = static_normalized(
            soc=soc,
            temperature_k=temperature_k,
            scheduled_c_rate=scheduled_c_rate,
            schedule_min=self.schedule_min,
            schedule_max=self.schedule_max,
        )
        return np.asarray(
            [
                1.0,
                soc_n,
                temp_n,
                crate_n,
                soc_n * soc_n,
                temp_n * temp_n,
                crate_n * crate_n,
                soc_n * temp_n,
                soc_n * crate_n,
                temp_n * crate_n,
            ],
            dtype=float,
        )


class TimeDomainLPVARXDynamicModel:
    """Global LPV-ARX model for the time-domain dynamic voltage term."""

    def __init__(
        self,
        *,
        coefficients: np.ndarray,
        schedule_min: dict[str, float],
        schedule_max: dict[str, float],
        residual_lag_order: int,
        input_lag_order: int,
        residual_clip_abs_v: float,
    ) -> None:
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.schedule_min = {str(key): float(value) for key, value in schedule_min.items()}
        self.schedule_max = {str(key): float(value) for key, value in schedule_max.items()}
        self.residual_lag_order = int(residual_lag_order)
        self.input_lag_order = int(input_lag_order)
        self.residual_clip_abs_v = float(residual_clip_abs_v)
        self.reset()

    def reset(self) -> None:
        self.residual_history = [0.0 for _ in range(self.residual_lag_order)]
        self.current_history = [0.0 for _ in range(self.input_lag_order)]
        self.delta_history = [0.0 for _ in range(self.input_lag_order)]
        self.clip_count = 0
        self.fallback_count = 0

    def predict_step(
        self,
        *,
        soc: float,
        temperature_k: float,
        scheduled_c_rate: float,
        current_c_rate: float,
        delta_current_c_rate: float,
    ) -> dict[str, Any]:
        current_lags = [float(current_c_rate)] + self.current_history[:-1]
        delta_lags = [float(delta_current_c_rate)] + self.delta_history[:-1]
        feature = self.feature_vector(
            soc=soc,
            temperature_k=temperature_k,
            scheduled_c_rate=scheduled_c_rate,
            residual_lags=self.residual_history,
            current_lags=current_lags,
            delta_current_lags=delta_lags,
        )
        raw = float(feature @ self.coefficients)
        fallback = bool(not np.isfinite(raw))
        if fallback:
            value = 0.0
            self.fallback_count += 1
        else:
            value = float(np.clip(raw, -self.residual_clip_abs_v, self.residual_clip_abs_v))
            if value != raw:
                self.clip_count += 1
        if self.residual_lag_order:
            self.residual_history = [value] + self.residual_history[:-1]
        if self.input_lag_order:
            self.current_history = current_lags
            self.delta_history = delta_lags
        return {
            "dynamic_voltage_v": value,
            "raw_dynamic_voltage_v": raw,
            "fallback": fallback,
            "clip_count": int(self.clip_count),
            "fallback_count": int(self.fallback_count),
        }

    def feature_vector(
        self,
        *,
        soc: float,
        temperature_k: float,
        scheduled_c_rate: float,
        residual_lags: list[float],
        current_lags: list[float],
        delta_current_lags: list[float],
    ) -> np.ndarray:
        mu = schedule_basis(
            soc=soc,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=temperature_k,
            schedule_min=self.schedule_min,
            schedule_max=self.schedule_max,
        )
        regressors = np.asarray(
            [1.0]
            + [float(value) for value in residual_lags]
            + [float(value) for value in current_lags]
            + [float(value) for value in delta_current_lags],
            dtype=float,
        )
        return np.concatenate([float(weight) * regressors for weight in mu])


class GlobalTimeDomainLPVVoltageModel:
    """Static global surface plus global LPV-ARX dynamic voltage model."""

    def __init__(
        self,
        *,
        static_surface: StaticVoltageSurface,
        dynamic_model: TimeDomainLPVARXDynamicModel | None,
        nominal_capacity_ah: float,
        current_bias_filter_tau_s: float,
        schedule_min: dict[str, float],
        schedule_max: dict[str, float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.static_surface = static_surface
        self.dynamic_model = dynamic_model
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.current_bias_filter_tau_s = float(current_bias_filter_tau_s)
        self.temperature_filter_tau_s = 0.0
        self.schedule_min = {str(key): float(value) for key, value in schedule_min.items()}
        self.schedule_max = {str(key): float(value) for key, value in schedule_max.items()}
        self.metadata = metadata or {}
        self.reset()

    def reset(
        self,
        initial_bias_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        current = 0.0 if initial_bias_current_a is None else float(initial_bias_current_a)
        self.bias_current_slow_a = current
        self.previous_current_a = current
        self.clip_count = 0
        self.temperature_clip_count = 0
        if self.dynamic_model is not None:
            self.dynamic_model.reset()

    def step(
        self,
        current_a: float,
        soc: float,
        temperature_k: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        dt = 0.0 if dt_s is None else float(dt_s)
        current = float(current_a)
        alpha = 1.0 if self.current_bias_filter_tau_s <= 0.0 else dt / (
            self.current_bias_filter_tau_s + dt
        )
        if dt <= 0.0:
            alpha = 1.0
        self.bias_current_slow_a += alpha * (current - self.bias_current_slow_a)
        scheduled_c_rate = self.bias_current_slow_a / self.nominal_capacity_ah
        current_c_rate = current / self.nominal_capacity_ah
        delta_current_a = current - self.previous_current_a
        delta_current_c_rate = delta_current_a / self.nominal_capacity_ah
        static_v = self.static_surface.predict(
            soc=float(soc),
            temperature_k=float(temperature_k),
            scheduled_c_rate=float(scheduled_c_rate),
        )
        if self.dynamic_model is None:
            dynamic = {
                "dynamic_voltage_v": 0.0,
                "raw_dynamic_voltage_v": 0.0,
                "fallback": False,
                "clip_count": 0,
                "fallback_count": 0,
            }
        else:
            dynamic = self.dynamic_model.predict_step(
                soc=float(soc),
                temperature_k=float(temperature_k),
                scheduled_c_rate=float(scheduled_c_rate),
                current_c_rate=float(current_c_rate),
                delta_current_c_rate=float(delta_current_c_rate),
            )
        self.previous_current_a = current
        dynamic_v = float(dynamic["dynamic_voltage_v"])
        self.clip_count = int(dynamic["clip_count"])
        return {
            "voltage_terminal_v": float(static_v + dynamic_v),
            "baseline_voltage_v": float(static_v),
            "dynamic_voltage_v": dynamic_v,
            "global_time_domain_static_voltage_v": float(static_v),
            "global_time_domain_dynamic_voltage_v": dynamic_v,
            "global_time_domain_raw_dynamic_voltage_v": float(dynamic["raw_dynamic_voltage_v"]),
            "global_time_domain_dynamic_fallback": bool(dynamic["fallback"]),
            "global_time_domain_dynamic_clip_count": int(dynamic["clip_count"]),
            "global_time_domain_dynamic_fallback_count": int(dynamic["fallback_count"]),
            "actual_c_rate": float(current_c_rate),
            "scheduled_c_rate": float(scheduled_c_rate),
            "bias_current_slow_a": float(self.bias_current_slow_a),
            "delta_current_a": float(delta_current_a),
            "temperature_k": float(temperature_k),
            "scheduled_temperature_k": float(temperature_k),
            "clip_count": int(self.clip_count),
            "temperature_clip_count": int(self.temperature_clip_count),
            "weights": self.scheduling_weights(
                soc=float(soc),
                c_rate=float(scheduled_c_rate),
                temperature_k=float(temperature_k),
            ),
        }

    def baseline_voltage_at(self, soc: float, c_rate: float, temperature_k: float) -> float:
        return self.static_surface.predict(
            soc=float(soc),
            temperature_k=float(temperature_k),
            scheduled_c_rate=float(c_rate),
        )

    def scheduling_weights(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> dict[str, Any]:
        return {
            "soc_clipped": bool(
                float(soc) < self.schedule_min["soc"] or float(soc) > self.schedule_max["soc"]
            ),
            "c_rate_clipped": bool(
                float(c_rate) < self.schedule_min["scheduled_c_rate"]
                or float(c_rate) > self.schedule_max["scheduled_c_rate"]
            ),
            "temperature_clipped": bool(
                float(temperature_k) < self.schedule_min["temperature_k"]
                or float(temperature_k) > self.schedule_max["temperature_k"]
            ),
        }


def run_stage15_time_domain_global_lpv(
    *,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    max_cases: int | None = None,
    skip_generate: bool = False,
    skip_benchmark: bool = False,
) -> dict[str, Any]:
    """Generate Stage 15 time-domain data, fit the model, and write reports."""

    data_paths = generate_or_load_stage15_data(
        config=config,
        stage10_config=stage10_config,
        repo_root=repo_root,
        run_set=run_set,
        max_cases=max_cases,
        skip_generate=skip_generate,
    )
    traces = [load_stage15_trace(path) for path in data_paths]
    train, validation = split_traces_by_group(traces, config)
    model, fit_summary = fit_global_time_domain_lpv_model(
        train_traces=train,
        validation_traces=validation,
        config=config,
        stage10_config=stage10_config,
    )
    benchmark_summary = {}
    if not skip_benchmark:
        benchmark_summary = run_stage15_branch_benchmark(
            model=model,
            validation_traces=validation,
            config=config,
            stage7_config=stage7_config,
            repo_root=repo_root,
        )
    metadata = write_stage15_outputs(
        model=model,
        config=config,
        fit_summary=fit_summary,
        benchmark_summary=benchmark_summary,
        train_traces=train,
        validation_traces=validation,
        data_paths=data_paths,
        repo_root=repo_root,
        run_set=run_set,
    )
    return metadata


def generate_or_load_stage15_data(
    *,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    max_cases: int | None,
    skip_generate: bool,
) -> list[Path]:
    """Generate or load dedicated Stage 15 time-domain DOE traces."""

    run_config = config["doe"][run_set]
    data_dir = repo_root / config["output"]["data_dir"] / run_set
    report_dir = repo_root / config["output"]["report_dir"] / run_set / "truth_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    cases = stage15_cases(config=config, stage10_config=stage10_config, run_set=run_set)
    if max_cases is not None:
        cases = cases[: int(max_cases)]
    paths: list[Path] = []
    if skip_generate:
        paths = sorted(data_dir.glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"No Stage 15 trace CSVs found in {data_dir}")
        return paths

    parameter_values = pybamm.ParameterValues(str(stage10_config["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    for case in cases:
        csv_path = data_dir / f"{case['case_id']}.csv"
        metadata_path = report_dir / f"{case['case_id']}_metadata.json"
        if bool(run_config.get("cache_truth", True)) and csv_path.exists():
            paths.append(csv_path)
            continue
        signal = build_profile_signal(
            name=str(case["profile_name"]),
            profile_config=case["profile_config"],
            dt_s=float(run_config["dt_s"]),
            nominal_capacity_ah=nominal_capacity_ah,
            rest_c_rate_threshold=float(config["sampling"]["rest_c_rate_threshold"]),
        )
        solution, metadata = solve_thermal_profile(
            signal=signal,
            config=stage10_config,
            fidelity_name=str(run_config["fidelity"]),
            solver_name=str(run_config["solver"]),
            ambient_temperature_k=float(case["temperature_k"]),
        )
        if not metadata["timebase_aligned"]:
            raise ValueError(f"Stage 15 truth timebase is not aligned for {case['case_id']}")
        outputs = extract_thermal_outputs(
            solution,
            signal.time_s,
            ambient_temperature_k=float(case["temperature_k"]),
        )
        frame = pd.DataFrame(
            {
                "time_s": signal.time_s,
                "true_current_a": signal.current_a,
                "c_rate": signal.c_rate,
                "true_soc": signal.soc,
                "cell_temperature_k": outputs["cell_temperature_k"],
                "ambient_temperature_k": outputs["ambient_temperature_k"],
                "noiseless_voltage_v": outputs["voltage_v"],
                "segment_id": signal.segment_id,
                "segment_kind": signal.segment_kind,
                "profile": str(case["profile_name"]),
                "temperature_c": float(case["temperature_c"]),
            }
        )
        frame.to_csv(csv_path, index=False)
        metadata_payload = {
            "success": True,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "stage": "15",
            "case": case,
            "dfn": metadata,
            "does_not_use_frequency_response": True,
            "does_not_use_loewner": True,
            "does_not_use_thermal_lpv_base": True,
        }
        metadata_path.write_text(
            json.dumps(json_sanitize(metadata_payload), indent=2),
            encoding="utf-8",
        )
        paths.append(csv_path)
    return paths


def stage15_cases(
    *,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    run_set: str,
) -> list[dict[str, Any]]:
    """Expand configured Stage 15 DOE cases."""

    run_config = config["doe"][run_set]
    cases = []
    for profile_name in [str(item) for item in run_config["profiles"]]:
        profile_config = dict(config["profiles"][profile_name])
        for temperature_c in [float(item) for item in run_config["temperature_c"]]:
            temperature_k = temperature_c + 273.15
            case_id = f"{profile_name}_{temperature_tag(temperature_k)}_{run_config['fidelity']}"
            cases.append(
                {
                    "case_id": case_id,
                    "profile_name": profile_name,
                    "profile_config": profile_config,
                    "temperature_c": float(temperature_c),
                    "temperature_k": float(temperature_k),
                    "fidelity": str(run_config["fidelity"]),
                    "solver": str(run_config["solver"]),
                    "parameter_set": str(stage10_config["parameter_set"]),
                }
            )
    return cases


def load_stage15_trace(path: Path) -> Stage15Trace:
    frame = pd.read_csv(path)
    return Stage15Trace(
        trace_id=path.stem,
        group_id=stage15_group_id(path.stem),
        source_path=path,
        time_s=np.asarray(frame["time_s"], dtype=float),
        current_a=np.asarray(frame["true_current_a"], dtype=float),
        soc=np.asarray(frame["true_soc"], dtype=float),
        temperature_k=np.asarray(frame["cell_temperature_k"], dtype=float),
        voltage_v=np.asarray(frame["noiseless_voltage_v"], dtype=float),
        c_rate=np.asarray(frame["c_rate"], dtype=float),
        segment_kind=np.asarray(frame["segment_kind"], dtype="<U16"),
    )


def stage15_group_id(stem: str) -> str:
    return ERROR_TOKEN_RE.sub("", str(stem))


def split_traces_by_group(
    traces: list[Stage15Trace],
    config: dict[str, Any],
) -> tuple[list[Stage15Trace], list[Stage15Trace]]:
    split_config = config["split"]
    validation_fraction = float(split_config["validation_fraction"])
    validation_modulo = max(2, int(round(1.0 / validation_fraction)))
    seed = str(split_config.get("seed", "stage15_time_domain_global_lpv"))
    train: list[Stage15Trace] = []
    validation: list[Stage15Trace] = []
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
        raise ValueError("Stage 15 training split is empty")
    return train, validation


def fit_global_time_domain_lpv_model(
    *,
    train_traces: list[Stage15Trace],
    validation_traces: list[Stage15Trace],
    config: dict[str, Any],
    stage10_config: dict[str, Any],
) -> tuple[GlobalTimeDomainLPVVoltageModel, dict[str, Any]]:
    parameter_values = pybamm.ParameterValues(str(stage10_config["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    schedule_min, schedule_max = schedule_bounds(
        train_traces,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
    )
    prepared_train = prepare_traces(
        traces=train_traces,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
        static_surface=None,
    )
    static_surface = fit_static_surface(
        prepared=prepared_train,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        config=config,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    prepared_train = prepare_traces(
        traces=train_traces,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
        static_surface=static_surface,
    )
    prepared_validation = prepare_traces(
        traces=validation_traces,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
        static_surface=static_surface,
    )
    dynamic_model = fit_dynamic_lpv_arx(
        prepared=prepared_train,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        config=config,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    model = GlobalTimeDomainLPVVoltageModel(
        static_surface=static_surface,
        dynamic_model=dynamic_model,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        metadata={
            "stage": "15",
            "model_role": "fully_time_domain_global_lpv_voltage_branch",
            "does_not_use_frequency_response": True,
            "does_not_use_loewner": True,
            "does_not_use_thermal_lpv_base": True,
        },
    )
    static_only_model = GlobalTimeDomainLPVVoltageModel(
        static_surface=static_surface,
        dynamic_model=None,
        nominal_capacity_ah=nominal_capacity_ah,
        current_bias_filter_tau_s=float(config["model"]["current_bias_filter_tau_s"]),
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        metadata={"stage": "15", "model_role": "static_only_ablation"},
    )
    fit_summary = {
        "train": validate_voltage_model(model=model, static_only_model=static_only_model, traces=train_traces),
        "validation": validate_voltage_model(
            model=model,
            static_only_model=static_only_model,
            traces=validation_traces,
        ),
        "schedule_min": schedule_min,
        "schedule_max": schedule_max,
        "nominal_capacity_ah": float(nominal_capacity_ah),
    }
    return model, fit_summary


def prepare_traces(
    *,
    traces: list[Stage15Trace],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
    nominal_capacity_ah: float,
    current_bias_filter_tau_s: float,
    static_surface: StaticVoltageSurface | None,
) -> list[PreparedTrace]:
    prepared = []
    for trace in traces:
        scheduled_c_rate, delta_current_a = online_current_features(
            time_s=trace.time_s,
            current_a=trace.current_a,
            nominal_capacity_ah=nominal_capacity_ah,
            current_bias_filter_tau_s=current_bias_filter_tau_s,
        )
        if static_surface is None:
            residual = np.zeros_like(trace.voltage_v, dtype=float)
        else:
            static_v = static_surface.predict_array(
                soc=trace.soc,
                temperature_k=trace.temperature_k,
                scheduled_c_rate=scheduled_c_rate,
            )
            residual = trace.voltage_v - static_v
        prepared.append(
            PreparedTrace(
                trace=trace,
                scheduled_c_rate=scheduled_c_rate,
                delta_current_a=delta_current_a,
                residual_v=residual,
            )
        )
    return prepared


def online_current_features(
    *,
    time_s: np.ndarray,
    current_a: np.ndarray,
    nominal_capacity_ah: float,
    current_bias_filter_tau_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    current = np.asarray(current_a, dtype=float)
    time = np.asarray(time_s, dtype=float)
    slow = np.empty_like(current, dtype=float)
    delta = np.empty_like(current, dtype=float)
    bias = float(current[0])
    previous = float(current[0])
    for index, value in enumerate(current):
        dt = 0.0 if index == 0 else float(time[index] - time[index - 1])
        alpha = 1.0 if current_bias_filter_tau_s <= 0.0 else dt / (
            current_bias_filter_tau_s + dt
        )
        if dt <= 0.0:
            alpha = 1.0
        bias += alpha * (float(value) - bias)
        slow[index] = bias / float(nominal_capacity_ah)
        delta[index] = float(value) - previous
        previous = float(value)
    return slow, delta


def schedule_bounds(
    traces: list[Stage15Trace],
    *,
    nominal_capacity_ah: float,
    current_bias_filter_tau_s: float,
) -> tuple[dict[str, float], dict[str, float]]:
    soc = np.concatenate([trace.soc for trace in traces])
    temperature = np.concatenate([trace.temperature_k for trace in traces])
    scheduled = []
    for trace in traces:
        c_slow, _ = online_current_features(
            time_s=trace.time_s,
            current_a=trace.current_a,
            nominal_capacity_ah=nominal_capacity_ah,
            current_bias_filter_tau_s=current_bias_filter_tau_s,
        )
        scheduled.append(c_slow)
    c_rate = np.concatenate(scheduled)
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


def fit_static_surface(
    *,
    prepared: list[PreparedTrace],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
    config: dict[str, Any],
    nominal_capacity_ah: float,
) -> StaticVoltageSurface:
    static_config = config["model"]["static_surface"]
    rows = []
    labels = []
    weights = []
    template = StaticVoltageSurface(
        coefficients=np.zeros(10, dtype=float),
        schedule_min=schedule_min,
        schedule_max=schedule_max,
    )
    for item in prepared:
        current_c_rate = item.trace.current_a / float(nominal_capacity_ah)
        is_rest = np.asarray(item.trace.segment_kind) == "rest"
        near_static = np.abs(current_c_rate) <= float(static_config["max_abs_c_rate"])
        for index in range(item.trace.time_s.size):
            rows.append(
                template.feature_vector(
                    soc=float(item.trace.soc[index]),
                    temperature_k=float(item.trace.temperature_k[index]),
                    scheduled_c_rate=float(item.scheduled_c_rate[index]),
                )
            )
            labels.append(float(item.trace.voltage_v[index]))
            weights.append(
                float(static_config["rest_weight"])
                if bool(is_rest[index] or near_static[index])
                else float(static_config["dynamic_weight"])
            )
    coefficients = weighted_ridge_solve(
        np.vstack(rows),
        np.asarray(labels, dtype=float),
        weights=np.asarray(weights, dtype=float),
        ridge_lambda=float(static_config["ridge_lambda"]),
    )
    return StaticVoltageSurface(
        coefficients=coefficients,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
    )


def fit_dynamic_lpv_arx(
    *,
    prepared: list[PreparedTrace],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
    config: dict[str, Any],
    nominal_capacity_ah: float,
) -> TimeDomainLPVARXDynamicModel:
    model_config = config["model"]["dynamic_lpv_arx"]
    residual_lag_order = int(model_config["residual_lag_order"])
    input_lag_order = int(model_config["input_lag_order"])
    max_lag = max(residual_lag_order, input_lag_order - 1)
    template = TimeDomainLPVARXDynamicModel(
        coefficients=np.zeros(
            schedule_basis(
                soc=0.5,
                scheduled_c_rate=0.0,
                temperature_k=298.15,
                schedule_min=schedule_min,
                schedule_max=schedule_max,
            ).size
            * (1 + residual_lag_order + 2 * input_lag_order),
            dtype=float,
        ),
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        residual_lag_order=residual_lag_order,
        input_lag_order=input_lag_order,
        residual_clip_abs_v=float(model_config["residual_clip_abs_v"]),
    )
    rows = []
    labels = []
    for item in prepared:
        current_c_rate = item.trace.current_a / float(nominal_capacity_ah)
        delta_c_rate = item.delta_current_a / float(nominal_capacity_ah)
        for index in range(max_lag, item.trace.time_s.size):
            rows.append(
                template.feature_vector(
                    soc=float(item.trace.soc[index]),
                    temperature_k=float(item.trace.temperature_k[index]),
                    scheduled_c_rate=float(item.scheduled_c_rate[index]),
                    residual_lags=[
                        float(item.residual_v[index - lag])
                        for lag in range(1, residual_lag_order + 1)
                    ],
                    current_lags=[
                        float(current_c_rate[index - lag]) for lag in range(input_lag_order)
                    ],
                    delta_current_lags=[
                        float(delta_c_rate[index - lag]) for lag in range(input_lag_order)
                    ],
                )
            )
            labels.append(float(item.residual_v[index]))
    coefficients = weighted_ridge_solve(
        np.vstack(rows),
        np.asarray(labels, dtype=float),
        weights=np.ones(len(labels), dtype=float),
        ridge_lambda=float(model_config["ridge_lambda"]),
    )
    return TimeDomainLPVARXDynamicModel(
        coefficients=coefficients,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        residual_lag_order=residual_lag_order,
        input_lag_order=input_lag_order,
        residual_clip_abs_v=float(model_config["residual_clip_abs_v"]),
    )


def validate_voltage_model(
    *,
    model: GlobalTimeDomainLPVVoltageModel,
    static_only_model: GlobalTimeDomainLPVVoltageModel,
    traces: list[Stage15Trace],
) -> dict[str, Any]:
    rows = []
    for trace in traces:
        full = simulate_voltage_model(model=model, trace=trace)
        static = simulate_voltage_model(model=static_only_model, trace=trace)
        full_error = trace.voltage_v - full["voltage_pred_v"]
        static_error = trace.voltage_v - static["voltage_pred_v"]
        dynamic_residual_error = (trace.voltage_v - static["voltage_pred_v"]) - full[
            "dynamic_voltage_v"
        ]
        rows.append(
            {
                "trace_id": trace.trace_id,
                "group_id": trace.group_id,
                "static_voltage_rmse_v": rmse(static_error),
                "full_voltage_rmse_v": rmse(full_error),
                "dynamic_residual_rmse_v": rmse(dynamic_residual_error),
                "rmse_delta_static_minus_full_v": rmse(static_error) - rmse(full_error),
                "fallback_count": int(full["fallback_count"]),
                "clip_count": int(full["clip_count"]),
            }
        )
    frame = pd.DataFrame(rows)
    return {
        "trace_count": int(len(rows)),
        "median_static_voltage_rmse_v": float(frame["static_voltage_rmse_v"].median()),
        "median_full_voltage_rmse_v": float(frame["full_voltage_rmse_v"].median()),
        "median_dynamic_residual_rmse_v": float(
            frame["dynamic_residual_rmse_v"].median()
        ),
        "median_rmse_delta_static_minus_full_v": float(
            frame["rmse_delta_static_minus_full_v"].median()
        ),
        "full_better_count": int(
            (frame["full_voltage_rmse_v"] < frame["static_voltage_rmse_v"]).sum()
        ),
        "total_fallback_count": int(frame["fallback_count"].sum()),
        "total_clip_count": int(frame["clip_count"].sum()),
        "rows": rows,
    }


def simulate_voltage_model(
    *,
    model: GlobalTimeDomainLPVVoltageModel,
    trace: Stage15Trace,
) -> dict[str, Any]:
    model.reset(
        initial_bias_current_a=float(trace.current_a[0]),
        initial_temperature_k=float(trace.temperature_k[0]),
    )
    voltage = np.empty_like(trace.voltage_v, dtype=float)
    static = np.empty_like(trace.voltage_v, dtype=float)
    dynamic = np.empty_like(trace.voltage_v, dtype=float)
    for index, current in enumerate(trace.current_a):
        dt = 0.0 if index == 0 else float(trace.time_s[index] - trace.time_s[index - 1])
        result = model.step(
            current_a=float(current),
            soc=float(trace.soc[index]),
            temperature_k=float(trace.temperature_k[index]),
            dt_s=dt,
        )
        voltage[index] = float(result["voltage_terminal_v"])
        static[index] = float(result["baseline_voltage_v"])
        dynamic[index] = float(result["dynamic_voltage_v"])
    dynamic_model = model.dynamic_model
    return {
        "voltage_pred_v": voltage,
        "static_voltage_v": static,
        "dynamic_voltage_v": dynamic,
        "fallback_count": 0 if dynamic_model is None else int(dynamic_model.fallback_count),
        "clip_count": 0 if dynamic_model is None else int(dynamic_model.clip_count),
    }


def run_stage15_branch_benchmark(
    *,
    model: GlobalTimeDomainLPVVoltageModel,
    validation_traces: list[Stage15Trace],
    config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Run the dedicated Stage 15 branch comparison without editing Stage 12C/13."""

    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    methods = [str(item) for item in config["benchmark"]["methods"]]
    static_model = GlobalTimeDomainLPVVoltageModel(
        static_surface=model.static_surface,
        dynamic_model=None,
        nominal_capacity_ah=model.nominal_capacity_ah,
        current_bias_filter_tau_s=model.current_bias_filter_tau_s,
        schedule_min=model.schedule_min,
        schedule_max=model.schedule_max,
        metadata={"stage": "15", "model_role": "static_only_ablation"},
    )
    rows = []
    for trace in validation_traces:
        open_loop = coulomb_count_soc(
            time_s=trace.time_s,
            current_a=trace.current_a,
            initial_soc=float(trace.soc[0]),
            nominal_capacity_ah=float(model.nominal_capacity_ah),
        )
        rows.append(
            {
                "trace_id": trace.trace_id,
                "method": "coulomb_integral_baseline",
                "soc_rmse": rmse(open_loop - trace.soc),
                "voltage_rmse_v": float("nan"),
                "warning": False,
            }
        )
        method_models = {}
        if "global_time_domain_static_voltage_observer" in methods:
            method_models["global_time_domain_static_voltage_observer"] = static_model
        if "global_time_domain_lpv_voltage_observer" in methods:
            method_models["global_time_domain_lpv_voltage_observer"] = model
        if "thermal_voltage_observer" in methods and config["benchmark"].get("thermal_lpv_model_dir"):
            method_models["thermal_voltage_observer"] = load_thermal_lpv_model(
                repo_root / config["benchmark"]["thermal_lpv_model_dir"]
            )
        if "global_lpv_residual_observer" in methods:
            method_models["global_lpv_residual_observer"] = load_global_lpv_residual_voltage_model(
                residual_model_dir=repo_root / config["benchmark"]["global_lpv_residual_model_dir"],
                thermal_lpv_model_dir=repo_root / config["benchmark"]["thermal_lpv_model_dir"],
            )
        if "global_lpv_sid_residual_observer" in methods:
            method_models["global_lpv_sid_residual_observer"] = (
                load_global_lpv_sid_residual_voltage_model(
                    residual_model_dir=repo_root
                    / config["benchmark"]["global_lpv_sid_residual_model_dir"],
                    thermal_lpv_model_dir=repo_root / config["benchmark"]["thermal_lpv_model_dir"],
                )
            )
        for method, voltage_model in method_models.items():
            apply_online_settings(voltage_model, stage7_config, config)
            trace_result = run_stage15_observer_trace(
                model=voltage_model,
                observer_config=observer_config,
                trace=trace,
                initial_soc_estimate=float(trace.soc[0]),
            )
            voltage_error = trace_result["voltage_pred_v"] - trace.voltage_v
            soc_error = trace_result["soc_hat"] - trace.soc
            warning = bool(
                rmse(voltage_error) > float(config["validation"]["voltage_rmse_warn_v"])
                or rmse(soc_error) > float(config["validation"]["soc_rmse_warn"])
            )
            rows.append(
                {
                    "trace_id": trace.trace_id,
                    "method": method,
                    "soc_rmse": rmse(soc_error),
                    "voltage_rmse_v": rmse(voltage_error),
                    "warning": warning,
                    "clip_count": int(trace_result.get("lpv_clip_count", np.asarray([0]))[-1]),
                }
            )
    frame = pd.DataFrame(rows)
    summary_rows = []
    for method, group in frame.groupby("method"):
        summary_rows.append(
            {
                "method": method,
                "trace_count": int(len(group)),
                "median_soc_rmse": float(group["soc_rmse"].median()),
                "median_voltage_rmse_v": float(group["voltage_rmse_v"].median()),
                "warning_count": int(group["warning"].sum()),
            }
        )
    return {"rows": rows, "summary": summary_rows}


def run_stage15_observer_trace(
    *,
    model: Any,
    observer_config: LPVSOCObserverConfig,
    trace: Stage15Trace,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    observer = ThermalLPVSOCObserver(thermal_lpv_model=model, config=observer_config)
    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(trace.current_a[0]),
        initial_temperature_k=float(trace.temperature_k[0]),
    )
    records = []
    for index, current in enumerate(trace.current_a):
        dt = 0.0 if index == 0 else float(trace.time_s[index] - trace.time_s[index - 1])
        records.append(
            observer.step(
                current_a=float(current),
                measured_voltage_v=float(trace.voltage_v[index]),
                temperature_k=float(trace.temperature_k[index]),
                dt_s=dt,
            )
        )
    return records_to_trace(records)


def records_to_trace(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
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


def write_stage15_outputs(
    *,
    model: GlobalTimeDomainLPVVoltageModel,
    config: dict[str, Any],
    fit_summary: dict[str, Any],
    benchmark_summary: dict[str, Any],
    train_traces: list[Stage15Trace],
    validation_traces: list[Stage15Trace],
    data_paths: list[Path],
    repo_root: Path,
    run_set: str,
) -> dict[str, Any]:
    model_dir = repo_root / config["output"]["model_dir"]
    report_dir = repo_root / config["output"]["report_dir"] / run_set
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    npz_path = model_dir / "global_time_domain_lpv_model.npz"
    dynamic = model.dynamic_model
    np.savez_compressed(
        npz_path,
        static_coefficients=model.static_surface.coefficients,
        dynamic_coefficients=np.array([]) if dynamic is None else dynamic.coefficients,
        schedule_min_soc=np.array(model.schedule_min["soc"], dtype=float),
        schedule_min_scheduled_c_rate=np.array(model.schedule_min["scheduled_c_rate"], dtype=float),
        schedule_min_temperature_k=np.array(model.schedule_min["temperature_k"], dtype=float),
        schedule_max_soc=np.array(model.schedule_max["soc"], dtype=float),
        schedule_max_scheduled_c_rate=np.array(model.schedule_max["scheduled_c_rate"], dtype=float),
        schedule_max_temperature_k=np.array(model.schedule_max["temperature_k"], dtype=float),
        nominal_capacity_ah=np.array(model.nominal_capacity_ah, dtype=float),
        current_bias_filter_tau_s=np.array(model.current_bias_filter_tau_s, dtype=float),
        residual_lag_order=np.array(0 if dynamic is None else dynamic.residual_lag_order, dtype=int),
        input_lag_order=np.array(0 if dynamic is None else dynamic.input_lag_order, dtype=int),
        residual_clip_abs_v=np.array(0.0 if dynamic is None else dynamic.residual_clip_abs_v, dtype=float),
    )
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "15",
        "run_set": run_set,
        "model_role": "fully_time_domain_global_lpv_voltage_branch",
        "does_not_use_frequency_response": True,
        "does_not_use_loewner": True,
        "does_not_use_thermal_lpv_base": True,
        "selected_model": "V_static_global + V_dynamic_global_LPV_ARX",
        "train_trace_count": int(len(train_traces)),
        "validation_trace_count": int(len(validation_traces)),
        "data_trace_count": int(len(data_paths)),
        "fit_summary": without_rows(fit_summary),
        "benchmark_summary": {
            "summary": benchmark_summary.get("summary", []),
        },
        "output_files": {
            "model_npz": str(npz_path.relative_to(repo_root)),
            "metadata_json": str((model_dir / "metadata.json").relative_to(repo_root)),
            "summary_json": str((report_dir / "summary.json").relative_to(repo_root)),
            "fit_summary_csv": str((report_dir / "fit_summary.csv").relative_to(repo_root)),
            "fit_rows_csv": str((report_dir / "fit_rows.csv").relative_to(repo_root)),
            "benchmark_summary_csv": str((report_dir / "benchmark_summary.csv").relative_to(repo_root)),
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(json_sanitize(metadata), indent=2),
        encoding="utf-8",
    )
    (model_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")
    fit_rows = []
    for split in ("train", "validation"):
        metrics = fit_summary[split]
        fit_rows.append({"split": split, **without_rows(metrics)})
        for row in metrics["rows"]:
            fit_rows.append({"split": f"{split}_trace", **row})
    pd.DataFrame(
        [
            {"split": "train", **without_rows(fit_summary["train"])},
            {"split": "validation", **without_rows(fit_summary["validation"])},
        ]
    ).to_csv(report_dir / "fit_summary.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(report_dir / "fit_rows.csv", index=False)
    pd.DataFrame(benchmark_summary.get("summary", [])).to_csv(
        report_dir / "benchmark_summary.csv",
        index=False,
    )
    pd.DataFrame(benchmark_summary.get("rows", [])).to_csv(
        report_dir / "benchmark_rows.csv",
        index=False,
    )
    summary_payload = {
        "config": config,
        "metadata": metadata,
        "fit_summary": fit_summary,
        "benchmark_summary": benchmark_summary,
    }
    (report_dir / "summary.json").write_text(
        json.dumps(json_sanitize(summary_payload), indent=2),
        encoding="utf-8",
    )
    return metadata


def load_global_time_domain_lpv_model(path: str | Path) -> GlobalTimeDomainLPVVoltageModel:
    base_path = Path(path)
    if base_path.is_dir():
        npz_path = base_path / "global_time_domain_lpv_model.npz"
        metadata_path = base_path / "metadata.json"
    else:
        npz_path = base_path
        metadata_path = base_path.with_name("metadata.json")
    data = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schedule_min = {
        "soc": float(data["schedule_min_soc"]),
        "scheduled_c_rate": float(data["schedule_min_scheduled_c_rate"]),
        "temperature_k": float(data["schedule_min_temperature_k"]),
    }
    schedule_max = {
        "soc": float(data["schedule_max_soc"]),
        "scheduled_c_rate": float(data["schedule_max_scheduled_c_rate"]),
        "temperature_k": float(data["schedule_max_temperature_k"]),
    }
    static_surface = StaticVoltageSurface(
        coefficients=data["static_coefficients"],
        schedule_min=schedule_min,
        schedule_max=schedule_max,
    )
    dynamic_coefficients = data["dynamic_coefficients"]
    dynamic = None
    if dynamic_coefficients.size:
        dynamic = TimeDomainLPVARXDynamicModel(
            coefficients=dynamic_coefficients,
            schedule_min=schedule_min,
            schedule_max=schedule_max,
            residual_lag_order=int(data["residual_lag_order"]),
            input_lag_order=int(data["input_lag_order"]),
            residual_clip_abs_v=float(data["residual_clip_abs_v"]),
        )
    return GlobalTimeDomainLPVVoltageModel(
        static_surface=static_surface,
        dynamic_model=dynamic,
        nominal_capacity_ah=float(data["nominal_capacity_ah"]),
        current_bias_filter_tau_s=float(data["current_bias_filter_tau_s"]),
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        metadata=metadata,
    )


def weighted_ridge_solve(
    x: np.ndarray,
    y: np.ndarray,
    *,
    weights: np.ndarray,
    ridge_lambda: float,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be a matrix")
    if y.ndim != 1 or y.size != x.shape[0]:
        raise ValueError("y must contain one value per row")
    if weights.ndim != 1 or weights.size != x.shape[0]:
        raise ValueError("weights must contain one value per row")
    root_w = np.sqrt(np.maximum(weights, 0.0))
    xw = x * root_w[:, None]
    yw = y * root_w
    xtx = xw.T @ xw
    penalty = float(ridge_lambda) * np.eye(x.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    return np.linalg.solve(xtx + penalty, xw.T @ yw)


def static_normalized(
    *,
    soc: float,
    temperature_k: float,
    scheduled_c_rate: float,
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
) -> tuple[float, float, float]:
    return (
        normalize(float(soc), schedule_min["soc"], schedule_max["soc"]),
        normalize(float(temperature_k), schedule_min["temperature_k"], schedule_max["temperature_k"]),
        normalize(
            float(scheduled_c_rate),
            schedule_min["scheduled_c_rate"],
            schedule_max["scheduled_c_rate"],
        ),
    )


def schedule_basis(
    *,
    soc: float,
    scheduled_c_rate: float,
    temperature_k: float,
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
) -> np.ndarray:
    soc_n, temp_n, crate_n = static_normalized(
        soc=soc,
        temperature_k=temperature_k,
        scheduled_c_rate=scheduled_c_rate,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
    )
    return np.asarray(
        [
            1.0,
            soc_n,
            crate_n,
            temp_n,
            soc_n * crate_n,
            soc_n * temp_n,
            crate_n * temp_n,
        ],
        dtype=float,
    )


def temperature_tag(temperature_k: float) -> str:
    return f"temp_{float(temperature_k):.2f}".replace(".", "p")


def without_rows(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_rows(item) for key, item in value.items() if key != "rows"}
    if isinstance(value, list):
        return [without_rows(item) for item in value]
    return value


def _model_py_source() -> str:
    return '''"""Global time-domain LPV voltage model facade."""

from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.global_time_domain_lpv import load_global_time_domain_lpv_model


_MODEL = load_global_time_domain_lpv_model(HERE)


def load_model():
    """Return the cached Stage 15 global time-domain LPV model."""

    return load_global_time_domain_lpv_model(HERE)


def step(current_a: float, soc: float, temperature_k: float, dt_s: float | None = None):
    return _MODEL.step(current_a=current_a, soc=soc, temperature_k=temperature_k, dt_s=dt_s)
'''
