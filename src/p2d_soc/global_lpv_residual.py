"""Global LPV-ARX residual model for thermal LPV voltage prediction."""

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

from p2d_soc.thermal_lpv import ThermalLPVVoltageModel, load_thermal_lpv_model


CASE_GROUP_PATTERN = re.compile(r"^(?P<group>.*?_temp_[0-9]+p[0-9]+)(?:_err_[pm].*)?$")


@dataclass(frozen=True)
class ResidualTrace:
    """One time-domain trajectory used to fit or validate the residual model."""

    trace_id: str
    group_id: str
    source_path: Path
    time_s: np.ndarray
    current_a: np.ndarray
    soc: np.ndarray
    temperature_k: np.ndarray
    voltage_target_v: np.ndarray


@dataclass(frozen=True)
class ResidualFitDataset:
    """Design matrix and labels assembled from multiple residual traces."""

    x: np.ndarray
    y: np.ndarray
    sample_count: int
    trace_count: int
    residual_rms_v: float


class GlobalLPVResidualARXModel:
    """Low-order global LPV-ARX model that predicts residual terminal voltage."""

    def __init__(
        self,
        *,
        coefficients: np.ndarray,
        schedule_min: dict[str, float],
        schedule_max: dict[str, float],
        residual_lag_order: int,
        input_lag_order: int,
        ridge_lambda: float,
        residual_clip_abs_v: float,
        nominal_capacity_ah: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.schedule_min = {str(key): float(value) for key, value in schedule_min.items()}
        self.schedule_max = {str(key): float(value) for key, value in schedule_max.items()}
        self.residual_lag_order = int(residual_lag_order)
        self.input_lag_order = int(input_lag_order)
        self.ridge_lambda = float(ridge_lambda)
        self.residual_clip_abs_v = float(residual_clip_abs_v)
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.metadata = metadata or {}
        self.reset()

    @property
    def feature_count(self) -> int:
        """Number of regression features expected by the fitted coefficients."""

        return int(self.coefficients.size)

    def reset(self, initial_current_a: float | None = None) -> None:
        """Reset recursive residual and input histories."""

        current = 0.0 if initial_current_a is None else float(initial_current_a)
        current_c_rate = current / self.nominal_capacity_ah
        self.residual_history = [0.0] * self.residual_lag_order
        self.current_history = [current_c_rate] * self.input_lag_order
        self.delta_current_history = [0.0] * self.input_lag_order
        self.previous_current_c_rate = current_c_rate
        self.step_count = 0
        self.clip_count = 0
        self.fallback_count = 0

    def predict_step(
        self,
        *,
        current_a: float,
        soc: float,
        temperature_k: float,
        scheduled_c_rate: float,
        delta_current_a: float | None = None,
    ) -> dict[str, Any]:
        """Predict one residual sample and update recursive histories."""

        current_c_rate = float(current_a) / self.nominal_capacity_ah
        if delta_current_a is None:
            delta_c_rate = current_c_rate - self.previous_current_c_rate
        else:
            delta_c_rate = float(delta_current_a) / self.nominal_capacity_ah
        feature = self.feature_vector(
            soc=float(soc),
            scheduled_c_rate=float(scheduled_c_rate),
            temperature_k=float(temperature_k),
            residual_lags=self.residual_history,
            current_lags=[current_c_rate] + self.current_history[:-1],
            delta_current_lags=[delta_c_rate] + self.delta_current_history[:-1],
        )
        raw = float(feature @ self.coefficients)
        fallback = bool(not np.isfinite(raw))
        if fallback:
            residual = 0.0
            self.fallback_count += 1
        else:
            residual = float(np.clip(raw, -self.residual_clip_abs_v, self.residual_clip_abs_v))
            if residual != raw:
                self.clip_count += 1

        self._push_history(
            residual=residual,
            current_c_rate=current_c_rate,
            delta_c_rate=delta_c_rate,
        )
        self.step_count += 1
        return {
            "residual_v": residual,
            "raw_residual_v": raw,
            "fallback": fallback,
            "clip_count": int(self.clip_count),
            "fallback_count": int(self.fallback_count),
            "feature_count": int(feature.size),
        }

    def simulate_trace(
        self,
        *,
        current_a: np.ndarray,
        soc: np.ndarray,
        temperature_k: np.ndarray,
        scheduled_c_rate: np.ndarray,
        delta_current_a: np.ndarray,
    ) -> np.ndarray:
        """Run recursive one-step simulation on a full trace."""

        current = np.asarray(current_a, dtype=float)
        residual = np.empty_like(current, dtype=float)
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
        return residual

    def feature_vector(
        self,
        *,
        soc: float,
        scheduled_c_rate: float,
        temperature_k: float,
        residual_lags: list[float] | np.ndarray,
        current_lags: list[float] | np.ndarray,
        delta_current_lags: list[float] | np.ndarray,
    ) -> np.ndarray:
        """Build the LPV basis multiplied by ARX regressors."""

        basis = schedule_basis(
            soc=soc,
            scheduled_c_rate=scheduled_c_rate,
            temperature_k=temperature_k,
            schedule_min=self.schedule_min,
            schedule_max=self.schedule_max,
        )
        regressors = np.asarray(
            [1.0]
            + [float(item) for item in residual_lags]
            + [float(item) for item in current_lags]
            + [float(item) for item in delta_current_lags],
            dtype=float,
        )
        return np.kron(basis, regressors)

    def _push_history(
        self,
        *,
        residual: float,
        current_c_rate: float,
        delta_c_rate: float,
    ) -> None:
        if self.residual_lag_order > 0:
            self.residual_history = [float(residual)] + self.residual_history[:-1]
        if self.input_lag_order > 0:
            self.current_history = [float(current_c_rate)] + self.current_history[:-1]
            self.delta_current_history = [float(delta_c_rate)] + self.delta_current_history[:-1]
        self.previous_current_c_rate = float(current_c_rate)


class ThermalLPVGlobalResidualVoltageModel:
    """Thermal LPV voltage model with a global LPV residual correction branch."""

    def __init__(
        self,
        *,
        thermal_lpv_model: ThermalLPVVoltageModel,
        residual_model: GlobalLPVResidualARXModel,
    ) -> None:
        self.thermal_lpv_model = thermal_lpv_model
        self.residual_model = residual_model
        self.nominal_capacity_ah = float(thermal_lpv_model.nominal_capacity_ah)
        self.metadata = {
            "thermal_lpv_metadata": thermal_lpv_model.metadata,
            "global_lpv_residual_metadata": residual_model.metadata,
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
        """Reset the base thermal LPV model and residual recursion."""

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
        """Return base thermal LPV voltage plus global LPV residual voltage."""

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
                "global_lpv_residual_v": residual_v,
                "global_lpv_raw_residual_v": float(residual["raw_residual_v"]),
                "global_lpv_residual_fallback": bool(residual["fallback"]),
                "global_lpv_residual_clip_count": int(residual["clip_count"]),
                "global_lpv_residual_fallback_count": int(residual["fallback_count"]),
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


def fit_global_lpv_residual_model(
    *,
    traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14_config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Fit, validate, and write a Stage 14A global LPV residual model."""

    if not traces:
        raise ValueError("No residual training traces were selected")
    train, validation = split_traces(traces, stage14_config)
    if not train:
        raise ValueError("Training split is empty")
    model_config = stage14_config["model"]
    base_metadata = load_thermal_lpv_model(thermal_model_dir).metadata
    nominal_capacity_ah = float(base_metadata["nominal_capacity_ah"])
    schedule_min, schedule_max = schedule_bounds(
        train,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    train_dataset = build_fit_dataset(
        traces=train,
        thermal_model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage14_config=stage14_config,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
    )
    coefficients = ridge_fit(
        train_dataset.x,
        train_dataset.y,
        ridge_lambda=float(model_config["ridge_lambda"]),
    )
    model = GlobalLPVResidualARXModel(
        coefficients=coefficients,
        schedule_min=schedule_min,
        schedule_max=schedule_max,
        residual_lag_order=int(model_config["residual_lag_order"]),
        input_lag_order=int(model_config["input_lag_order"]),
        ridge_lambda=float(model_config["ridge_lambda"]),
        residual_clip_abs_v=float(model_config["residual_clip_abs_v"]),
        nominal_capacity_ah=nominal_capacity_ah,
        metadata={},
    )
    train_metrics = validate_residual_model(
        model=model,
        traces=train,
        thermal_model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage14_config=stage14_config,
    )
    validation_metrics = validate_residual_model(
        model=model,
        traces=validation,
        thermal_model_dir=thermal_model_dir,
        stage7_config=stage7_config,
        stage14_config=stage14_config,
    )
    metadata = write_global_lpv_residual_outputs(
        model=model,
        train_dataset=train_dataset,
        train_traces=train,
        validation_traces=validation,
        train_metrics=train_metrics,
        validation_metrics=validation_metrics,
        thermal_model_dir=thermal_model_dir,
        stage14_config=stage14_config,
        repo_root=repo_root,
    )
    return metadata


def load_global_lpv_residual_model(path: str | Path) -> GlobalLPVResidualARXModel:
    """Load a saved global LPV residual model directory or NPZ path."""

    base_path = Path(path)
    if base_path.is_dir():
        npz_path = base_path / "global_lpv_residual_model.npz"
        metadata_path = base_path / "metadata.json"
    else:
        npz_path = base_path
        metadata_path = base_path.with_name("metadata.json")
    data = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return GlobalLPVResidualARXModel(
        coefficients=data["coefficients"],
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
        residual_lag_order=int(data["residual_lag_order"]),
        input_lag_order=int(data["input_lag_order"]),
        ridge_lambda=float(data["ridge_lambda"]),
        residual_clip_abs_v=float(data["residual_clip_abs_v"]),
        nominal_capacity_ah=float(data["nominal_capacity_ah"]),
        metadata=metadata,
    )


def load_global_lpv_residual_voltage_model(
    *,
    residual_model_dir: str | Path,
    thermal_lpv_model_dir: str | Path,
) -> ThermalLPVGlobalResidualVoltageModel:
    """Load the wrapper voltage model used by benchmark observers."""

    return ThermalLPVGlobalResidualVoltageModel(
        thermal_lpv_model=load_thermal_lpv_model(thermal_lpv_model_dir),
        residual_model=load_global_lpv_residual_model(residual_model_dir),
    )


def collect_stage12c_residual_traces(
    *,
    config: dict[str, Any],
    repo_root: Path,
) -> list[ResidualTrace]:
    """Load Stage 12C trace CSVs for Stage 14A residual fitting."""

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
            trace = load_residual_trace(path, trace_config)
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


def load_residual_trace(path: Path, trace_config: dict[str, Any]) -> ResidualTrace:
    """Load the required columns from one Stage 12C trace CSV."""

    frame = pd.read_csv(path)
    voltage_column = first_available_column(frame, trace_config["voltage_column_priority"])
    group_match = CASE_GROUP_PATTERN.match(path.stem)
    group_id = group_match.group("group") if group_match else path.stem
    return ResidualTrace(
        trace_id=path.stem,
        group_id=group_id,
        source_path=path,
        time_s=np.asarray(frame[str(trace_config["time_column"])], dtype=float),
        current_a=np.asarray(frame[str(trace_config["current_column"])], dtype=float),
        soc=np.asarray(frame[str(trace_config["soc_column"])], dtype=float),
        temperature_k=np.asarray(frame[str(trace_config["temperature_column"])], dtype=float),
        voltage_target_v=np.asarray(frame[voltage_column], dtype=float),
    )


def first_available_column(frame: pd.DataFrame, columns: list[Any]) -> str:
    """Return the first configured column present in a frame."""

    for column in columns:
        name = str(column)
        if name in frame:
            return name
    raise KeyError(f"None of the configured columns are present: {columns}")


def split_traces(
    traces: list[ResidualTrace],
    config: dict[str, Any],
) -> tuple[list[ResidualTrace], list[ResidualTrace]]:
    """Split by group id so duplicate initial-error rows do not leak."""

    split_config = config["split"]
    validation_fraction = float(split_config["validation_fraction"])
    validation_modulo = max(2, int(round(1.0 / validation_fraction)))
    seed = str(split_config.get("seed", "stage14a"))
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


def build_fit_dataset(
    *,
    traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14_config: dict[str, Any],
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
) -> ResidualFitDataset:
    """Build a regression dataset from truth minus base thermal LPV voltage."""

    model_config = stage14_config["model"]
    residual_lag_order = int(model_config["residual_lag_order"])
    input_lag_order = int(model_config["input_lag_order"])
    max_lag = max(residual_lag_order, input_lag_order - 1)
    x_blocks = []
    y_blocks = []
    residual_rms_values = []
    for trace in traces:
        base = simulate_base_trace(
            trace=trace,
            thermal_model_dir=thermal_model_dir,
            stage7_config=stage7_config,
            stage14_config=stage14_config,
        )
        residual = trace.voltage_target_v - base["voltage_base_v"]
        residual_rms_values.append(rmse(residual))
        rows = []
        labels = []
        template = GlobalLPVResidualARXModel(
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
            ridge_lambda=float(model_config["ridge_lambda"]),
            residual_clip_abs_v=float(model_config["residual_clip_abs_v"]),
            nominal_capacity_ah=float(base["nominal_capacity_ah"]),
        )
        current_c_rate = trace.current_a / float(base["nominal_capacity_ah"])
        delta_current_c_rate = base["delta_current_a"] / float(base["nominal_capacity_ah"])
        for index in range(max_lag, trace.time_s.size):
            residual_lags = [
                float(residual[index - lag]) for lag in range(1, residual_lag_order + 1)
            ]
            current_lags = [
                float(current_c_rate[index - lag]) for lag in range(input_lag_order)
            ]
            delta_current_lags = [
                float(delta_current_c_rate[index - lag]) for lag in range(input_lag_order)
            ]
            feature = template.feature_vector(
                soc=float(trace.soc[index]),
                scheduled_c_rate=float(base["scheduled_c_rate"][index]),
                temperature_k=float(base["scheduled_temperature_k"][index]),
                residual_lags=residual_lags,
                current_lags=current_lags,
                delta_current_lags=delta_current_lags,
            )
            rows.append(feature)
            labels.append(float(residual[index]))
        if rows:
            x_blocks.append(np.vstack(rows))
            y_blocks.append(np.asarray(labels, dtype=float))
    if not x_blocks:
        raise ValueError("No regression samples were generated")
    y = np.concatenate(y_blocks)
    return ResidualFitDataset(
        x=np.vstack(x_blocks),
        y=y,
        sample_count=int(y.size),
        trace_count=int(len(traces)),
        residual_rms_v=float(np.median(residual_rms_values)) if residual_rms_values else float("nan"),
    )


def simulate_base_trace(
    *,
    trace: ResidualTrace,
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14_config: dict[str, Any],
) -> dict[str, np.ndarray | float]:
    """Run the existing thermal LPV voltage model on truth SOC and temperature."""

    model = load_thermal_lpv_model(thermal_model_dir)
    apply_online_settings(model, stage7_config, stage14_config)
    model.reset(
        initial_bias_current_a=float(trace.current_a[0]),
        initial_temperature_k=float(trace.temperature_k[0]),
    )
    n = trace.time_s.size
    voltage = np.empty(n, dtype=float)
    scheduled_c_rate = np.empty(n, dtype=float)
    scheduled_temperature_k = np.empty(n, dtype=float)
    delta_current_a = np.empty(n, dtype=float)
    dynamic_voltage = np.empty(n, dtype=float)
    baseline_voltage = np.empty(n, dtype=float)
    for index in range(n):
        dt = 0.0 if index == 0 else float(trace.time_s[index] - trace.time_s[index - 1])
        result = model.step(
            current_a=float(trace.current_a[index]),
            soc=float(trace.soc[index]),
            temperature_k=float(trace.temperature_k[index]),
            dt_s=dt,
        )
        voltage[index] = float(result["voltage_terminal_v"])
        scheduled_c_rate[index] = float(result["scheduled_c_rate"])
        scheduled_temperature_k[index] = float(result["scheduled_temperature_k"])
        delta_current_a[index] = float(result["delta_current_a"])
        dynamic_voltage[index] = float(result["dynamic_voltage_v"])
        baseline_voltage[index] = float(result["baseline_voltage_v"])
    return {
        "voltage_base_v": voltage,
        "scheduled_c_rate": scheduled_c_rate,
        "scheduled_temperature_k": scheduled_temperature_k,
        "delta_current_a": delta_current_a,
        "dynamic_voltage_v": dynamic_voltage,
        "baseline_voltage_v": baseline_voltage,
        "nominal_capacity_ah": float(model.nominal_capacity_ah),
    }


def validate_residual_model(
    *,
    model: GlobalLPVResidualARXModel,
    traces: list[ResidualTrace],
    thermal_model_dir: Path,
    stage7_config: dict[str, Any],
    stage14_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute base-vs-residual voltage RMSE on a trace split."""

    if not traces:
        return {
            "trace_count": 0,
            "median_base_voltage_rmse_v": float("nan"),
            "median_corrected_voltage_rmse_v": float("nan"),
            "median_residual_rmse_v": float("nan"),
            "median_voltage_rmse_delta_v": float("nan"),
            "corrected_better_count": 0,
        }
    rows = []
    for trace in traces:
        base = simulate_base_trace(
            trace=trace,
            thermal_model_dir=thermal_model_dir,
            stage7_config=stage7_config,
            stage14_config=stage14_config,
        )
        residual_hat = model.simulate_trace(
            current_a=trace.current_a,
            soc=trace.soc,
            temperature_k=base["scheduled_temperature_k"],
            scheduled_c_rate=base["scheduled_c_rate"],
            delta_current_a=base["delta_current_a"],
        )
        base_error = trace.voltage_target_v - base["voltage_base_v"]
        corrected_error = trace.voltage_target_v - (
            np.asarray(base["voltage_base_v"], dtype=float) + residual_hat
        )
        rows.append(
            {
                "trace_id": trace.trace_id,
                "group_id": trace.group_id,
                "base_voltage_rmse_v": rmse(base_error),
                "corrected_voltage_rmse_v": rmse(corrected_error),
                "residual_rmse_v": rmse(base_error - residual_hat),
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
        "rows": rows,
    }


def ridge_fit(x: np.ndarray, y: np.ndarray, *, ridge_lambda: float) -> np.ndarray:
    """Solve a small ridge-regularized least-squares problem."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be a matrix")
    if y.ndim != 1 or y.size != x.shape[0]:
        raise ValueError("y must be a vector with one row per sample")
    xtx = x.T @ x
    penalty = float(ridge_lambda) * np.eye(x.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    return np.linalg.solve(xtx + penalty, x.T @ y)


def schedule_basis(
    *,
    soc: float,
    scheduled_c_rate: float,
    temperature_k: float,
    schedule_min: dict[str, float],
    schedule_max: dict[str, float],
) -> np.ndarray:
    """Return a compact global LPV scheduling basis."""

    soc_n = normalize(float(soc), schedule_min["soc"], schedule_max["soc"])
    crate_n = normalize(
        float(scheduled_c_rate),
        schedule_min["scheduled_c_rate"],
        schedule_max["scheduled_c_rate"],
    )
    temp_n = normalize(
        float(temperature_k),
        schedule_min["temperature_k"],
        schedule_max["temperature_k"],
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


def normalize(value: float, low: float, high: float) -> float:
    """Normalize to roughly [-1, 1], clipping outside the fitted range."""

    low = float(low)
    high = float(high)
    if high <= low:
        return 0.0
    center = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return float(np.clip((float(value) - center) / half_span, -1.5, 1.5))


def write_global_lpv_residual_outputs(
    *,
    model: GlobalLPVResidualARXModel,
    train_dataset: ResidualFitDataset,
    train_traces: list[ResidualTrace],
    validation_traces: list[ResidualTrace],
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
    thermal_model_dir: Path,
    stage14_config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Write model files and Stage 14A reports."""

    output = stage14_config["output"]
    model_dir = repo_root / output["model_dir"]
    report_dir = repo_root / output["report_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    npz_path = model_dir / "global_lpv_residual_model.npz"
    np.savez_compressed(
        npz_path,
        coefficients=model.coefficients,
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
        residual_lag_order=np.array(model.residual_lag_order, dtype=int),
        input_lag_order=np.array(model.input_lag_order, dtype=int),
        ridge_lambda=np.array(model.ridge_lambda, dtype=float),
        residual_clip_abs_v=np.array(model.residual_clip_abs_v, dtype=float),
        nominal_capacity_ah=np.array(model.nominal_capacity_ah, dtype=float),
    )
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_role": "global_lpv_arx_dynamic_residual_voltage_branch",
        "stage": "14A",
        "target": "V_truth - V_base_existing_thermal_lpv_voltage",
        "does_not_use_loewner": True,
        "source_thermal_lpv_model_dir": str(thermal_model_dir.relative_to(repo_root)),
        "model": {
            "type": "global_lpv_arx_residual",
            "basis": [
                "1",
                "soc",
                "scheduled_c_rate",
                "temperature_k",
                "soc*scheduled_c_rate",
                "soc*temperature_k",
                "scheduled_c_rate*temperature_k",
            ],
            "residual_lag_order": int(model.residual_lag_order),
            "input_lag_order": int(model.input_lag_order),
            "feature_count": int(model.feature_count),
            "ridge_lambda": float(model.ridge_lambda),
            "residual_clip_abs_v": float(model.residual_clip_abs_v),
        },
        "training": {
            "sample_count": int(train_dataset.sample_count),
            "train_trace_count": int(len(train_traces)),
            "validation_trace_count": int(len(validation_traces)),
            "train_trace_ids": [trace.trace_id for trace in train_traces],
            "validation_trace_ids": [trace.trace_id for trace in validation_traces],
            "median_unmodeled_residual_rms_v": float(train_dataset.residual_rms_v),
        },
        "fit_metrics": {
            "train": without_rows(train_metrics),
            "validation": without_rows(validation_metrics),
        },
        "output_files": {
            "model_npz": str(npz_path.relative_to(repo_root)),
            "metadata_json": str((model_dir / "metadata.json").relative_to(repo_root)),
            "model_py": str((model_dir / "model.py").relative_to(repo_root)),
            "summary_json": str((report_dir / "summary.json").relative_to(repo_root)),
            "summary_csv": str((report_dir / "summary.csv").relative_to(repo_root)),
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(json_sanitize(metadata), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (model_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")
    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": stage14_config,
        "model_metadata": metadata,
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
    }
    (report_dir / "summary.json").write_text(
        json.dumps(json_sanitize(summary_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "split": "train",
                **without_rows(train_metrics),
            },
            {
                "split": "validation",
                **without_rows(validation_metrics),
            },
        ]
    ).to_csv(report_dir / "summary.csv", index=False)
    return metadata


def without_rows(metrics: dict[str, Any]) -> dict[str, Any]:
    """Drop per-trace rows from compact metadata sections."""

    return {key: value for key, value in metrics.items() if key != "rows"}


def apply_online_settings(
    model: Any,
    stage7_config: dict[str, Any],
    stage14_config: dict[str, Any],
) -> None:
    """Apply shared current-bias and temperature filter settings."""

    online = stage7_config.get("online", {})
    if "current_bias_filter_tau_s" in online:
        model.current_bias_filter_tau_s = float(online["current_bias_filter_tau_s"])
    thermal_online = stage14_config.get("thermal_online", {})
    if "temperature_filter_tau_s" in thermal_online and hasattr(
        model,
        "temperature_filter_tau_s",
    ):
        model.temperature_filter_tau_s = float(thermal_online["temperature_filter_tau_s"])


def rmse(values: Any) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(array**2)))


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


def _model_py_source() -> str:
    return '''"""Global LPV residual voltage model facade."""

from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.global_lpv_residual import load_global_lpv_residual_model


_MODEL = load_global_lpv_residual_model(HERE)
METADATA = _MODEL.metadata


def load_model():
    return load_global_lpv_residual_model(HERE)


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
