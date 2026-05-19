"""SOC observer using coulomb counting plus LPV voltage residual correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from p2d_soc.lpv import LPVVoltageModel


@dataclass(frozen=True)
class LPVSOCObserverConfig:
    """Tunable constants for the lightweight SOC observer."""

    gain: float = 0.05
    residual_filter_tau_s: float = 5.0
    slope_step_soc: float = 0.005
    min_abs_slope_v_per_soc: float = 0.2
    max_abs_soc_correction_per_step: float = 5.0e-4
    soc_min: float = 0.0
    soc_max: float = 1.0
    default_dt_s: float = 1.0
    capacity_scale: float = 1.0

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "LPVSOCObserverConfig":
        """Build config from a YAML-compatible dictionary."""

        bounds = values.get("soc_bounds", [0.0, 1.0])
        if len(bounds) != 2:
            raise ValueError("soc_bounds must contain [min, max]")
        return cls(
            gain=float(values.get("gain", cls.gain)),
            residual_filter_tau_s=float(
                values.get("residual_filter_tau_s", cls.residual_filter_tau_s)
            ),
            slope_step_soc=float(values.get("slope_step_soc", cls.slope_step_soc)),
            min_abs_slope_v_per_soc=float(
                values.get("min_abs_slope_v_per_soc", cls.min_abs_slope_v_per_soc)
            ),
            max_abs_soc_correction_per_step=float(
                values.get(
                    "max_abs_soc_correction_per_step",
                    cls.max_abs_soc_correction_per_step,
                )
            ),
            soc_min=float(bounds[0]),
            soc_max=float(bounds[1]),
            default_dt_s=float(values.get("default_dt_s", cls.default_dt_s)),
            capacity_scale=float(values.get("capacity_scale", cls.capacity_scale)),
        )

    def validate(self) -> None:
        """Validate numeric ranges that would otherwise destabilize the observer."""

        if self.gain < 0.0:
            raise ValueError("gain must be non-negative")
        if self.residual_filter_tau_s < 0.0:
            raise ValueError("residual_filter_tau_s must be non-negative")
        if self.slope_step_soc <= 0.0:
            raise ValueError("slope_step_soc must be positive")
        if self.min_abs_slope_v_per_soc < 0.0:
            raise ValueError("min_abs_slope_v_per_soc must be non-negative")
        if self.max_abs_soc_correction_per_step < 0.0:
            raise ValueError("max_abs_soc_correction_per_step must be non-negative")
        if self.soc_min >= self.soc_max:
            raise ValueError("soc_bounds must satisfy min < max")
        if self.default_dt_s < 0.0:
            raise ValueError("default_dt_s must be non-negative")
        if self.capacity_scale <= 0.0:
            raise ValueError("capacity_scale must be positive")


class LPVSOCObserver:
    """Lightweight SOC observer built around the LPV terminal-voltage model."""

    def __init__(
        self,
        *,
        lpv_model: LPVVoltageModel,
        config: LPVSOCObserverConfig | None = None,
    ) -> None:
        self.lpv_model = lpv_model
        self.config = config or LPVSOCObserverConfig()
        self.config.validate()
        self.nominal_capacity_ah = float(lpv_model.nominal_capacity_ah)
        self.estimated_capacity_ah = self.nominal_capacity_ah * self.config.capacity_scale
        self.reset(initial_soc=0.5)

    def reset(
        self,
        initial_soc: float,
        initial_current_a: float | None = None,
    ) -> None:
        """Reset SOC and dynamic states before processing a new trajectory."""

        self.soc_hat = self._clip_soc(float(initial_soc))
        self.previous_current_a = 0.0 if initial_current_a is None else float(initial_current_a)
        self._has_previous_current = initial_current_a is not None
        self.filtered_residual_v = 0.0
        self._residual_filter_initialized = False
        self.step_count = 0
        self.lpv_model.reset(initial_bias_current_a=initial_current_a)

    def step(
        self,
        current_a: float,
        measured_voltage_v: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        """Process one sample and return SOC, voltage, and diagnostic outputs."""

        dt = self.config.default_dt_s if dt_s is None else float(dt_s)
        if dt < 0.0:
            raise ValueError("dt_s must be non-negative")

        current = float(current_a)
        measured_voltage = float(measured_voltage_v)
        if not self._has_previous_current:
            average_current = current
            self._has_previous_current = True
        else:
            average_current = 0.5 * (self.previous_current_a + current)

        soc_pred_unclipped = self.soc_hat - average_current * dt / (
            3600.0 * self.estimated_capacity_ah
        )
        soc_pred = self._clip_soc(soc_pred_unclipped)
        lpv_output = self.lpv_model.step(
            current_a=current,
            soc=soc_pred,
            dt_s=dt,
        )

        voltage_pred = float(lpv_output["voltage_terminal_v"])
        voltage_residual = measured_voltage - voltage_pred
        filtered_residual = self._filter_residual(voltage_residual, dt)
        scheduled_c_rate = float(lpv_output["scheduled_c_rate"])
        baseline_slope = self.baseline_slope_v_per_soc(soc_pred, scheduled_c_rate)
        weights = lpv_output.get("weights", {})
        lpv_clipped = bool(weights.get("soc_clipped", False) or weights.get("c_rate_clipped", False))

        correction_enabled = (
            np.isfinite(filtered_residual)
            and np.isfinite(baseline_slope)
            and abs(baseline_slope) >= self.config.min_abs_slope_v_per_soc
            and not lpv_clipped
        )
        correction_disabled_reason = "enabled"
        if not correction_enabled:
            if lpv_clipped:
                correction_disabled_reason = "lpv_scheduling_clipped"
            elif not np.isfinite(baseline_slope):
                correction_disabled_reason = "nonfinite_baseline_slope"
            elif abs(baseline_slope) < self.config.min_abs_slope_v_per_soc:
                correction_disabled_reason = "low_baseline_slope"
            else:
                correction_disabled_reason = "nonfinite_residual"

        if correction_enabled:
            raw_correction = self.config.gain * filtered_residual / baseline_slope
            soc_correction = float(
                np.clip(
                    raw_correction,
                    -self.config.max_abs_soc_correction_per_step,
                    self.config.max_abs_soc_correction_per_step,
                )
            )
        else:
            soc_correction = 0.0

        soc_hat_unclipped = soc_pred + soc_correction
        self.soc_hat = self._clip_soc(soc_hat_unclipped)
        self.previous_current_a = current
        self.step_count += 1

        result = {
            "soc_hat": float(self.soc_hat),
            "soc_pred": float(soc_pred),
            "soc_pred_unclipped": float(soc_pred_unclipped),
            "soc_correction": float(soc_correction),
            "soc_correction_enabled": bool(correction_enabled),
            "soc_correction_disabled_reason": correction_disabled_reason,
            "voltage_pred_v": voltage_pred,
            "measured_voltage_v": measured_voltage,
            "voltage_residual_v": float(voltage_residual),
            "filtered_residual_v": float(filtered_residual),
            "baseline_slope_v_per_soc": float(baseline_slope),
            "scheduled_c_rate": scheduled_c_rate,
            "actual_c_rate": float(lpv_output["actual_c_rate"]),
            "bias_current_slow_a": float(lpv_output["bias_current_slow_a"]),
            "delta_current_a": float(lpv_output["delta_current_a"]),
            "lpv_clip_count": int(lpv_output["clip_count"]),
            "lpv_voltage_baseline_v": float(lpv_output["baseline_voltage_v"]),
            "lpv_voltage_dynamic_v": float(lpv_output["dynamic_voltage_v"]),
            "step_count": int(self.step_count),
            "soc_clipped": bool(self.soc_hat != soc_hat_unclipped),
        }
        for key in (
            "thermal_lpv_voltage_pred_v",
            "thermal_lpv_dynamic_voltage_v",
            "global_lpv_residual_v",
            "global_lpv_raw_residual_v",
            "global_lpv_residual_fallback",
            "global_lpv_residual_clip_count",
            "global_lpv_residual_fallback_count",
            "global_lpv_sid_residual_v",
            "global_lpv_sid_raw_residual_v",
            "global_lpv_sid_residual_fallback",
            "global_lpv_sid_residual_clip_count",
            "global_lpv_sid_residual_fallback_count",
            "global_lpv_sid_state_reset_count",
            "global_lpv_sid_state_norm",
            "global_lpv_sid_max_state_norm",
            "global_time_domain_static_voltage_v",
            "global_time_domain_dynamic_voltage_v",
            "global_time_domain_raw_dynamic_voltage_v",
            "global_time_domain_dynamic_fallback",
            "global_time_domain_dynamic_clip_count",
            "global_time_domain_dynamic_fallback_count",
        ):
            if key in lpv_output:
                result[key] = lpv_output[key]
        return result

    def baseline_slope_v_per_soc(self, soc: float, c_rate: float) -> float:
        """Estimate dVbase/dSOC by a small finite difference."""

        h = self.config.slope_step_soc
        low = max(self.config.soc_min, float(soc) - h)
        high = min(self.config.soc_max, float(soc) + h)
        if high <= low:
            return 0.0
        v_low = self.lpv_model.baseline_voltage_at(low, c_rate)
        v_high = self.lpv_model.baseline_voltage_at(high, c_rate)
        return float((v_high - v_low) / (high - low))

    def _filter_residual(self, residual_v: float, dt_s: float) -> float:
        residual = float(residual_v)
        if not self._residual_filter_initialized:
            self.filtered_residual_v = residual
            self._residual_filter_initialized = True
            return self.filtered_residual_v

        tau = self.config.residual_filter_tau_s
        alpha = 1.0 if tau <= 0.0 else dt_s / (tau + dt_s)
        self.filtered_residual_v += alpha * (residual - self.filtered_residual_v)
        return self.filtered_residual_v

    def _clip_soc(self, soc: float) -> float:
        return float(np.clip(float(soc), self.config.soc_min, self.config.soc_max))


class ThermalLPVSOCObserver:
    """SOC observer using temperature-scheduled LPV voltage residual correction."""

    def __init__(
        self,
        *,
        thermal_lpv_model: Any,
        config: LPVSOCObserverConfig | None = None,
    ) -> None:
        self.thermal_lpv_model = thermal_lpv_model
        self.config = config or LPVSOCObserverConfig()
        self.config.validate()
        self.nominal_capacity_ah = float(thermal_lpv_model.nominal_capacity_ah)
        self.estimated_capacity_ah = self.nominal_capacity_ah * self.config.capacity_scale
        self.reset(initial_soc=0.5)

    def reset(
        self,
        initial_soc: float,
        initial_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        """Reset SOC, voltage ROM states, current bias, and temperature bias."""

        self.soc_hat = self._clip_soc(float(initial_soc))
        self.previous_current_a = (
            0.0 if initial_current_a is None else float(initial_current_a)
        )
        self._has_previous_current = initial_current_a is not None
        self.filtered_residual_v = 0.0
        self._residual_filter_initialized = False
        self.step_count = 0
        self.thermal_lpv_model.reset(
            initial_bias_current_a=initial_current_a,
            initial_temperature_k=initial_temperature_k,
        )

    def step(
        self,
        current_a: float,
        measured_voltage_v: float,
        temperature_k: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        """Process one thermal sample and return SOC and voltage diagnostics."""

        dt = self.config.default_dt_s if dt_s is None else float(dt_s)
        if dt < 0.0:
            raise ValueError("dt_s must be non-negative")

        current = float(current_a)
        measured_voltage = float(measured_voltage_v)
        if not self._has_previous_current:
            average_current = current
            self._has_previous_current = True
        else:
            average_current = 0.5 * (self.previous_current_a + current)

        soc_pred_unclipped = self.soc_hat - average_current * dt / (
            3600.0 * self.estimated_capacity_ah
        )
        soc_pred = self._clip_soc(soc_pred_unclipped)
        lpv_output = self.thermal_lpv_model.step(
            current_a=current,
            soc=soc_pred,
            temperature_k=float(temperature_k),
            dt_s=dt,
        )

        voltage_pred = float(lpv_output["voltage_terminal_v"])
        voltage_residual = measured_voltage - voltage_pred
        filtered_residual = self._filter_residual(voltage_residual, dt)
        scheduled_c_rate = float(lpv_output["scheduled_c_rate"])
        scheduled_temperature_k = float(lpv_output["scheduled_temperature_k"])
        baseline_slope = self.baseline_slope_v_per_soc(
            soc_pred,
            scheduled_c_rate,
            scheduled_temperature_k,
        )
        weights = lpv_output.get("weights", {})
        lpv_clipped = bool(
            weights.get("soc_clipped", False)
            or weights.get("c_rate_clipped", False)
            or weights.get("temperature_clipped", False)
        )

        correction_enabled = (
            np.isfinite(filtered_residual)
            and np.isfinite(baseline_slope)
            and abs(baseline_slope) >= self.config.min_abs_slope_v_per_soc
            and not lpv_clipped
        )
        correction_disabled_reason = "enabled"
        if not correction_enabled:
            if lpv_clipped:
                correction_disabled_reason = "lpv_scheduling_clipped"
            elif not np.isfinite(baseline_slope):
                correction_disabled_reason = "nonfinite_baseline_slope"
            elif abs(baseline_slope) < self.config.min_abs_slope_v_per_soc:
                correction_disabled_reason = "low_baseline_slope"
            else:
                correction_disabled_reason = "nonfinite_residual"

        if correction_enabled:
            raw_correction = self.config.gain * filtered_residual / baseline_slope
            soc_correction = float(
                np.clip(
                    raw_correction,
                    -self.config.max_abs_soc_correction_per_step,
                    self.config.max_abs_soc_correction_per_step,
                )
            )
        else:
            soc_correction = 0.0

        soc_hat_unclipped = soc_pred + soc_correction
        self.soc_hat = self._clip_soc(soc_hat_unclipped)
        self.previous_current_a = current
        self.step_count += 1

        result = {
            "soc_hat": float(self.soc_hat),
            "soc_pred": float(soc_pred),
            "soc_pred_unclipped": float(soc_pred_unclipped),
            "soc_correction": float(soc_correction),
            "soc_correction_enabled": bool(correction_enabled),
            "soc_correction_disabled_reason": correction_disabled_reason,
            "voltage_pred_v": voltage_pred,
            "measured_voltage_v": measured_voltage,
            "voltage_residual_v": float(voltage_residual),
            "filtered_residual_v": float(filtered_residual),
            "baseline_slope_v_per_soc": float(baseline_slope),
            "scheduled_c_rate": scheduled_c_rate,
            "actual_c_rate": float(lpv_output["actual_c_rate"]),
            "bias_current_slow_a": float(lpv_output["bias_current_slow_a"]),
            "delta_current_a": float(lpv_output["delta_current_a"]),
            "temperature_k": float(lpv_output["temperature_k"]),
            "scheduled_temperature_k": scheduled_temperature_k,
            "lpv_clip_count": int(lpv_output["clip_count"]),
            "temperature_clip_count": int(lpv_output["temperature_clip_count"]),
            "lpv_voltage_baseline_v": float(lpv_output["baseline_voltage_v"]),
            "lpv_voltage_dynamic_v": float(lpv_output["dynamic_voltage_v"]),
            "step_count": int(self.step_count),
            "soc_clipped": bool(self.soc_hat != soc_hat_unclipped),
        }
        for key in (
            "thermal_lpv_voltage_pred_v",
            "thermal_lpv_dynamic_voltage_v",
            "global_lpv_residual_v",
            "global_lpv_raw_residual_v",
            "global_lpv_residual_fallback",
            "global_lpv_residual_clip_count",
            "global_lpv_residual_fallback_count",
            "global_lpv_sid_residual_v",
            "global_lpv_sid_raw_residual_v",
            "global_lpv_sid_residual_fallback",
            "global_lpv_sid_residual_clip_count",
            "global_lpv_sid_residual_fallback_count",
            "global_lpv_sid_state_reset_count",
            "global_lpv_sid_state_norm",
            "global_lpv_sid_max_state_norm",
            "global_time_domain_static_voltage_v",
            "global_time_domain_dynamic_voltage_v",
            "global_time_domain_raw_dynamic_voltage_v",
            "global_time_domain_dynamic_fallback",
            "global_time_domain_dynamic_clip_count",
            "global_time_domain_dynamic_fallback_count",
        ):
            if key in lpv_output:
                result[key] = lpv_output[key]
        return result

    def baseline_slope_v_per_soc(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> float:
        """Estimate dVbase/dSOC by a small finite difference."""

        h = self.config.slope_step_soc
        low = max(self.config.soc_min, float(soc) - h)
        high = min(self.config.soc_max, float(soc) + h)
        if high <= low:
            return 0.0
        v_low = self.thermal_lpv_model.baseline_voltage_at(low, c_rate, temperature_k)
        v_high = self.thermal_lpv_model.baseline_voltage_at(high, c_rate, temperature_k)
        return float((v_high - v_low) / (high - low))

    def _filter_residual(self, residual_v: float, dt_s: float) -> float:
        residual = float(residual_v)
        if not self._residual_filter_initialized:
            self.filtered_residual_v = residual
            self._residual_filter_initialized = True
            return self.filtered_residual_v

        tau = self.config.residual_filter_tau_s
        alpha = 1.0 if tau <= 0.0 else dt_s / (tau + dt_s)
        self.filtered_residual_v += alpha * (residual - self.filtered_residual_v)
        return self.filtered_residual_v

    def _clip_soc(self, soc: float) -> float:
        return float(np.clip(float(soc), self.config.soc_min, self.config.soc_max))
