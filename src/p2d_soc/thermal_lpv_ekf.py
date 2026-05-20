"""EKF SOC observers wrapped around the thermal LPV voltage model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from p2d_soc.soc_estimator import LPVSOCObserverConfig


ADAPTIVE_STATE_NONE = "none"
ADAPTIVE_STATE_CAPACITY = "capacity_scale"
ADAPTIVE_STATE_TEMPERATURE = "temperature_bias"
ADAPTIVE_STATE_DYNAMIC_GAIN = "dynamic_gain"
ADAPTIVE_STATES = {
    ADAPTIVE_STATE_NONE,
    ADAPTIVE_STATE_CAPACITY,
    ADAPTIVE_STATE_TEMPERATURE,
    ADAPTIVE_STATE_DYNAMIC_GAIN,
}


@dataclass(frozen=True)
class ThermalLPVEKFConfig:
    """Tunable constants for the thermal LPV EKF observer."""

    initial_soc_std: float = 0.03
    initial_voltage_bias_std_v: float = 0.002
    process_soc_std_per_sqrt_s: float = 3.0e-5
    process_voltage_bias_std_v_per_sqrt_s: float = 5.0e-5
    measurement_voltage_std_v: float = 0.010
    max_abs_voltage_bias_v: float = 0.08
    min_abs_dv_dsoc_v: float = 0.02
    max_abs_soc_correction_per_step: float = 0.005
    innovation_clip_v: float = 0.08
    min_innovation_covariance_v2: float = 1.0e-12
    covariance_floor: float = 1.0e-12
    adaptive_state: str = ADAPTIVE_STATE_NONE
    initial_capacity_scale: float = 1.0
    initial_capacity_scale_std: float = 0.02
    process_capacity_scale_std_per_sqrt_s: float = 1.0e-6
    capacity_scale_bounds: tuple[float, float] = (0.85, 1.05)
    initial_temperature_bias_k: float = 0.0
    initial_temperature_bias_std_k: float = 1.0
    process_temperature_bias_std_k_per_sqrt_s: float = 1.0e-3
    max_abs_temperature_bias_k: float = 5.0
    temperature_slope_step_k: float = 0.25
    initial_dynamic_gain: float = 1.0
    initial_dynamic_gain_std: float = 0.05
    process_dynamic_gain_std_per_sqrt_s: float = 1.0e-4
    dynamic_gain_bounds: tuple[float, float] = (0.7, 1.5)
    dynamic_gain_update_min_abs_current_step_a: float = 0.0

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "ThermalLPVEKFConfig":
        """Build config from a YAML-compatible dictionary."""

        values = values or {}
        capacity_bounds = values.get("capacity_scale_bounds", cls.capacity_scale_bounds)
        dynamic_bounds = values.get("dynamic_gain_bounds", cls.dynamic_gain_bounds)
        return cls(
            initial_soc_std=float(values.get("initial_soc_std", cls.initial_soc_std)),
            initial_voltage_bias_std_v=float(
                values.get(
                    "initial_voltage_bias_std_v",
                    cls.initial_voltage_bias_std_v,
                )
            ),
            process_soc_std_per_sqrt_s=float(
                values.get(
                    "process_soc_std_per_sqrt_s",
                    cls.process_soc_std_per_sqrt_s,
                )
            ),
            process_voltage_bias_std_v_per_sqrt_s=float(
                values.get(
                    "process_voltage_bias_std_v_per_sqrt_s",
                    cls.process_voltage_bias_std_v_per_sqrt_s,
                )
            ),
            measurement_voltage_std_v=float(
                values.get("measurement_voltage_std_v", cls.measurement_voltage_std_v)
            ),
            max_abs_voltage_bias_v=float(
                values.get("max_abs_voltage_bias_v", cls.max_abs_voltage_bias_v)
            ),
            min_abs_dv_dsoc_v=float(
                values.get("min_abs_dv_dsoc_v", cls.min_abs_dv_dsoc_v)
            ),
            max_abs_soc_correction_per_step=float(
                values.get(
                    "max_abs_soc_correction_per_step",
                    cls.max_abs_soc_correction_per_step,
                )
            ),
            innovation_clip_v=float(values.get("innovation_clip_v", cls.innovation_clip_v)),
            min_innovation_covariance_v2=float(
                values.get(
                    "min_innovation_covariance_v2",
                    cls.min_innovation_covariance_v2,
                )
            ),
            covariance_floor=float(values.get("covariance_floor", cls.covariance_floor)),
            adaptive_state=str(values.get("adaptive_state", cls.adaptive_state)),
            initial_capacity_scale=float(
                values.get("initial_capacity_scale", cls.initial_capacity_scale)
            ),
            initial_capacity_scale_std=float(
                values.get(
                    "initial_capacity_scale_std",
                    cls.initial_capacity_scale_std,
                )
            ),
            process_capacity_scale_std_per_sqrt_s=float(
                values.get(
                    "process_capacity_scale_std_per_sqrt_s",
                    cls.process_capacity_scale_std_per_sqrt_s,
                )
            ),
            capacity_scale_bounds=(float(capacity_bounds[0]), float(capacity_bounds[1])),
            initial_temperature_bias_k=float(
                values.get(
                    "initial_temperature_bias_k",
                    cls.initial_temperature_bias_k,
                )
            ),
            initial_temperature_bias_std_k=float(
                values.get(
                    "initial_temperature_bias_std_k",
                    cls.initial_temperature_bias_std_k,
                )
            ),
            process_temperature_bias_std_k_per_sqrt_s=float(
                values.get(
                    "process_temperature_bias_std_k_per_sqrt_s",
                    cls.process_temperature_bias_std_k_per_sqrt_s,
                )
            ),
            max_abs_temperature_bias_k=float(
                values.get(
                    "max_abs_temperature_bias_k",
                    cls.max_abs_temperature_bias_k,
                )
            ),
            temperature_slope_step_k=float(
                values.get("temperature_slope_step_k", cls.temperature_slope_step_k)
            ),
            initial_dynamic_gain=float(
                values.get("initial_dynamic_gain", cls.initial_dynamic_gain)
            ),
            initial_dynamic_gain_std=float(
                values.get("initial_dynamic_gain_std", cls.initial_dynamic_gain_std)
            ),
            process_dynamic_gain_std_per_sqrt_s=float(
                values.get(
                    "process_dynamic_gain_std_per_sqrt_s",
                    cls.process_dynamic_gain_std_per_sqrt_s,
                )
            ),
            dynamic_gain_bounds=(float(dynamic_bounds[0]), float(dynamic_bounds[1])),
            dynamic_gain_update_min_abs_current_step_a=float(
                values.get(
                    "dynamic_gain_update_min_abs_current_step_a",
                    cls.dynamic_gain_update_min_abs_current_step_a,
                )
            ),
        )

    def validate(self) -> None:
        """Validate numeric ranges that would otherwise destabilize the EKF."""

        if self.initial_soc_std <= 0.0:
            raise ValueError("initial_soc_std must be positive")
        if self.initial_voltage_bias_std_v <= 0.0:
            raise ValueError("initial_voltage_bias_std_v must be positive")
        if self.process_soc_std_per_sqrt_s < 0.0:
            raise ValueError("process_soc_std_per_sqrt_s must be non-negative")
        if self.process_voltage_bias_std_v_per_sqrt_s < 0.0:
            raise ValueError("process_voltage_bias_std_v_per_sqrt_s must be non-negative")
        if self.measurement_voltage_std_v <= 0.0:
            raise ValueError("measurement_voltage_std_v must be positive")
        if self.max_abs_voltage_bias_v <= 0.0:
            raise ValueError("max_abs_voltage_bias_v must be positive")
        if self.min_abs_dv_dsoc_v < 0.0:
            raise ValueError("min_abs_dv_dsoc_v must be non-negative")
        if self.max_abs_soc_correction_per_step < 0.0:
            raise ValueError("max_abs_soc_correction_per_step must be non-negative")
        if self.innovation_clip_v <= 0.0:
            raise ValueError("innovation_clip_v must be positive")
        if self.min_innovation_covariance_v2 <= 0.0:
            raise ValueError("min_innovation_covariance_v2 must be positive")
        if self.covariance_floor <= 0.0:
            raise ValueError("covariance_floor must be positive")
        if self.adaptive_state not in ADAPTIVE_STATES:
            raise ValueError(f"Unsupported adaptive_state: {self.adaptive_state}")
        cap_low, cap_high = self.capacity_scale_bounds
        if cap_low <= 0.0 or cap_low >= cap_high:
            raise ValueError("capacity_scale_bounds must satisfy 0 < low < high")
        if not cap_low <= self.initial_capacity_scale <= cap_high:
            raise ValueError("initial_capacity_scale must be inside capacity_scale_bounds")
        if self.initial_capacity_scale_std <= 0.0:
            raise ValueError("initial_capacity_scale_std must be positive")
        if self.process_capacity_scale_std_per_sqrt_s < 0.0:
            raise ValueError("process_capacity_scale_std_per_sqrt_s must be non-negative")
        if self.initial_temperature_bias_std_k <= 0.0:
            raise ValueError("initial_temperature_bias_std_k must be positive")
        if self.process_temperature_bias_std_k_per_sqrt_s < 0.0:
            raise ValueError(
                "process_temperature_bias_std_k_per_sqrt_s must be non-negative"
            )
        if self.max_abs_temperature_bias_k <= 0.0:
            raise ValueError("max_abs_temperature_bias_k must be positive")
        if abs(self.initial_temperature_bias_k) > self.max_abs_temperature_bias_k:
            raise ValueError("initial_temperature_bias_k exceeds configured bounds")
        if self.temperature_slope_step_k <= 0.0:
            raise ValueError("temperature_slope_step_k must be positive")
        dyn_low, dyn_high = self.dynamic_gain_bounds
        if dyn_low <= 0.0 or dyn_low >= dyn_high:
            raise ValueError("dynamic_gain_bounds must satisfy 0 < low < high")
        if not dyn_low <= self.initial_dynamic_gain <= dyn_high:
            raise ValueError("initial_dynamic_gain must be inside dynamic_gain_bounds")
        if self.initial_dynamic_gain_std <= 0.0:
            raise ValueError("initial_dynamic_gain_std must be positive")
        if self.process_dynamic_gain_std_per_sqrt_s < 0.0:
            raise ValueError("process_dynamic_gain_std_per_sqrt_s must be non-negative")
        if self.dynamic_gain_update_min_abs_current_step_a < 0.0:
            raise ValueError(
                "dynamic_gain_update_min_abs_current_step_a must be non-negative"
            )


class ThermalLPVEKFSOCObserver:
    """SOC EKF using the thermal LPV voltage model as output map."""

    def __init__(
        self,
        *,
        thermal_lpv_model: Any,
        observer_config: LPVSOCObserverConfig | None = None,
        ekf_config: ThermalLPVEKFConfig | None = None,
    ) -> None:
        self.thermal_lpv_model = thermal_lpv_model
        self.observer_config = observer_config or LPVSOCObserverConfig()
        self.observer_config.validate()
        self.ekf_config = ekf_config or ThermalLPVEKFConfig()
        self.ekf_config.validate()
        self.nominal_capacity_ah = float(thermal_lpv_model.nominal_capacity_ah)
        self.state_index = {"soc": 0, "voltage_bias": 1}
        if self.ekf_config.adaptive_state != ADAPTIVE_STATE_NONE:
            self.state_index[self.ekf_config.adaptive_state] = 2
        self.state_size = len(self.state_index)
        self.reset(initial_soc=0.5)

    def reset(
        self,
        initial_soc: float,
        initial_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        """Reset EKF state, covariance, residual filter, and voltage-model state."""

        self.x = np.zeros(self.state_size, dtype=float)
        self.x[self.state_index["soc"]] = self._clip_soc(float(initial_soc))
        self.x[self.state_index["voltage_bias"]] = 0.0
        std_values = [
            self.ekf_config.initial_soc_std,
            self.ekf_config.initial_voltage_bias_std_v,
        ]
        if self.ekf_config.adaptive_state == ADAPTIVE_STATE_CAPACITY:
            self.x[self.state_index[ADAPTIVE_STATE_CAPACITY]] = (
                self.ekf_config.initial_capacity_scale
            )
            std_values.append(self.ekf_config.initial_capacity_scale_std)
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_TEMPERATURE:
            self.x[self.state_index[ADAPTIVE_STATE_TEMPERATURE]] = (
                self.ekf_config.initial_temperature_bias_k
            )
            std_values.append(self.ekf_config.initial_temperature_bias_std_k)
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_DYNAMIC_GAIN:
            self.x[self.state_index[ADAPTIVE_STATE_DYNAMIC_GAIN]] = (
                self.ekf_config.initial_dynamic_gain
            )
            std_values.append(self.ekf_config.initial_dynamic_gain_std)
        self.p_cov = np.diag(np.asarray(std_values, dtype=float) ** 2)
        self.previous_current_a = (
            0.0 if initial_current_a is None else float(initial_current_a)
        )
        self._has_previous_current = initial_current_a is not None
        self.filtered_residual_v = 0.0
        self._residual_filter_initialized = False
        self.step_count = 0
        self.ekf_fallback_count = 0
        self.ekf_bias_limit_count = 0
        self.ekf_state_limit_count = 0
        self.thermal_lpv_model.reset(
            initial_bias_current_a=initial_current_a,
            initial_temperature_k=initial_temperature_k,
        )

    @property
    def soc_hat(self) -> float:
        return float(self.x[self.state_index["soc"]])

    @property
    def voltage_bias_v(self) -> float:
        return float(self.x[self.state_index["voltage_bias"]])

    @property
    def capacity_scale_hat(self) -> float:
        index = self.state_index.get(ADAPTIVE_STATE_CAPACITY)
        if index is None:
            return float(self.observer_config.capacity_scale)
        return float(self.x[index])

    @property
    def temperature_bias_k(self) -> float:
        index = self.state_index.get(ADAPTIVE_STATE_TEMPERATURE)
        if index is None:
            return 0.0
        return float(self.x[index])

    @property
    def dynamic_gain(self) -> float:
        index = self.state_index.get(ADAPTIVE_STATE_DYNAMIC_GAIN)
        if index is None:
            return 1.0
        return float(self.x[index])

    def step(
        self,
        current_a: float,
        measured_voltage_v: float,
        temperature_k: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        """Process one sample and return SOC, voltage, and EKF diagnostics."""

        dt = self.observer_config.default_dt_s if dt_s is None else float(dt_s)
        if dt < 0.0:
            raise ValueError("dt_s must be non-negative")

        current = float(current_a)
        measured_voltage = float(measured_voltage_v)
        previous_current_for_gate = (
            self.previous_current_a if self._has_previous_current else current
        )
        current_step_delta_a = float(current - previous_current_for_gate)
        if not self._has_previous_current:
            average_current = current
            self._has_previous_current = True
        else:
            average_current = 0.5 * (self.previous_current_a + current)

        x_pred, p_pred, f_jacobian, soc_pred_unclipped = self._predict_state(
            average_current_a=average_current,
            dt_s=dt,
        )
        soc_pred = float(x_pred[self.state_index["soc"]])
        bias_pred = float(x_pred[self.state_index["voltage_bias"]])
        temperature_bias_pred = self._state_value(
            x_pred,
            ADAPTIVE_STATE_TEMPERATURE,
            default=0.0,
        )
        dynamic_gain_pred = self._state_value(
            x_pred,
            ADAPTIVE_STATE_DYNAMIC_GAIN,
            default=1.0,
        )

        lpv_output = self.thermal_lpv_model.step(
            current_a=current,
            soc=soc_pred,
            temperature_k=float(temperature_k) + temperature_bias_pred,
            dt_s=dt,
        )
        scheduled_c_rate = float(
            lpv_output.get("scheduled_c_rate", current / self.nominal_capacity_ah)
        )
        scheduled_temperature_k = float(
            lpv_output.get("scheduled_temperature_k", float(temperature_k))
        )
        baseline_slope = self.baseline_slope_v_per_soc(
            soc_pred,
            scheduled_c_rate,
            scheduled_temperature_k,
        )
        temperature_slope = self.baseline_slope_v_per_temperature(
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
        baseline_voltage = float(lpv_output.get("baseline_voltage_v", np.nan))
        dynamic_voltage = float(lpv_output.get("dynamic_voltage_v", np.nan))
        raw_lpv_voltage = float(lpv_output.get("voltage_terminal_v", np.nan))
        if self.ekf_config.adaptive_state == ADAPTIVE_STATE_DYNAMIC_GAIN:
            base_voltage_pred = float(baseline_voltage + dynamic_gain_pred * dynamic_voltage)
        else:
            base_voltage_pred = raw_lpv_voltage
        voltage_pred = float(base_voltage_pred + bias_pred)
        voltage_residual = float(measured_voltage - voltage_pred)

        fallback_reason = self._pre_update_fallback_reason(
            p_pred=p_pred,
            base_voltage_pred=base_voltage_pred,
            voltage_pred=voltage_pred,
            voltage_residual=voltage_residual,
            baseline_slope=baseline_slope,
        )
        kalman_gain = np.zeros((self.state_size, 1), dtype=float)
        innovation_used = float(
            np.clip(
                voltage_residual,
                -self.ekf_config.innovation_clip_v,
                self.ekf_config.innovation_clip_v,
            )
        )
        innovation_clipped = bool(innovation_used != voltage_residual)
        p_new = p_pred
        ekf_update_applied = False
        bias_only_update = False
        result_voltage_pred = voltage_pred
        result_voltage_residual = voltage_residual
        soc_hat_unclipped = soc_pred
        correction_disabled_reason = "enabled"
        x_new = x_pred.copy()
        dynamic_gain_update_enabled = self._dynamic_gain_measurement_update_enabled(
            current_step_delta_a
        )

        if fallback_reason is None:
            h_jacobian = self._measurement_jacobian(
                baseline_slope=baseline_slope,
                temperature_slope=temperature_slope,
                dynamic_voltage=dynamic_voltage,
                dynamic_gain_update_enabled=dynamic_gain_update_enabled,
            )
            bias_only_update = bool(
                h_jacobian[0, self.state_index["soc"]] == 0.0
                and np.count_nonzero(np.abs(h_jacobian) > 0.0) == 1
            )
            s_value = float(
                (h_jacobian @ p_pred @ h_jacobian.T)[0, 0]
                + self.ekf_config.measurement_voltage_std_v**2
            )
            if not np.isfinite(s_value) or s_value <= self.ekf_config.min_innovation_covariance_v2:
                fallback_reason = "invalid_innovation_covariance"
            else:
                kalman_gain = (p_pred @ h_jacobian.T) / s_value
                delta = kalman_gain.reshape(self.state_size) * innovation_used
                delta[self.state_index["soc"]] = float(
                    np.clip(
                        delta[self.state_index["soc"]],
                        -self.ekf_config.max_abs_soc_correction_per_step,
                        self.ekf_config.max_abs_soc_correction_per_step,
                    )
                )
                dynamic_gain_index = self.state_index.get(ADAPTIVE_STATE_DYNAMIC_GAIN)
                if dynamic_gain_index is not None and not dynamic_gain_update_enabled:
                    delta[dynamic_gain_index] = 0.0
                x_new = x_pred + delta
                soc_hat_unclipped = float(x_new[self.state_index["soc"]])
                x_new, state_limit_hit = self._clip_state_vector(x_new)
                if state_limit_hit:
                    self.ekf_state_limit_count += 1
                identity = np.eye(self.state_size, dtype=float)
                kh = kalman_gain @ h_jacobian
                p_new = (identity - kh) @ p_pred @ (identity - kh).T + (
                    kalman_gain @ kalman_gain.T
                ) * self.ekf_config.measurement_voltage_std_v**2
                fallback_reason = self._post_update_fallback_reason(
                    x_new=x_new,
                    p_new=p_new,
                )
                ekf_update_applied = fallback_reason is None

        if ekf_update_applied:
            filtered_residual = self._filter_residual(voltage_residual, dt)
            self.x = x_new
            self.p_cov = self._symmetrize_covariance(p_new)
            correction_disabled_reason = (
                "ekf_update_bias_only" if bias_only_update else "ekf_update"
            )
        else:
            if np.isfinite(base_voltage_pred):
                result_voltage_pred = base_voltage_pred
                result_voltage_residual = float(measured_voltage - base_voltage_pred)
            filtered_residual = self._filter_residual(result_voltage_residual, dt)
            fallback_result = self._fallback_update(
                reason=str(fallback_reason or "unknown"),
                x_pred=x_pred,
                filtered_residual=filtered_residual,
                baseline_slope=baseline_slope,
                lpv_clipped=lpv_clipped,
                p_pred=p_pred,
            )
            soc_hat_unclipped = float(fallback_result["soc_hat_unclipped"])
            correction_disabled_reason = str(fallback_result["correction_disabled_reason"])

        self.previous_current_a = current
        self.step_count += 1

        result = {
            "soc_hat": float(self.x[self.state_index["soc"]]),
            "soc_pred": float(soc_pred),
            "soc_pred_unclipped": float(soc_pred_unclipped),
            "soc_correction": float(self.x[self.state_index["soc"]] - soc_pred),
            "soc_correction_enabled": bool(
                ekf_update_applied
                or self.x[self.state_index["soc"]] != soc_pred
            ),
            "soc_correction_disabled_reason": correction_disabled_reason,
            "voltage_pred_v": float(result_voltage_pred),
            "measured_voltage_v": measured_voltage,
            "voltage_residual_v": float(result_voltage_residual),
            "filtered_residual_v": float(filtered_residual),
            "baseline_slope_v_per_soc": float(baseline_slope),
            "baseline_slope_v_per_temperature_k": float(temperature_slope),
            "scheduled_c_rate": scheduled_c_rate,
            "actual_c_rate": float(
                lpv_output.get("actual_c_rate", current / self.nominal_capacity_ah)
            ),
            "bias_current_slow_a": float(lpv_output.get("bias_current_slow_a", current)),
            "delta_current_a": float(lpv_output.get("delta_current_a", 0.0)),
            "temperature_k": float(lpv_output.get("temperature_k", float(temperature_k))),
            "measured_temperature_k": float(temperature_k),
            "scheduled_temperature_k": scheduled_temperature_k,
            "lpv_clip_count": int(lpv_output.get("clip_count", 0)),
            "temperature_clip_count": int(lpv_output.get("temperature_clip_count", 0)),
            "lpv_voltage_baseline_v": baseline_voltage,
            "lpv_voltage_dynamic_v": dynamic_voltage,
            "step_count": int(self.step_count),
            "soc_clipped": bool(self.x[self.state_index["soc"]] != soc_hat_unclipped),
            "ekf_cov_trace": float(np.trace(self.p_cov)),
            "ekf_innovation_v": float(voltage_residual),
            "ekf_innovation_used_v": float(innovation_used),
            "ekf_innovation_clipped": bool(innovation_clipped),
            "ekf_gain_soc": float(kalman_gain[self.state_index["soc"], 0]),
            "ekf_gain_bias": float(kalman_gain[self.state_index["voltage_bias"], 0]),
            "ekf_voltage_bias_v": float(self.x[self.state_index["voltage_bias"]]),
            "ekf_capacity_scale_hat": float(self.capacity_scale_hat),
            "ekf_temperature_bias_k": float(self.temperature_bias_k),
            "ekf_dynamic_gain": float(self.dynamic_gain),
            "ekf_adaptive_state": self.ekf_config.adaptive_state,
            "ekf_dynamic_gain_update_enabled": bool(dynamic_gain_update_enabled),
            "ekf_dynamic_gain_current_step_delta_a": float(current_step_delta_a),
            "ekf_dynamic_gain_update_threshold_a": float(
                self.ekf_config.dynamic_gain_update_min_abs_current_step_a
            ),
            "ekf_update_applied": bool(ekf_update_applied),
            "ekf_bias_only_update": bool(bias_only_update and ekf_update_applied),
            "ekf_fallback": bool(not ekf_update_applied),
            "ekf_fallback_count": int(self.ekf_fallback_count),
            "ekf_fallback_reason": "none" if ekf_update_applied else correction_disabled_reason,
            "ekf_bias_limit_count": int(self.ekf_bias_limit_count),
            "ekf_state_limit_count": int(self.ekf_state_limit_count),
            "ekf_diverged": bool(
                not np.all(np.isfinite(self.x)) or not self._is_positive_definite(self.p_cov)
            ),
            "ekf_transition_jacobian_soc_capacity": float(
                f_jacobian[
                    self.state_index["soc"],
                    self.state_index.get(ADAPTIVE_STATE_CAPACITY, self.state_index["soc"]),
                ]
                if self.ekf_config.adaptive_state == ADAPTIVE_STATE_CAPACITY
                else 0.0
            ),
        }
        optional_gain_keys = {
            ADAPTIVE_STATE_TEMPERATURE: "ekf_gain_temperature_bias",
            ADAPTIVE_STATE_DYNAMIC_GAIN: "ekf_gain_dynamic_gain",
            ADAPTIVE_STATE_CAPACITY: "ekf_gain_capacity_scale",
        }
        for state_name, key in optional_gain_keys.items():
            index = self.state_index.get(state_name)
            result[key] = float(kalman_gain[index, 0]) if index is not None else 0.0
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

        h = self.observer_config.slope_step_soc
        low = max(self.observer_config.soc_min, float(soc) - h)
        high = min(self.observer_config.soc_max, float(soc) + h)
        if high <= low:
            return 0.0
        v_low = self.thermal_lpv_model.baseline_voltage_at(low, c_rate, temperature_k)
        v_high = self.thermal_lpv_model.baseline_voltage_at(high, c_rate, temperature_k)
        return float((v_high - v_low) / (high - low))

    def baseline_slope_v_per_temperature(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> float:
        """Estimate dVbase/dT by a small finite difference."""

        h = self.ekf_config.temperature_slope_step_k
        low = float(temperature_k) - h
        high = float(temperature_k) + h
        v_low = self.thermal_lpv_model.baseline_voltage_at(soc, c_rate, low)
        v_high = self.thermal_lpv_model.baseline_voltage_at(soc, c_rate, high)
        return float((v_high - v_low) / (high - low))

    def _predict_state(
        self,
        *,
        average_current_a: float,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        x_pred = self.x.copy()
        f_jacobian = np.eye(self.state_size, dtype=float)
        capacity_scale = self._state_value(
            x_pred,
            ADAPTIVE_STATE_CAPACITY,
            default=self.observer_config.capacity_scale,
        )
        capacity_scale = float(
            np.clip(
                capacity_scale,
                self.ekf_config.capacity_scale_bounds[0],
                self.ekf_config.capacity_scale_bounds[1],
            )
        )
        delta_soc = float(average_current_a) * float(dt_s) / (
            3600.0 * self.nominal_capacity_ah * capacity_scale
        )
        soc_pred_unclipped = float(self.x[self.state_index["soc"]]) - delta_soc
        x_pred[self.state_index["soc"]] = self._clip_soc(soc_pred_unclipped)
        capacity_index = self.state_index.get(ADAPTIVE_STATE_CAPACITY)
        if capacity_index is not None:
            f_jacobian[self.state_index["soc"], capacity_index] = float(
                average_current_a
            ) * float(dt_s) / (
                3600.0 * self.nominal_capacity_ah * capacity_scale**2
            )
        q_diag = [
            (self.ekf_config.process_soc_std_per_sqrt_s**2) * max(float(dt_s), 0.0),
            (self.ekf_config.process_voltage_bias_std_v_per_sqrt_s**2)
            * max(float(dt_s), 0.0),
        ]
        if self.ekf_config.adaptive_state == ADAPTIVE_STATE_CAPACITY:
            q_diag.append(
                (self.ekf_config.process_capacity_scale_std_per_sqrt_s**2)
                * max(float(dt_s), 0.0)
            )
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_TEMPERATURE:
            q_diag.append(
                (self.ekf_config.process_temperature_bias_std_k_per_sqrt_s**2)
                * max(float(dt_s), 0.0)
            )
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_DYNAMIC_GAIN:
            q_diag.append(
                (self.ekf_config.process_dynamic_gain_std_per_sqrt_s**2)
                * max(float(dt_s), 0.0)
            )
        p_pred = f_jacobian @ self.p_cov @ f_jacobian.T + np.diag(
            np.asarray(q_diag, dtype=float)
        )
        return x_pred, self._symmetrize_covariance(p_pred), f_jacobian, soc_pred_unclipped

    def _measurement_jacobian(
        self,
        *,
        baseline_slope: float,
        temperature_slope: float,
        dynamic_voltage: float,
        dynamic_gain_update_enabled: bool = True,
    ) -> np.ndarray:
        h_jacobian = np.zeros((1, self.state_size), dtype=float)
        h_jacobian[0, self.state_index["soc"]] = (
            float(baseline_slope)
            if abs(float(baseline_slope)) >= self.ekf_config.min_abs_dv_dsoc_v
            else 0.0
        )
        h_jacobian[0, self.state_index["voltage_bias"]] = 1.0
        if self.ekf_config.adaptive_state == ADAPTIVE_STATE_TEMPERATURE:
            h_jacobian[0, self.state_index[ADAPTIVE_STATE_TEMPERATURE]] = float(
                temperature_slope
            )
        elif (
            self.ekf_config.adaptive_state == ADAPTIVE_STATE_DYNAMIC_GAIN
            and dynamic_gain_update_enabled
        ):
            h_jacobian[0, self.state_index[ADAPTIVE_STATE_DYNAMIC_GAIN]] = float(
                dynamic_voltage
            )
        return h_jacobian

    def _dynamic_gain_measurement_update_enabled(
        self,
        current_step_delta_a: float,
    ) -> bool:
        if self.ekf_config.adaptive_state != ADAPTIVE_STATE_DYNAMIC_GAIN:
            return False
        threshold = float(self.ekf_config.dynamic_gain_update_min_abs_current_step_a)
        if threshold <= 0.0:
            return True
        return bool(abs(float(current_step_delta_a)) >= threshold)

    def _pre_update_fallback_reason(
        self,
        *,
        p_pred: np.ndarray,
        base_voltage_pred: float,
        voltage_pred: float,
        voltage_residual: float,
        baseline_slope: float,
    ) -> str | None:
        if not self._is_positive_definite(p_pred):
            return "invalid_predicted_covariance"
        if not np.isfinite(base_voltage_pred) or not np.isfinite(voltage_pred):
            return "nonfinite_voltage_prediction"
        if not np.isfinite(voltage_residual):
            return "nonfinite_voltage_residual"
        if not np.isfinite(baseline_slope):
            return "nonfinite_baseline_slope"
        return None

    def _post_update_fallback_reason(
        self,
        *,
        x_new: np.ndarray,
        p_new: np.ndarray,
    ) -> str | None:
        if not np.all(np.isfinite(x_new)):
            return "nonfinite_updated_state"
        if not self._is_positive_definite(p_new):
            return "invalid_updated_covariance"
        return None

    def _fallback_update(
        self,
        *,
        reason: str,
        x_pred: np.ndarray,
        filtered_residual: float,
        baseline_slope: float,
        lpv_clipped: bool,
        p_pred: np.ndarray,
    ) -> dict[str, Any]:
        self.ekf_fallback_count += 1
        correction_enabled = (
            np.isfinite(filtered_residual)
            and np.isfinite(baseline_slope)
            and abs(baseline_slope) >= self.observer_config.min_abs_slope_v_per_soc
            and not lpv_clipped
        )
        x_fallback = x_pred.copy()
        if correction_enabled:
            raw_correction = self.observer_config.gain * filtered_residual / baseline_slope
            soc_correction = float(
                np.clip(
                    raw_correction,
                    -self.observer_config.max_abs_soc_correction_per_step,
                    self.observer_config.max_abs_soc_correction_per_step,
                )
            )
        else:
            soc_correction = 0.0
        soc_hat_unclipped = float(x_pred[self.state_index["soc"]] + soc_correction)
        x_fallback[self.state_index["soc"]] = self._clip_soc(soc_hat_unclipped)
        x_fallback, state_limit_hit = self._clip_state_vector(x_fallback)
        if state_limit_hit:
            self.ekf_state_limit_count += 1
        if reason in {
            "invalid_predicted_covariance",
            "invalid_updated_covariance",
            "nonfinite_updated_state",
        }:
            self.p_cov = np.diag(self._initial_std_vector() ** 2)
        else:
            self.p_cov = (
                self._symmetrize_covariance(p_pred)
                if np.all(np.isfinite(p_pred))
                else np.diag(self._initial_std_vector() ** 2)
            )
        self.x = x_fallback
        if correction_enabled:
            disabled_reason = f"ekf_fallback_{reason}_fixed_gain_update"
        elif lpv_clipped:
            disabled_reason = f"ekf_fallback_{reason}_lpv_scheduling_clipped"
        elif not np.isfinite(baseline_slope):
            disabled_reason = f"ekf_fallback_{reason}_nonfinite_baseline_slope"
        elif abs(baseline_slope) < self.observer_config.min_abs_slope_v_per_soc:
            disabled_reason = f"ekf_fallback_{reason}_low_baseline_slope"
        else:
            disabled_reason = f"ekf_fallback_{reason}_nonfinite_residual"
        return {
            "soc_hat_unclipped": soc_hat_unclipped,
            "correction_disabled_reason": disabled_reason,
        }

    def _clip_state_vector(self, values: np.ndarray) -> tuple[np.ndarray, bool]:
        clipped = np.asarray(values, dtype=float).copy()
        state_limit_hit = False
        soc_index = self.state_index["soc"]
        clipped_soc = self._clip_soc(clipped[soc_index])
        state_limit_hit = state_limit_hit or bool(clipped_soc != clipped[soc_index])
        clipped[soc_index] = clipped_soc
        bias_index = self.state_index["voltage_bias"]
        clipped_bias = float(
            np.clip(
                clipped[bias_index],
                -self.ekf_config.max_abs_voltage_bias_v,
                self.ekf_config.max_abs_voltage_bias_v,
            )
        )
        if clipped_bias != clipped[bias_index]:
            self.ekf_bias_limit_count += 1
            state_limit_hit = True
        clipped[bias_index] = clipped_bias
        cap_index = self.state_index.get(ADAPTIVE_STATE_CAPACITY)
        if cap_index is not None:
            cap_low, cap_high = self.ekf_config.capacity_scale_bounds
            clipped_cap = float(np.clip(clipped[cap_index], cap_low, cap_high))
            state_limit_hit = state_limit_hit or bool(clipped_cap != clipped[cap_index])
            clipped[cap_index] = clipped_cap
        temp_index = self.state_index.get(ADAPTIVE_STATE_TEMPERATURE)
        if temp_index is not None:
            clipped_temp = float(
                np.clip(
                    clipped[temp_index],
                    -self.ekf_config.max_abs_temperature_bias_k,
                    self.ekf_config.max_abs_temperature_bias_k,
                )
            )
            state_limit_hit = state_limit_hit or bool(clipped_temp != clipped[temp_index])
            clipped[temp_index] = clipped_temp
        dyn_index = self.state_index.get(ADAPTIVE_STATE_DYNAMIC_GAIN)
        if dyn_index is not None:
            dyn_low, dyn_high = self.ekf_config.dynamic_gain_bounds
            clipped_dyn = float(np.clip(clipped[dyn_index], dyn_low, dyn_high))
            state_limit_hit = state_limit_hit or bool(clipped_dyn != clipped[dyn_index])
            clipped[dyn_index] = clipped_dyn
        return clipped, state_limit_hit

    def _state_value(self, values: np.ndarray, state_name: str, *, default: float) -> float:
        index = self.state_index.get(state_name)
        if index is None:
            return float(default)
        return float(values[index])

    def _initial_std_vector(self) -> np.ndarray:
        values = [
            self.ekf_config.initial_soc_std,
            self.ekf_config.initial_voltage_bias_std_v,
        ]
        if self.ekf_config.adaptive_state == ADAPTIVE_STATE_CAPACITY:
            values.append(self.ekf_config.initial_capacity_scale_std)
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_TEMPERATURE:
            values.append(self.ekf_config.initial_temperature_bias_std_k)
        elif self.ekf_config.adaptive_state == ADAPTIVE_STATE_DYNAMIC_GAIN:
            values.append(self.ekf_config.initial_dynamic_gain_std)
        return np.asarray(values, dtype=float)

    def _filter_residual(self, residual_v: float, dt_s: float) -> float:
        residual = float(residual_v)
        if not self._residual_filter_initialized:
            self.filtered_residual_v = residual
            self._residual_filter_initialized = True
            return self.filtered_residual_v

        tau = self.observer_config.residual_filter_tau_s
        alpha = 1.0 if tau <= 0.0 else dt_s / (tau + dt_s)
        self.filtered_residual_v += alpha * (residual - self.filtered_residual_v)
        return self.filtered_residual_v

    def _clip_soc(self, soc: float) -> float:
        return float(
            np.clip(
                float(soc),
                self.observer_config.soc_min,
                self.observer_config.soc_max,
            )
        )

    def _is_positive_definite(self, matrix: np.ndarray) -> bool:
        matrix = np.asarray(matrix, dtype=float)
        if (
            matrix.shape != (self.state_size, self.state_size)
            or not np.all(np.isfinite(matrix))
        ):
            return False
        try:
            eigenvalues = np.linalg.eigvalsh(self._symmetrize_covariance(matrix))
        except np.linalg.LinAlgError:
            return False
        return bool(np.all(eigenvalues >= self.ekf_config.covariance_floor))

    @staticmethod
    def _symmetrize_covariance(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=float)
        return 0.5 * (matrix + matrix.T)
