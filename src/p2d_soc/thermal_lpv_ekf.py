"""EKF SOC observer wrapped around the thermal LPV voltage model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from p2d_soc.soc_estimator import LPVSOCObserverConfig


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

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "ThermalLPVEKFConfig":
        """Build config from a YAML-compatible dictionary."""

        values = values or {}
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


class ThermalLPVEKFSOCObserver:
    """SOC and voltage-bias EKF using the thermal LPV voltage model as output map."""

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
        self.estimated_capacity_ah = (
            self.nominal_capacity_ah * self.observer_config.capacity_scale
        )
        self.reset(initial_soc=0.5)

    def reset(
        self,
        initial_soc: float,
        initial_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        """Reset EKF state, covariance, residual filter, and voltage-model state."""

        self.x = np.asarray([self._clip_soc(float(initial_soc)), 0.0], dtype=float)
        self.p_cov = np.diag(
            [
                self.ekf_config.initial_soc_std**2,
                self.ekf_config.initial_voltage_bias_std_v**2,
            ]
        )
        self.previous_current_a = (
            0.0 if initial_current_a is None else float(initial_current_a)
        )
        self._has_previous_current = initial_current_a is not None
        self.filtered_residual_v = 0.0
        self._residual_filter_initialized = False
        self.step_count = 0
        self.ekf_fallback_count = 0
        self.ekf_bias_limit_count = 0
        self.thermal_lpv_model.reset(
            initial_bias_current_a=initial_current_a,
            initial_temperature_k=initial_temperature_k,
        )

    @property
    def soc_hat(self) -> float:
        return float(self.x[0])

    @property
    def voltage_bias_v(self) -> float:
        return float(self.x[1])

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
        if not self._has_previous_current:
            average_current = current
            self._has_previous_current = True
        else:
            average_current = 0.5 * (self.previous_current_a + current)

        soc_pred_unclipped = float(self.x[0]) - average_current * dt / (
            3600.0 * self.estimated_capacity_ah
        )
        soc_pred = self._clip_soc(soc_pred_unclipped)
        bias_pred = float(self.x[1])
        p_pred = self._predict_covariance(dt)

        lpv_output = self.thermal_lpv_model.step(
            current_a=current,
            soc=soc_pred,
            temperature_k=float(temperature_k),
            dt_s=dt,
        )
        scheduled_c_rate = float(lpv_output.get("scheduled_c_rate", current / self.nominal_capacity_ah))
        scheduled_temperature_k = float(
            lpv_output.get("scheduled_temperature_k", float(temperature_k))
        )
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
        base_voltage_pred = float(lpv_output.get("voltage_terminal_v", np.nan))
        voltage_pred = float(base_voltage_pred + bias_pred)
        voltage_residual = float(measured_voltage - voltage_pred)

        fallback_reason = self._pre_update_fallback_reason(
            p_pred=p_pred,
            base_voltage_pred=base_voltage_pred,
            voltage_pred=voltage_pred,
            voltage_residual=voltage_residual,
            baseline_slope=baseline_slope,
        )
        kalman_gain = np.zeros((2, 1), dtype=float)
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
        filtered_residual = float("nan")
        result_voltage_pred = voltage_pred
        result_voltage_residual = voltage_residual
        soc_correction = 0.0
        soc_hat_unclipped = soc_pred
        bias_hat_unclipped = bias_pred
        correction_disabled_reason = "enabled"

        if fallback_reason is None:
            h_slope = (
                float(baseline_slope)
                if abs(float(baseline_slope)) >= self.ekf_config.min_abs_dv_dsoc_v
                else 0.0
            )
            bias_only_update = bool(h_slope == 0.0)
            h_jacobian = np.asarray([[h_slope, 1.0]], dtype=float)
            s_value = float(
                (h_jacobian @ p_pred @ h_jacobian.T)[0, 0]
                + self.ekf_config.measurement_voltage_std_v**2
            )
            if not np.isfinite(s_value) or s_value <= self.ekf_config.min_innovation_covariance_v2:
                fallback_reason = "invalid_innovation_covariance"
            else:
                kalman_gain = (p_pred @ h_jacobian.T) / s_value
                delta = kalman_gain.reshape(2) * innovation_used
                soc_correction = float(
                    np.clip(
                        delta[0],
                        -self.ekf_config.max_abs_soc_correction_per_step,
                        self.ekf_config.max_abs_soc_correction_per_step,
                    )
                )
                bias_correction = float(delta[1])
                soc_hat_unclipped = float(soc_pred + soc_correction)
                bias_hat_unclipped = float(bias_pred + bias_correction)
                identity = np.eye(2, dtype=float)
                kh = kalman_gain @ h_jacobian
                p_new = (identity - kh) @ p_pred @ (identity - kh).T + (
                    kalman_gain @ kalman_gain.T
                ) * self.ekf_config.measurement_voltage_std_v**2
                fallback_reason = self._post_update_fallback_reason(
                    soc_hat_unclipped=soc_hat_unclipped,
                    bias_hat_unclipped=bias_hat_unclipped,
                    p_new=p_new,
                )
                ekf_update_applied = fallback_reason is None

        if ekf_update_applied:
            filtered_residual = self._filter_residual(voltage_residual, dt)
            self.x = np.asarray([soc_hat_unclipped, bias_hat_unclipped], dtype=float)
            self.p_cov = self._symmetrize_covariance(p_new)
            correction_disabled_reason = "ekf_update_bias_only" if bias_only_update else "ekf_update"
        else:
            if np.isfinite(base_voltage_pred):
                result_voltage_pred = base_voltage_pred
                result_voltage_residual = float(measured_voltage - base_voltage_pred)
            filtered_residual = self._filter_residual(result_voltage_residual, dt)
            fallback_result = self._fallback_update(
                reason=str(fallback_reason or "unknown"),
                soc_pred=soc_pred,
                bias_pred=bias_pred,
                filtered_residual=filtered_residual,
                baseline_slope=baseline_slope,
                lpv_clipped=lpv_clipped,
                p_pred=p_pred,
            )
            soc_correction = float(fallback_result["soc_correction"])
            soc_hat_unclipped = float(fallback_result["soc_hat_unclipped"])
            bias_hat_unclipped = float(fallback_result["bias_hat_unclipped"])
            correction_disabled_reason = str(fallback_result["correction_disabled_reason"])

        self.previous_current_a = current
        self.step_count += 1

        result = {
            "soc_hat": float(self.x[0]),
            "soc_pred": float(soc_pred),
            "soc_pred_unclipped": float(soc_pred_unclipped),
            "soc_correction": float(self.x[0] - soc_pred),
            "soc_correction_enabled": bool(ekf_update_applied or soc_correction != 0.0),
            "soc_correction_disabled_reason": correction_disabled_reason,
            "voltage_pred_v": float(result_voltage_pred),
            "measured_voltage_v": measured_voltage,
            "voltage_residual_v": float(result_voltage_residual),
            "filtered_residual_v": float(filtered_residual),
            "baseline_slope_v_per_soc": float(baseline_slope),
            "scheduled_c_rate": scheduled_c_rate,
            "actual_c_rate": float(lpv_output.get("actual_c_rate", current / self.nominal_capacity_ah)),
            "bias_current_slow_a": float(lpv_output.get("bias_current_slow_a", current)),
            "delta_current_a": float(lpv_output.get("delta_current_a", 0.0)),
            "temperature_k": float(lpv_output.get("temperature_k", float(temperature_k))),
            "scheduled_temperature_k": scheduled_temperature_k,
            "lpv_clip_count": int(lpv_output.get("clip_count", 0)),
            "temperature_clip_count": int(lpv_output.get("temperature_clip_count", 0)),
            "lpv_voltage_baseline_v": float(lpv_output.get("baseline_voltage_v", np.nan)),
            "lpv_voltage_dynamic_v": float(lpv_output.get("dynamic_voltage_v", np.nan)),
            "step_count": int(self.step_count),
            "soc_clipped": bool(self.x[0] != soc_hat_unclipped),
            "ekf_cov_trace": float(np.trace(self.p_cov)),
            "ekf_innovation_v": float(voltage_residual),
            "ekf_innovation_used_v": float(innovation_used),
            "ekf_innovation_clipped": bool(innovation_clipped),
            "ekf_gain_soc": float(kalman_gain[0, 0]),
            "ekf_gain_bias": float(kalman_gain[1, 0]),
            "ekf_voltage_bias_v": float(self.x[1]),
            "ekf_update_applied": bool(ekf_update_applied),
            "ekf_bias_only_update": bool(bias_only_update and ekf_update_applied),
            "ekf_fallback": bool(not ekf_update_applied),
            "ekf_fallback_count": int(self.ekf_fallback_count),
            "ekf_fallback_reason": "none" if ekf_update_applied else correction_disabled_reason,
            "ekf_bias_limit_count": int(self.ekf_bias_limit_count),
            "ekf_diverged": bool(
                not np.all(np.isfinite(self.x)) or not self._is_positive_definite(self.p_cov)
            ),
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

        h = self.observer_config.slope_step_soc
        low = max(self.observer_config.soc_min, float(soc) - h)
        high = min(self.observer_config.soc_max, float(soc) + h)
        if high <= low:
            return 0.0
        v_low = self.thermal_lpv_model.baseline_voltage_at(low, c_rate, temperature_k)
        v_high = self.thermal_lpv_model.baseline_voltage_at(high, c_rate, temperature_k)
        return float((v_high - v_low) / (high - low))

    def _predict_covariance(self, dt_s: float) -> np.ndarray:
        q_soc = (self.ekf_config.process_soc_std_per_sqrt_s**2) * max(float(dt_s), 0.0)
        q_bias = (
            self.ekf_config.process_voltage_bias_std_v_per_sqrt_s**2
        ) * max(float(dt_s), 0.0)
        return self._symmetrize_covariance(self.p_cov + np.diag([q_soc, q_bias]))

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
        soc_hat_unclipped: float,
        bias_hat_unclipped: float,
        p_new: np.ndarray,
    ) -> str | None:
        if not np.isfinite(soc_hat_unclipped) or not np.isfinite(bias_hat_unclipped):
            return "nonfinite_updated_state"
        if (
            soc_hat_unclipped < self.observer_config.soc_min
            or soc_hat_unclipped > self.observer_config.soc_max
        ):
            return "soc_update_out_of_bounds"
        if abs(bias_hat_unclipped) > self.ekf_config.max_abs_voltage_bias_v:
            self.ekf_bias_limit_count += 1
            return "voltage_bias_limit"
        if not self._is_positive_definite(p_new):
            return "invalid_updated_covariance"
        return None

    def _fallback_update(
        self,
        *,
        reason: str,
        soc_pred: float,
        bias_pred: float,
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
        soc_hat_unclipped = float(soc_pred + soc_correction)
        if reason in {
            "invalid_predicted_covariance",
            "invalid_updated_covariance",
            "nonfinite_updated_state",
        }:
            self.p_cov = np.diag(
                [
                    self.ekf_config.initial_soc_std**2,
                    self.ekf_config.initial_voltage_bias_std_v**2,
                ]
            )
        else:
            self.p_cov = (
                self._symmetrize_covariance(p_pred)
                if np.all(np.isfinite(p_pred))
                else np.diag(
                    [
                        self.ekf_config.initial_soc_std**2,
                        self.ekf_config.initial_voltage_bias_std_v**2,
                    ]
                )
            )
        bias_hat_unclipped = 0.0 if reason == "voltage_bias_limit" else float(bias_pred)
        self.x = np.asarray(
            [self._clip_soc(soc_hat_unclipped), bias_hat_unclipped],
            dtype=float,
        )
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
            "soc_correction": soc_correction,
            "soc_hat_unclipped": soc_hat_unclipped,
            "bias_hat_unclipped": bias_hat_unclipped,
            "correction_disabled_reason": disabled_reason,
        }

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
        if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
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
