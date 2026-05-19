"""High-fidelity DFN/P2D baseline model helpers.

This module deliberately contains only full-order PyBaMM baseline utilities.
Reduced-order and LPV logic will be added in later stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pybamm

# 定义电流符号约定
CURRENT_SIGN_CONVENTION = (
    "PyBaMM convention: positive current is discharge, negative current is charge."
)


# 定义一个类，用于存储高阶模型的数值精度设置
@dataclass(frozen=True)
class Fidelity:
    """Numerical fidelity settings for the full DFN/P2D model."""

    name: str
    var_pts: dict[str, int]
    solver_name: str
    rtol: float
    atol: float

# 构建参数值对象
def build_parameter_values(parameter_set: str = "Chen2020") -> pybamm.ParameterValues:
    """Return PyBaMM parameter values for the selected parameter set."""

    return pybamm.ParameterValues(parameter_set)

# 构建模型对象
def build_model(options: dict[str, Any] | None = None) -> pybamm.BaseModel:
    """Build the full-order DFN/P2D model."""

    # 默认设置为等温模型
    model_options = {"thermal": "isothermal"}
    if options:
        model_options.update(options)
    return pybamm.lithium_ion.DFN(options=model_options)

# 构建求解器对象
def build_solver(fidelity: Fidelity) -> pybamm.BaseSolver:
    """Build the solver used for high-fidelity baseline simulations."""

    if fidelity.solver_name != "IDAKLUSolver":
        raise ValueError(f"Unsupported solver: {fidelity.solver_name}")
    return pybamm.IDAKLUSolver(rtol=fidelity.rtol, atol=fidelity.atol)

# 工况定义
def build_experiment(steps: list[str], period: str) -> pybamm.Experiment:
    """Build a PyBaMM experiment from configured operating steps."""

    return pybamm.Experiment(steps, period=period)

# 构建模拟对象
def build_simulation(
    *,
    parameter_set: str,
    model_options: dict[str, Any],
    fidelity: Fidelity,
    experiment_steps: list[str],
    output_period: str,
) -> pybamm.Simulation:
    """Build a full-order DFN/P2D PyBaMM simulation."""

    model = build_model(model_options)
    parameter_values = build_parameter_values(parameter_set)
    solver = build_solver(fidelity)
    experiment = build_experiment(experiment_steps, period=output_period)
    return pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        experiment=experiment,
        var_pts=fidelity.var_pts,
        solver=solver,
    )


# 从配置文件中解析高阶模型配置
def fidelity_from_config(name: str, config: dict[str, Any]) -> Fidelity:
    """Parse a fidelity entry from the stage 1 YAML configuration."""

    try:
        entry = config["fidelities"][name]
        solver = entry["solver"]
    except KeyError as exc:
        raise KeyError(f"Missing fidelity configuration for {name!r}") from exc

    return Fidelity(
        name=name,
        var_pts={key: int(value) for key, value in entry["var_pts"].items()},
        solver_name=str(solver["name"]),
        rtol=float(solver["rtol"]),
        atol=float(solver["atol"]),
    )


# 返回电池的额定容量
def nominal_capacity_ah(parameter_values: pybamm.ParameterValues) -> float:
    """Return nominal cell capacity in ampere-hours."""

    return float(parameter_values["Nominal cell capacity [A.h]"])


# 返回电池的电压限制
def voltage_limits(parameter_values: pybamm.ParameterValues) -> tuple[float, float]:
    """Return lower and upper voltage cutoffs in volts."""

    return (
        float(parameter_values["Lower voltage cut-off [V]"]),
        float(parameter_values["Upper voltage cut-off [V]"]),
    )


# 它负责把PyBaMM内部结果转成时域数据
def solution_to_timeseries(
    solution: pybamm.Solution,
    *,
    initial_soc: float,
    nominal_capacity: float,
) -> dict[str, np.ndarray]:
    """Convert a PyBaMM solution to core baseline output arrays."""

    time_s = np.asarray(solution.t, dtype=float)
    current_a = np.asarray(solution["Current [A]"](time_s), dtype=float)
    voltage_v = np.asarray(solution["Terminal voltage [V]"](time_s), dtype=float)
    discharge_capacity_ah = np.asarray(
        solution["Discharge capacity [A.h]"](time_s),
        dtype=float,
    )

    dt_s = np.diff(time_s)
    average_current_a = 0.5 * (current_a[:-1] + current_a[1:])
    discharged_ah = np.concatenate(
        ([0.0], np.cumsum(average_current_a * dt_s / 3600.0))
    )
    soc = initial_soc - discharged_ah / nominal_capacity

    return {
        "time_s": time_s,
        "time_h": time_s / 3600.0,
        "current_a": current_a,
        "voltage_v": voltage_v,
        "discharge_capacity_ah": discharge_capacity_ah,
        "soc_coulomb_counted": soc,
    }


# 验证时间序列数据
def validate_timeseries(
    series: dict[str, np.ndarray],
    *,
    protocol: str,
    lower_voltage_v: float,
    upper_voltage_v: float,
) -> dict[str, Any]:
    """Validate the generated baseline data and return compact metrics."""

    time_s = series["time_s"]
    current_a = series["current_a"]
    voltage_v = series["voltage_v"]
    soc = series["soc_coulomb_counted"]

    if time_s.size < 2:
        raise ValueError("Simulation produced fewer than two time samples")
    if not np.all(np.diff(time_s) >= 0.0):
        raise ValueError("Simulation time is not monotonic")
    if np.isnan(voltage_v).any():
        raise ValueError("Voltage output contains NaN")
    if np.isnan(soc).any():
        raise ValueError("SOC output contains NaN")
    if voltage_v.min() < lower_voltage_v - 0.25:
        raise ValueError("Voltage dropped below the lower cutoff tolerance")
    if voltage_v.max() > upper_voltage_v + 0.25:
        raise ValueError("Voltage exceeded the upper cutoff tolerance")

    metrics: dict[str, Any] = {
        "sample_count": int(time_s.size),
        "duration_s": float(time_s[-1] - time_s[0]),
        "voltage_min_v": float(voltage_v.min()),
        "voltage_max_v": float(voltage_v.max()),
        "soc_start": float(soc[0]),
        "soc_end": float(soc[-1]),
        "current_min_a": float(current_a.min()),
        "current_max_a": float(current_a.max()),
    }

    if protocol == "cc":
        soc_diff = np.diff(soc)
        if np.any(soc_diff > 1.0e-8):
            raise ValueError("CC discharge SOC is not monotonic non-increasing")
        metrics["soc_monotonic_discharge"] = True

    if protocol == "pulse":
        discharge_mask = current_a > 1.0e-9
        charge_mask = current_a < -1.0e-9
        if not discharge_mask.any():
            raise ValueError("Pulse protocol did not contain a discharge segment")
        if not charge_mask.any():
            raise ValueError("Pulse protocol did not contain a charge segment")
        discharge_indices = np.where(discharge_mask)[0]
        charge_indices = np.where(charge_mask)[0]
        discharge_delta = soc[discharge_indices[-1]] - soc[discharge_indices[0]]
        charge_delta = soc[charge_indices[-1]] - soc[charge_indices[0]]
        if discharge_delta >= 0.0:
            raise ValueError("SOC did not decrease during the discharge pulse")
        if charge_delta <= 0.0:
            raise ValueError("SOC did not increase during the charge pulse")
        metrics["soc_discharge_pulse_delta"] = float(discharge_delta)
        metrics["soc_charge_pulse_delta"] = float(charge_delta)

    return metrics


# 确保父目录存在
def ensure_parent(path: Path) -> None:
    """Create a path parent directory if needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
