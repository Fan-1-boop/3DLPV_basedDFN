"""Time-domain validation of the LPV voltage model against PyBaMM DFN."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybamm

from p2d_soc.baseline import CURRENT_SIGN_CONVENTION
from p2d_soc.lpv import LPVVoltageModel, bilinear_interpolate, load_lpv_model


@dataclass(frozen=True)
class ProfileSignal:
    """Concrete time-domain current profile."""

    name: str
    description: str
    initial_soc: float
    time_s: np.ndarray
    c_rate: np.ndarray
    current_a: np.ndarray
    soc: np.ndarray
    segment_id: np.ndarray
    segment_kind: np.ndarray


def build_solver(name: str, config: dict[str, Any]) -> pybamm.BaseSolver:
    """Build a PyBaMM solver from stage 6 configuration."""

    if name == "casadi":
        solver_config = config["solver"]["casadi"]
        return pybamm.CasadiSolver(
            mode=str(solver_config["mode"]),
            rtol=float(solver_config["rtol"]),
            atol=float(solver_config["atol"]),
        )
    if name == "idaklu":
        solver_config = config["solver"]["idaklu"]
        return pybamm.IDAKLUSolver(
            rtol=float(solver_config["rtol"]),
            atol=float(solver_config["atol"]),
        )
    raise ValueError(f"Unsupported solver: {name}")


def build_profile_signal(
    *,
    name: str,
    profile_config: dict[str, Any],
    dt_s: float,
    nominal_capacity_ah: float,
    rest_c_rate_threshold: float,
) -> ProfileSignal:
    """Build an equally spaced current and SOC trajectory from segment config."""

    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    durations = [float(segment["duration_s"]) for segment in profile_config["segments"]]
    if any(duration <= 0.0 for duration in durations):
        raise ValueError(f"Profile {name} contains non-positive segment duration")
    total_duration = float(sum(durations))
    sample_count = int(round(total_duration / dt_s))
    if not np.isclose(sample_count * dt_s, total_duration, rtol=0.0, atol=1.0e-9):
        raise ValueError(f"Profile {name} duration is not an integer multiple of dt_s")
    time_s = np.linspace(0.0, total_duration, sample_count + 1)

    c_rate = np.empty_like(time_s)
    segment_id = np.empty(time_s.shape, dtype=int)
    segment_kind = np.empty(time_s.shape, dtype="<U8")
    cursor = 0
    for index, segment in enumerate(profile_config["segments"]):
        count = int(round(float(segment["duration_s"]) / dt_s))
        stop = cursor + count
        c_rate[cursor:stop] = float(segment["c_rate"])
        segment_id[cursor:stop] = index
        segment_kind[cursor:stop] = (
            "rest" if abs(float(segment["c_rate"])) <= rest_c_rate_threshold else "dynamic"
        )
        cursor = stop
    c_rate[-1] = float(profile_config["segments"][-1]["c_rate"])
    segment_id[-1] = len(profile_config["segments"]) - 1
    segment_kind[-1] = (
        "rest" if abs(c_rate[-1]) <= rest_c_rate_threshold else "dynamic"
    )
    current_a = c_rate * float(nominal_capacity_ah)
    soc = coulomb_count_soc(
        time_s=time_s,
        current_a=current_a,
        initial_soc=float(profile_config["initial_soc"]),
        nominal_capacity_ah=nominal_capacity_ah,
    )
    return ProfileSignal(
        name=name,
        description=str(profile_config["description"]),
        initial_soc=float(profile_config["initial_soc"]),
        time_s=time_s,
        c_rate=c_rate,
        current_a=current_a,
        soc=soc,
        segment_id=segment_id,
        segment_kind=segment_kind,
    )


def coulomb_count_soc(
    *,
    time_s: np.ndarray,
    current_a: np.ndarray,
    initial_soc: float,
    nominal_capacity_ah: float,
) -> np.ndarray:
    """Compute SOC by coulomb counting with positive current as discharge."""

    dt_s = np.diff(time_s)
    average_current_a = 0.5 * (current_a[:-1] + current_a[1:])
    discharged_ah = np.concatenate(([0.0], np.cumsum(average_current_a * dt_s / 3600.0)))
    return float(initial_soc) - discharged_ah / float(nominal_capacity_ah)


def solve_dfn_profile(
    *,
    signal: ProfileSignal,
    config: dict[str, Any],
    fidelity_name: str,
    solver_name: str,
) -> tuple[pybamm.Solution, dict[str, Any]]:
    """Solve high-fidelity DFN on the exact profile time grid."""

    parameter_values = pybamm.ParameterValues(str(config["parameter_set"]))
    parameter_values.update(
        {
            "Current function [A]": pybamm.Interpolant(
                signal.time_s,
                signal.current_a,
                pybamm.t,
            )
        },
        check_already_exists=False,
    )
    model = pybamm.lithium_ion.DFN(options=dict(config["model_options"]))
    solver = build_solver(solver_name, config)
    var_pts = {
        key: int(value)
        for key, value in config["fidelities"][fidelity_name]["var_pts"].items()
    }
    simulation = pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        var_pts=var_pts,
        solver=solver,
    )
    solution = simulation.solve(t_eval=signal.time_s, initial_soc=signal.initial_soc)
    termination = str(getattr(solution, "termination", ""))
    metadata = {
        "pybamm_version": pybamm.__version__,
        "model": "pybamm.lithium_ion.DFN",
        "parameter_set": config["parameter_set"],
        "model_options": dict(config["model_options"]),
        "fidelity": {
            "name": fidelity_name,
            "var_pts": var_pts,
        },
        "solver": {
            "name": solver_name,
            "class": type(solver).__name__,
            "rtol": float(getattr(solver, "rtol", np.nan)),
            "atol": float(getattr(solver, "atol", np.nan)),
        },
        "termination": termination,
        "voltage_limit_event_hit": "voltage" in termination.lower(),
        "timebase_aligned": bool(np.array_equal(solution.t, signal.time_s)),
    }
    return solution, metadata


def dfn_solution_to_voltage(
    solution: pybamm.Solution,
    expected_time_s: np.ndarray,
) -> np.ndarray:
    """Extract terminal voltage only if PyBaMM returned the exact expected time base."""

    if not np.array_equal(solution.t, expected_time_s):
        raise ValueError("DFN solution time vector does not exactly match t_eval")
    voltage = np.asarray(solution["Terminal voltage [V]"](expected_time_s), dtype=float).reshape(-1)
    if voltage.shape != expected_time_s.shape:
        raise ValueError("DFN voltage shape does not match t_eval")
    if not np.all(np.isfinite(voltage)):
        raise ValueError("DFN voltage contains NaN or Inf")
    return voltage


def run_lpv_profile(
    *,
    lpv_model: LPVVoltageModel,
    signal: ProfileSignal,
    scheduling_mode: str,
) -> dict[str, np.ndarray]:
    """Run LPV model on one profile with either instant-current or slow-bias scheduling."""

    if scheduling_mode not in {"instant_current", "slow_bias_current"}:
        raise ValueError(f"Unsupported scheduling_mode: {scheduling_mode}")

    if scheduling_mode == "slow_bias_current":
        default_outputs = _run_lpv_profile_default_step(lpv_model, signal)
        manual_outputs = _run_lpv_profile_manual(
            lpv_model=lpv_model,
            signal=signal,
            scheduling_mode=scheduling_mode,
        )
        consistency_keys = [
            "voltage_v",
            "baseline_voltage_v",
            "dynamic_voltage_v",
            "bias_current_slow_a",
            "delta_current_a",
            "actual_c_rate",
            "scheduled_c_rate",
            "clip_count",
        ]
        consistency_error = max(
            float(np.max(np.abs(default_outputs[key] - manual_outputs[key])))
            for key in consistency_keys
        )
        default_outputs["default_step_consistency_max_abs_v"] = np.full_like(
            signal.time_s,
            consistency_error,
            dtype=float,
        )
        default_outputs["default_step_consistency_passed"] = np.full(
            signal.time_s.shape,
            consistency_error <= 1.0e-10,
            dtype=bool,
        )
        return default_outputs

    return _run_lpv_profile_manual(
        lpv_model=lpv_model,
        signal=signal,
        scheduling_mode=scheduling_mode,
    )


def _run_lpv_profile_default_step(
    lpv_model: LPVVoltageModel,
    signal: ProfileSignal,
) -> dict[str, np.ndarray]:
    """Run the exported online LPV step interface."""

    lpv_model.reset(initial_bias_current_a=float(signal.current_a[0]))
    dt_s = float(signal.time_s[1] - signal.time_s[0])

    voltage = np.empty_like(signal.time_s, dtype=float)
    baseline_voltage = np.empty_like(signal.time_s, dtype=float)
    dynamic_voltage = np.empty_like(signal.time_s, dtype=float)
    bias_current = np.empty_like(signal.time_s, dtype=float)
    delta_current = np.empty_like(signal.time_s, dtype=float)
    actual_c_rate = np.empty_like(signal.time_s, dtype=float)
    scheduled_c_rate = np.empty_like(signal.time_s, dtype=float)
    clip_count = np.empty(signal.time_s.shape, dtype=int)

    for index, current in enumerate(signal.current_a):
        result = lpv_model.step(
            current_a=float(current),
            soc=float(signal.soc[index]),
            dt_s=dt_s,
        )
        voltage[index] = float(result["voltage_terminal_v"])
        baseline_voltage[index] = float(result["baseline_voltage_v"])
        dynamic_voltage[index] = float(result["dynamic_voltage_v"])
        bias_current[index] = float(result["bias_current_slow_a"])
        delta_current[index] = float(result["delta_current_a"])
        actual_c_rate[index] = float(result["actual_c_rate"])
        scheduled_c_rate[index] = float(result["scheduled_c_rate"])
        clip_count[index] = int(result["clip_count"])

    return {
        "voltage_v": voltage,
        "baseline_voltage_v": baseline_voltage,
        "dynamic_voltage_v": dynamic_voltage,
        "bias_current_slow_a": bias_current,
        "delta_current_a": delta_current,
        "actual_c_rate": actual_c_rate,
        "scheduled_c_rate": scheduled_c_rate,
        "clip_count": clip_count,
    }


def _run_lpv_profile_manual(
    *,
    lpv_model: LPVVoltageModel,
    signal: ProfileSignal,
    scheduling_mode: str,
) -> dict[str, np.ndarray]:
    """Run diagnostic LPV scheduling without calling the public step method."""

    lpv_model.reset(initial_bias_current_a=float(signal.current_a[0]))
    dt_s = float(signal.time_s[1] - signal.time_s[0])

    voltage = np.empty_like(signal.time_s, dtype=float)
    baseline_voltage = np.empty_like(signal.time_s, dtype=float)
    dynamic_voltage = np.empty_like(signal.time_s, dtype=float)
    bias_current = np.empty_like(signal.time_s, dtype=float)
    delta_current = np.empty_like(signal.time_s, dtype=float)
    actual_c_rate = np.empty_like(signal.time_s, dtype=float)
    scheduled_c_rate = np.empty_like(signal.time_s, dtype=float)
    clip_count = np.empty(signal.time_s.shape, dtype=int)

    for index, current in enumerate(signal.current_a):
        current = float(current)
        if index == 0:
            lpv_model.bias_current_slow_a = current
        else:
            tau = lpv_model.current_bias_filter_tau_s
            if tau <= 0.0:
                lpv_model.bias_current_slow_a = current
            else:
                alpha = dt_s / (tau + dt_s)
                lpv_model.bias_current_slow_a += alpha * (
                    current - lpv_model.bias_current_slow_a
                )

        bias_current[index] = lpv_model.bias_current_slow_a
        delta_current[index] = current - lpv_model.bias_current_slow_a
        actual_c_rate[index] = current / lpv_model.nominal_capacity_ah
        if scheduling_mode == "instant_current":
            scheduled_c_rate[index] = current / lpv_model.nominal_capacity_ah
        else:
            scheduled_c_rate[index] = bias_current[index] / lpv_model.nominal_capacity_ah

        weights = lpv_model.scheduling_weights(float(signal.soc[index]), float(scheduled_c_rate[index]))
        if weights["soc_clipped"] or weights["c_rate_clipped"]:
            lpv_model.clip_count += 1

        local_dynamic_voltage = (
            np.einsum("ijon,ijn->ij", lpv_model.c, lpv_model.state)
            + lpv_model.d[:, :, 0, 0] * delta_current[index]
        )
        dynamic_voltage[index] = float(bilinear_interpolate(local_dynamic_voltage, weights))
        baseline_voltage[index] = float(bilinear_interpolate(lpv_model.baseline_voltage, weights))
        voltage[index] = baseline_voltage[index] + dynamic_voltage[index]
        lpv_model.state = (
            np.einsum("ijmn,ijn->ijm", lpv_model.ad, lpv_model.state)
            + lpv_model.bd[:, :, :, 0] * delta_current[index]
        )
        clip_count[index] = int(lpv_model.clip_count)

    return {
        "voltage_v": voltage,
        "baseline_voltage_v": baseline_voltage,
        "dynamic_voltage_v": dynamic_voltage,
        "bias_current_slow_a": bias_current,
        "delta_current_a": delta_current,
        "actual_c_rate": actual_c_rate,
        "scheduled_c_rate": scheduled_c_rate,
        "clip_count": clip_count,
    }


def compute_error_metrics(
    *,
    reference_voltage_v: np.ndarray,
    predicted_voltage_v: np.ndarray,
    signal: ProfileSignal,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute profile-level error metrics for one LPV scheduling mode."""

    error = predicted_voltage_v - reference_voltage_v
    abs_error = np.abs(error)
    dynamic_mask = signal.segment_kind == "dynamic"
    rest_mask = signal.segment_kind == "rest"

    def rmse(values: np.ndarray) -> float | None:
        if values.size == 0:
            return None
        return float(np.sqrt(np.mean(values**2)))

    dynamic_rmse = rmse(error[dynamic_mask])
    rest_rmse = rmse(error[rest_mask])
    thresholds = config["metrics"]
    warning_flags = {
        "rmse_over_30mV": bool(rmse(error) > float(thresholds["rmse_warn_v"])),
        "max_abs_over_100mV": bool(np.max(abs_error) > float(thresholds["max_abs_warn_v"])),
        "dynamic_rmse_over_50mV": bool(
            dynamic_rmse is not None
            and dynamic_rmse > float(thresholds["dynamic_rmse_warn_v"])
        ),
    }
    return {
        "rmse_v": rmse(error),
        "max_abs_error_v": float(np.max(abs_error)),
        "mean_abs_error_v": float(np.mean(abs_error)),
        "bias_v": float(np.mean(error)),
        "dynamic_segment_rmse_v": dynamic_rmse,
        "rest_segment_rmse_v": rest_rmse,
        "warning_flags": warning_flags,
        "warning": bool(any(warning_flags.values())),
    }


def run_validation_profile(
    *,
    profile_name: str,
    config: dict[str, Any],
    repo_root: Path,
    fidelity_name: str,
    solver_name: str,
) -> dict[str, Any]:
    """Run one DFN/LPV time-domain validation profile and write outputs."""

    lpv_model = load_lpv_model(repo_root / config["input"]["lpv_model_dir"])
    dt_s = float(config["sampling"]["dt_s"])
    signal = build_profile_signal(
        name=profile_name,
        profile_config=config["profiles"][profile_name],
        dt_s=dt_s,
        nominal_capacity_ah=lpv_model.nominal_capacity_ah,
        rest_c_rate_threshold=float(config["metrics"]["rest_c_rate_threshold"]),
    )
    solution, dfn_metadata = solve_dfn_profile(
        signal=signal,
        config=config,
        fidelity_name=fidelity_name,
        solver_name=solver_name,
    )

    data_dir = repo_root / config["output"]["data_dir"]
    report_dir = repo_root / config["output"]["report_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{profile_name}_{fidelity_name}.csv"
    metadata_path = report_dir / f"{profile_name}_{fidelity_name}_metadata.json"
    figure_path = report_dir / f"{profile_name}_{fidelity_name}.png"

    if not dfn_metadata["timebase_aligned"]:
        metadata = {
            "success": False,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "profile": profile_name,
            "profile_description": signal.description,
            "fidelity": fidelity_name,
            "dfn": dfn_metadata,
            "reason": "DFN solution stopped before the requested t_eval grid; no interpolation was used.",
            "output_files": {
                "metadata_json": str(metadata_path.relative_to(repo_root)),
            },
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return summary_row(metadata)

    dfn_voltage = dfn_solution_to_voltage(solution, signal.time_s)
    lpv_outputs = {
        mode: run_lpv_profile(
            lpv_model=load_lpv_model(repo_root / config["input"]["lpv_model_dir"]),
            signal=signal,
            scheduling_mode=mode,
        )
        for mode in config["diagnostics"]["compare_scheduling_modes"]
    }
    mode_metrics = {
        mode: compute_error_metrics(
            reference_voltage_v=dfn_voltage,
            predicted_voltage_v=outputs["voltage_v"],
            signal=signal,
            config=config,
        )
        for mode, outputs in lpv_outputs.items()
    }
    for mode, outputs in lpv_outputs.items():
        mode_metrics[mode]["lpv_clip_count"] = int(outputs["clip_count"][-1])
        if "default_step_consistency_max_abs_v" in outputs:
            mode_metrics[mode]["default_step_consistency_max_abs_v"] = float(
                outputs["default_step_consistency_max_abs_v"][0]
            )
            mode_metrics[mode]["default_step_consistency_passed"] = bool(
                outputs["default_step_consistency_passed"][0]
            )
    recommendation = scheduling_recommendation(mode_metrics)
    frame = build_output_frame(signal, dfn_voltage, lpv_outputs, mode_metrics)
    frame.to_csv(csv_path, index=False)
    plot_profile(
        signal=signal,
        dfn_voltage=dfn_voltage,
        lpv_outputs=lpv_outputs,
        figure_path=figure_path,
    )

    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile_name,
        "profile_description": signal.description,
        "fidelity": fidelity_name,
        "initial_soc": signal.initial_soc,
        "soc_start": float(signal.soc[0]),
        "soc_end": float(signal.soc[-1]),
        "duration_s": float(signal.time_s[-1] - signal.time_s[0]),
        "dt_s": dt_s,
        "parameter_set": config["parameter_set"],
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "dfn": dfn_metadata,
        "lpv_model_dir": config["input"]["lpv_model_dir"],
        "metrics": mode_metrics,
        "diagnostic_recommendation": recommendation,
        "output_files": {
            "csv": str(csv_path.relative_to(repo_root)),
            "metadata_json": str(metadata_path.relative_to(repo_root)),
            "figure": str(figure_path.relative_to(repo_root)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_row(metadata)


def build_output_frame(
    signal: ProfileSignal,
    dfn_voltage: np.ndarray,
    lpv_outputs: dict[str, dict[str, np.ndarray]],
    mode_metrics: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Build a compact CSV output frame."""

    payload: dict[str, Any] = {
        "time_s": signal.time_s,
        "current_a": signal.current_a,
        "c_rate": signal.c_rate,
        "soc": signal.soc,
        "segment_id": signal.segment_id,
        "segment_kind": signal.segment_kind,
        "dfn_voltage_v": dfn_voltage,
    }
    for mode, outputs in lpv_outputs.items():
        payload[f"lpv_{mode}_voltage_v"] = outputs["voltage_v"]
        payload[f"lpv_{mode}_baseline_voltage_v"] = outputs["baseline_voltage_v"]
        payload[f"lpv_{mode}_dynamic_voltage_v"] = outputs["dynamic_voltage_v"]
        payload[f"lpv_{mode}_actual_c_rate"] = outputs["actual_c_rate"]
        payload[f"lpv_{mode}_scheduled_c_rate"] = outputs["scheduled_c_rate"]
        payload[f"lpv_{mode}_bias_current_slow_a"] = outputs["bias_current_slow_a"]
        payload[f"lpv_{mode}_delta_current_a"] = outputs["delta_current_a"]
        payload[f"lpv_{mode}_error_v"] = outputs["voltage_v"] - dfn_voltage
        payload[f"lpv_{mode}_clip_count"] = outputs["clip_count"]
        if "default_step_consistency_max_abs_v" in outputs:
            payload[f"lpv_{mode}_default_step_consistency_max_abs_v"] = outputs[
                "default_step_consistency_max_abs_v"
            ]
            payload[f"lpv_{mode}_default_step_consistency_passed"] = outputs[
                "default_step_consistency_passed"
            ]
        payload[f"lpv_{mode}_rmse_v"] = np.full_like(
            signal.time_s,
            float(mode_metrics[mode]["rmse_v"]),
            dtype=float,
        )
    return pd.DataFrame(payload)


def plot_profile(
    *,
    signal: ProfileSignal,
    dfn_voltage: np.ndarray,
    lpv_outputs: dict[str, dict[str, np.ndarray]],
    figure_path: Path,
) -> None:
    """Write a voltage/current/error comparison figure."""

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    time_min = signal.time_s / 60.0
    axes[0].plot(time_min, dfn_voltage, label="DFN", color="#1f77b4")
    colors = {"instant_current": "#d62728", "slow_bias_current": "#2ca02c"}
    for mode, outputs in lpv_outputs.items():
        axes[0].plot(
            time_min,
            outputs["voltage_v"],
            label=f"LPV {mode}",
            color=colors.get(mode),
            alpha=0.85,
        )
        axes[1].plot(
            time_min,
            outputs["voltage_v"] - dfn_voltage,
            label=f"{mode}",
            color=colors.get(mode),
            alpha=0.85,
        )
    axes[2].step(time_min, signal.c_rate, where="post", color="#111111")
    axes[0].set_ylabel("Voltage [V]")
    axes[1].set_ylabel("Error [V]")
    axes[2].set_ylabel("C-rate")
    axes[2].set_xlabel("Time [min]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[1].legend(loc="best")
    fig.suptitle(f"Stage 6 time-domain validation - {signal.name}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def scheduling_recommendation(mode_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Recommend whether the slow-bias scheduling diagnostic is beneficial."""

    instant = mode_metrics.get("instant_current")
    slow = mode_metrics.get("slow_bias_current")
    if instant is None or slow is None:
        return {"available": False}
    instant_rmse = float(instant["rmse_v"])
    slow_rmse = float(slow["rmse_v"])
    improvement = (instant_rmse - slow_rmse) / max(instant_rmse, 1.0e-12)
    return {
        "available": True,
        "preferred_mode": "slow_bias_current" if improvement > 0.05 else "instant_current",
        "rmse_improvement_fraction": float(improvement),
        "note": (
            "Slow-bias scheduling reduced RMSE by more than 5%; this is the "
            "default stage 5 online scheduling semantics."
            if improvement > 0.05
            else "Instant-current scheduling is not clearly worse under the 5% RMSE criterion."
        ),
    }


def summary_row(metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten profile metadata into summary rows."""

    base = {
        "profile": metadata["profile"],
        "success": bool(metadata["success"]),
        "fidelity": metadata.get("fidelity"),
        "voltage_limit_event_hit": bool(metadata.get("dfn", {}).get("voltage_limit_event_hit", False)),
        "timebase_aligned": bool(metadata.get("dfn", {}).get("timebase_aligned", False)),
        "soc_start": metadata.get("soc_start"),
        "soc_end": metadata.get("soc_end"),
        "diagnostic_preferred_mode": (
            metadata.get("diagnostic_recommendation", {}).get("preferred_mode")
        ),
        "metadata_json": metadata.get("output_files", {}).get("metadata_json"),
    }
    if not metadata["success"]:
        return {**base, "mode": None}
    rows = []
    for mode, metrics in metadata["metrics"].items():
        rows.append(
            {
                **base,
                "mode": mode,
                "rmse_v": metrics["rmse_v"],
                "max_abs_error_v": metrics["max_abs_error_v"],
                "mean_abs_error_v": metrics["mean_abs_error_v"],
                "bias_v": metrics["bias_v"],
                "dynamic_segment_rmse_v": metrics["dynamic_segment_rmse_v"],
                "rest_segment_rmse_v": metrics["rest_segment_rmse_v"],
                "warning": metrics["warning"],
                "lpv_clip_count": metrics["lpv_clip_count"],
                "default_step_consistency_max_abs_v": metrics.get(
                    "default_step_consistency_max_abs_v"
                ),
                "default_step_consistency_passed": metrics.get(
                    "default_step_consistency_passed"
                ),
            }
        )
    return rows


def write_summary_reports(
    *,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write stage 6 CSV and JSON summaries."""

    flattened = []
    for row in rows:
        if isinstance(row, list):
            flattened.extend(row)
        else:
            flattened.append(row)
    report_dir = repo_root / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    pd.DataFrame(flattened).to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": config,
                "row_count": len(flattened),
                "warning_count": int(sum(bool(row.get("warning", False)) for row in flattened)),
                "rows": flattened,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path
