"""Numerical frequency-response extraction for DFN/P2D work points."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pybamm

from p2d_soc.baseline import CURRENT_SIGN_CONVENTION


@dataclass(frozen=True)
class FrequencyPlan:
    """Concrete FFT-compatible frequency and sampling plan."""

    requested_f_min_hz: float
    effective_f_min_hz: float
    f_max_hz: float
    frequency_hz: np.ndarray
    bin_indices: np.ndarray
    t_eval_s: np.ndarray
    fft_sample_count: int
    dt_s: float
    sample_rate_hz: float
    duration_s: float
    drift_guard_applied: bool
    duration_guard_applied: bool


def workpoint_dir_name(soc: float, c_rate: float) -> tuple[str, str]:
    """Return stable directory names for a SOC/C-rate work point."""

    return f"soc_{_float_token(soc, 2)}", f"crate_{_signed_float_token(c_rate, 1)}"


def build_solver(name: str, config: dict[str, Any]) -> pybamm.BaseSolver:
    """Build a PyBaMM solver from stage 3 configuration."""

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


def build_frequency_plan(
    *,
    c_rate: float,
    profile: dict[str, Any],
) -> FrequencyPlan:
    """Create a frequency grid whose target frequencies lie on FFT bins."""

    abs_c_rate = abs(float(c_rate))
    requested_f_min = _lookup_f_min(abs_c_rate, profile["f_min_by_abs_c_rate_hz"])
    cycles_at_f_min = int(profile["cycles_at_f_min"])
    if cycles_at_f_min < 1:
        raise ValueError("cycles_at_f_min must be at least 1")

    max_soc_drift = float(profile["max_soc_drift"])
    effective_f_min = requested_f_min
    drift_guard_applied = False
    duration_guard_applied = False
    if abs_c_rate > 0:
        max_duration_s = max_soc_drift * 3600.0 / abs_c_rate
        guard_f_min = cycles_at_f_min / max_duration_s
        if guard_f_min > effective_f_min:
            effective_f_min = guard_f_min
            drift_guard_applied = True

    max_response_duration_s = profile.get("max_response_duration_s")
    if max_response_duration_s is not None:
        max_response_duration_s = float(max_response_duration_s)
        if max_response_duration_s <= 0.0:
            raise ValueError("max_response_duration_s must be positive")
        guard_f_min = cycles_at_f_min / max_response_duration_s
        if guard_f_min > effective_f_min:
            effective_f_min = guard_f_min
            duration_guard_applied = True

    f_max_hz = float(profile["f_max_hz"])
    if f_max_hz < effective_f_min:
        f_max_hz = effective_f_min

    duration_s = cycles_at_f_min / effective_f_min
    requested_sample_rate = max(
        float(profile["min_sample_rate_hz"]),
        float(profile["samples_per_highest_frequency"]) * f_max_hz,
    )
    fft_sample_count = int(np.ceil(duration_s * requested_sample_rate))
    fft_sample_count = max(fft_sample_count, 8)

    # Add the endpoint for PyBaMM output and pointwise subtraction. The duplicate
    # endpoint is dropped only when computing the FFT.
    t_eval_s = np.linspace(0.0, duration_s, fft_sample_count + 1)
    dt_s = float(t_eval_s[1] - t_eval_s[0])
    sample_rate_hz = 1.0 / dt_s

    min_bin = max(1, int(np.ceil(effective_f_min * duration_s - 1.0e-12)))
    max_bin = int(np.floor(f_max_hz * duration_s + 1.0e-12))
    max_bin = max(max_bin, min_bin)
    nyquist_bin = fft_sample_count // 2
    if max_bin >= nyquist_bin:
        max_bin = nyquist_bin - 1
    if max_bin < min_bin:
        raise ValueError(
            "Frequency plan has no usable FFT bins. Increase sample rate or f_max."
        )

    num_frequencies = int(profile["num_frequencies"])
    raw_bins = np.geomspace(min_bin, max_bin, num=max(1, num_frequencies))
    bin_indices = np.unique(np.rint(raw_bins).astype(int))
    bin_indices = bin_indices[
        (bin_indices >= min_bin) & (bin_indices <= max_bin)
    ]
    frequency_hz = bin_indices / duration_s

    return FrequencyPlan(
        requested_f_min_hz=float(requested_f_min),
        effective_f_min_hz=float(effective_f_min),
        f_max_hz=float(f_max_hz),
        frequency_hz=frequency_hz.astype(float),
        bin_indices=bin_indices.astype(int),
        t_eval_s=t_eval_s.astype(float),
        fft_sample_count=int(fft_sample_count),
        dt_s=float(dt_s),
        sample_rate_hz=float(sample_rate_hz),
        duration_s=float(duration_s),
        drift_guard_applied=drift_guard_applied,
        duration_guard_applied=duration_guard_applied,
    )


def run_frequency_response_workpoint(
    *,
    config: dict[str, Any],
    soc: float,
    c_rate: float,
    fidelity_name: str,
    frequency_profile_name: str,
    solver_name: str,
    repo_root: Path,
    run_lockin: bool,
) -> dict[str, Any]:
    """Run one SOC/C-rate numerical frequency-response experiment."""

    parameter_set = str(config["parameter_set"])
    parameter_values = pybamm.ParameterValues(parameter_set)
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    bias_current_a = float(c_rate) * nominal_capacity_ah

    frequency_profile = config["frequency_profiles"][frequency_profile_name]
    frequency_plan = build_frequency_plan(c_rate=c_rate, profile=frequency_profile)
    warmup_duration_s = response_warmup_duration_s(
        config,
        frequency_profile,
        frequency_plan,
    )
    response_t = response_timebase(frequency_plan, warmup_duration_s)
    analysis_slice, analysis_time_s = analysis_window(
        response_t,
        frequency_plan,
        warmup_duration_s,
    )
    ac_amplitude_a = (
        float(frequency_profile["ac_amplitude_fraction_of_1c"])
        * nominal_capacity_ah
    )

    prebias_duration_s = float(config["workpoint"]["prebias_duration_s"])
    initial_soc = initial_soc_for_alignment(
        config=config,
        soc=float(soc),
        c_rate=float(c_rate),
        prebias_duration_s=prebias_duration_s,
        warmup_duration_s=warmup_duration_s,
        analysis_duration_s=frequency_plan.duration_s,
    )
    if not 0.0 <= initial_soc <= 1.0:
        raise ValueError(
            f"Prebias initial SOC {initial_soc:.6f} is outside [0, 1]"
        )
    baseline_sample_index = baseline_sample_index_for_alignment(
        config=config,
        frequency_plan=frequency_plan,
    )
    baseline_sample_time_s = float(
        response_t[analysis_slice.start + baseline_sample_index]
    )

    model_dir, data_dir = _workpoint_output_dirs(
        config=config,
        repo_root=repo_root,
        soc=soc,
        c_rate=c_rate,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    solver = build_solver(solver_name, config)
    var_pts = {
        key: int(value)
        for key, value in config["fidelities"][fidelity_name]["var_pts"].items()
    }
    model_options = _model_options_with_stage_temperature(config)
    disable_voltage_events = bool(
        config.get("events", {}).get(
            "disable_voltage_cutoff_events_for_identification",
            False,
        )
    )

    prebias_solution = _solve_prebias(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        initial_soc=initial_soc,
        duration_s=prebias_duration_s,
        output_dt_s=float(config["workpoint"]["prebias_output_dt_s"]),
        current_a=bias_current_a,
        disable_voltage_events=disable_voltage_events,
    )

    dc_current = np.full_like(response_t, bias_current_a, dtype=float)
    delta_current = multisine_current(
        response_t,
        frequency_plan.frequency_hz,
        amplitude_a=ac_amplitude_a,
    )
    ac_current = dc_current + delta_current

    dc_solution = _solve_response_from_prebias(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        initial_soc=initial_soc,
        prebias_solution=prebias_solution,
        t_eval_s=response_t,
        current_a=dc_current,
        disable_voltage_events=disable_voltage_events,
    )
    ac_solution = _solve_response_from_prebias(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        initial_soc=initial_soc,
        prebias_solution=prebias_solution,
        t_eval_s=response_t,
        current_a=ac_current,
        disable_voltage_events=disable_voltage_events,
    )

    assert_aligned_timebase(dc_solution.t, ac_solution.t, response_t)
    position_values = position_samples_m(parameter_values)
    output_specs = expand_output_specs(config["outputs"], position_values)
    dc_outputs = extract_outputs(dc_solution, output_specs, response_t)
    ac_outputs = extract_outputs(ac_solution, output_specs, response_t)

    response_data = compute_frequency_response(
        time_s=analysis_time_s,
        delta_current_a=delta_current[analysis_slice],
        dc_outputs=slice_output_values(dc_outputs, analysis_slice),
        ac_outputs=slice_output_values(ac_outputs, analysis_slice),
        frequency_plan=frequency_plan,
        input_fft_min_fraction=float(frequency_profile["input_fft_min_fraction"]),
        baseline_sample_index=baseline_sample_index,
        baseline_sample_time_s=baseline_sample_time_s,
    )

    lockin_summary = None
    if run_lockin:
        lockin_summary = run_lockin_validation(
            config=config,
            soc=soc,
            c_rate=c_rate,
            fidelity_name=fidelity_name,
            frequency_profile_name=frequency_profile_name,
            solver_name=solver_name,
            repo_root=repo_root,
            frequency_plan=frequency_plan,
            warmup_duration_s=warmup_duration_s,
            reference_responses=response_data["responses"],
        )

    metadata = build_metadata(
        config=config,
        soc=soc,
        c_rate=c_rate,
        initial_soc=initial_soc,
        nominal_capacity_ah=nominal_capacity_ah,
        bias_current_a=bias_current_a,
        ac_amplitude_a=ac_amplitude_a,
        fidelity_name=fidelity_name,
        solver_name=solver_name,
        solver=solver,
        var_pts=var_pts,
        frequency_profile_name=frequency_profile_name,
        frequency_plan=frequency_plan,
        warmup_duration_s=warmup_duration_s,
        baseline_sample_index=baseline_sample_index,
        baseline_sample_time_s=baseline_sample_time_s,
        response_t=response_t,
        output_specs=output_specs,
        response_data=response_data,
        lockin_summary=lockin_summary,
        model_dir=model_dir,
        data_dir=data_dir,
        repo_root=repo_root,
        pybamm_start_strategy=(
            "Built response simulations call "
            "built_model.set_initial_conditions_from(prebias_solution.last_state)."
        ),
        voltage_events_disabled=disable_voltage_events,
    )

    write_workpoint_outputs(
        model_dir=model_dir,
        data_dir=data_dir,
        metadata=metadata,
        response_data=response_data,
        response_t=response_t,
        dc_current=dc_current,
        ac_current=ac_current,
        dc_outputs=dc_outputs,
        ac_outputs=ac_outputs,
    )

    return metadata


def write_failure_metadata(
    *,
    config: dict[str, Any],
    repo_root: Path,
    soc: float,
    c_rate: float,
    error: BaseException,
    fidelity_name: str,
    frequency_profile_name: str,
    solver_name: str,
) -> Path:
    """Write a compact failure record for a work point."""

    model_dir, _ = _workpoint_output_dirs(
        config=config,
        repo_root=repo_root,
        soc=soc,
        c_rate=c_rate,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = model_dir / "metadata.json"
    metadata = {
        "success": False,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "soc": float(soc),
        "c_rate": float(c_rate),
        "fidelity": fidelity_name,
        "frequency_profile": frequency_profile_name,
        "solver": solver_name,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "recommended_action": (
            "Raise f_min, reduce AC amplitude, lower C-rate, or use smoke fidelity "
            "to isolate numerical failures."
        ),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata_path


def multisine_current(
    time_s: np.ndarray,
    frequency_hz: np.ndarray,
    *,
    amplitude_a: float,
) -> np.ndarray:
    """Build a periodic multisine perturbation with zero start/end value."""

    signal = np.zeros_like(time_s, dtype=float)
    for frequency in frequency_hz:
        signal += np.sin(2.0 * np.pi * float(frequency) * time_s)
    peak = float(np.max(np.abs(signal)))
    if peak <= 0.0:
        raise ValueError("Multisine signal is identically zero")
    return amplitude_a * signal / peak


def response_warmup_duration_s(
    config: dict[str, Any],
    frequency_profile: dict[str, Any],
    frequency_plan: FrequencyPlan,
) -> float:
    """Return optional response warmup duration before the FFT analysis window."""

    workpoint = config.get("workpoint", {})
    if "response_warmup_duration_s" in workpoint:
        warmup_duration_s = float(workpoint["response_warmup_duration_s"])
    elif "response_warmup_duration_s" in frequency_profile:
        warmup_duration_s = float(frequency_profile["response_warmup_duration_s"])
    else:
        cycles = workpoint.get(
            "response_warmup_cycles_at_f_min",
            frequency_profile.get("response_warmup_cycles_at_f_min", 0.0),
        )
        warmup_duration_s = float(cycles) / float(frequency_plan.effective_f_min_hz)
    if warmup_duration_s < 0.0:
        raise ValueError(
            "response_warmup_duration_s or response_warmup_cycles_at_f_min "
            "must be non-negative"
        )
    return warmup_duration_s


def response_timebase(
    frequency_plan: FrequencyPlan,
    warmup_duration_s: float,
) -> np.ndarray:
    """Return response timebase including optional warmup before analysis."""

    warmup = float(warmup_duration_s)
    if warmup == 0.0:
        return frequency_plan.t_eval_s
    dt = float(frequency_plan.dt_s)
    warmup_samples = int(round(warmup / dt))
    if not np.isclose(warmup_samples * dt, warmup, rtol=0.0, atol=1.0e-12):
        raise ValueError(
            "response_warmup_duration_s must be an integer multiple of the response dt"
        )
    total_samples = warmup_samples + int(frequency_plan.fft_sample_count)
    return np.linspace(0.0, total_samples * dt, total_samples + 1)


def analysis_window(
    response_t: np.ndarray,
    frequency_plan: FrequencyPlan,
    warmup_duration_s: float,
) -> tuple[slice, np.ndarray]:
    """Return the sample slice and local time vector used for FFT analysis."""

    dt = float(frequency_plan.dt_s)
    start = int(round(float(warmup_duration_s) / dt))
    stop = start + int(frequency_plan.fft_sample_count) + 1
    if stop > response_t.size:
        raise ValueError("Response timebase is too short for configured warmup")
    local_time = response_t[start:stop] - response_t[start]
    if not np.allclose(local_time, frequency_plan.t_eval_s, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("Analysis window does not match the frequency plan timebase")
    return slice(start, stop), local_time


def soc_alignment_anchor(config: dict[str, Any]) -> str:
    """Return the SOC anchor used to map a drifting response to a grid point."""

    workpoint = config.get("workpoint", {})
    anchor = workpoint.get("soc_alignment_anchor")
    if anchor is None:
        if bool(workpoint.get("target_soc_at_response_start", True)):
            return "response_start"
        return "initial"
    anchor = str(anchor)
    allowed = {
        "initial",
        "response_start",
        "analysis_start",
        "analysis_center",
        "analysis_end",
    }
    if anchor not in allowed:
        raise ValueError(
            f"Unsupported soc_alignment_anchor={anchor!r}; "
            f"expected one of {sorted(allowed)}"
        )
    return anchor


def response_time_offset_for_soc_anchor(
    *,
    anchor: str,
    prebias_duration_s: float,
    warmup_duration_s: float,
    analysis_duration_s: float,
) -> float:
    """Return the response-time offset whose SOC should match the grid SOC."""

    if anchor == "initial":
        return -float(prebias_duration_s)
    if anchor == "response_start":
        return 0.0
    if anchor == "analysis_start":
        return float(warmup_duration_s)
    if anchor == "analysis_center":
        return float(warmup_duration_s) + 0.5 * float(analysis_duration_s)
    if anchor == "analysis_end":
        return float(warmup_duration_s) + float(analysis_duration_s)
    raise ValueError(f"Unsupported SOC alignment anchor: {anchor!r}")


def initial_soc_for_alignment(
    *,
    config: dict[str, Any],
    soc: float,
    c_rate: float,
    prebias_duration_s: float,
    warmup_duration_s: float,
    analysis_duration_s: float,
) -> float:
    """Return initial SOC that makes the selected response anchor equal grid SOC."""

    anchor = soc_alignment_anchor(config)
    response_offset_s = response_time_offset_for_soc_anchor(
        anchor=anchor,
        prebias_duration_s=prebias_duration_s,
        warmup_duration_s=warmup_duration_s,
        analysis_duration_s=analysis_duration_s,
    )
    return float(soc) + float(c_rate) * (
        float(prebias_duration_s) + response_offset_s
    ) / 3600.0


def soc_estimates_for_response(
    *,
    initial_soc: float,
    c_rate: float,
    prebias_duration_s: float,
    warmup_duration_s: float,
    analysis_duration_s: float,
) -> dict[str, float]:
    """Estimate SOC at response and FFT window landmarks from C-rate drift."""

    def at_response_time(response_time_s: float) -> float:
        return float(initial_soc) - float(c_rate) * (
            float(prebias_duration_s) + float(response_time_s)
        ) / 3600.0

    warmup = float(warmup_duration_s)
    duration = float(analysis_duration_s)
    return {
        "response_start_soc_estimate": at_response_time(0.0),
        "analysis_start_soc_estimate": at_response_time(warmup),
        "analysis_center_soc_estimate": at_response_time(warmup + 0.5 * duration),
        "analysis_end_soc_estimate": at_response_time(warmup + duration),
    }


def baseline_sample_index_for_alignment(
    *,
    config: dict[str, Any],
    frequency_plan: FrequencyPlan,
) -> int:
    """Return the analysis-window sample index used for baseline outputs."""

    anchor = soc_alignment_anchor(config)
    if anchor == "analysis_center":
        return int(round(0.5 * int(frequency_plan.fft_sample_count)))
    if anchor == "analysis_end":
        return int(frequency_plan.fft_sample_count)
    return 0


def slice_output_values(
    outputs: dict[str, dict[str, Any]],
    window: slice,
) -> dict[str, dict[str, Any]]:
    """Return shallow output records with values sliced to the analysis window."""

    sliced = {}
    for name, entry in outputs.items():
        copied = dict(entry)
        copied["values"] = entry["values"][window]
        sliced[name] = copied
    return sliced


def assert_aligned_timebase(
    dc_time_s: np.ndarray,
    ac_time_s: np.ndarray,
    expected_time_s: np.ndarray,
) -> None:
    """Require exactly matching, equally spaced solver output times."""

    if not np.array_equal(dc_time_s, ac_time_s):
        raise ValueError("DC and AC solution time vectors are not exactly equal")
    if not np.array_equal(dc_time_s, expected_time_s):
        raise ValueError("Solver output time vector does not match t_eval exactly")
    dt = np.diff(expected_time_s)
    if dt.size and not np.allclose(dt, np.median(dt), rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("t_eval is not equally spaced")


def position_samples_m(parameter_values: pybamm.ParameterValues) -> dict[str, float]:
    """Return global x positions used for spatial output sampling."""

    l_n = float(parameter_values["Negative electrode thickness [m]"])
    l_s = float(parameter_values["Separator thickness [m]"])
    l_p = float(parameter_values["Positive electrode thickness [m]"])
    return {
        "x0": 0.0,
        "xLn": l_n,
        "xSepMid": l_n + 0.5 * l_s,
        "xLp": l_n + l_s,
        "xL": l_n + l_s + l_p,
    }


def expand_output_specs(
    output_config: dict[str, Any],
    positions_m: dict[str, float],
) -> list[dict[str, Any]]:
    """Expand configured scalar and position-sampled outputs."""

    specs: list[dict[str, Any]] = []
    for entry in output_config.get("scalar", []):
        specs.append(
            {
                "name": str(entry["name"]),
                "variable": str(entry["variable"]),
                "kind": "scalar",
                "position_name": None,
                "requested_position_m": None,
            }
        )
    for entry in output_config.get("position_sampled", []):
        for position_name in entry["positions"]:
            specs.append(
                {
                    "name": f"{entry['name']}_{position_name}",
                    "variable": str(entry["variable"]),
                    "kind": "position_sampled",
                    "position_name": str(position_name),
                    "requested_position_m": float(positions_m[str(position_name)]),
                }
            )
    return specs


def extract_outputs(
    solution: pybamm.Solution,
    output_specs: list[dict[str, Any]],
    time_s: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Extract configured output time series from a PyBaMM solution."""

    outputs: dict[str, dict[str, Any]] = {}
    for spec in output_specs:
        variable_name = spec["variable"]
        processed = solution[variable_name]
        if spec["kind"] == "scalar":
            values = np.asarray(processed(time_s), dtype=float).reshape(-1)
            actual_position = None
        else:
            entries = np.asarray(processed.entries, dtype=float)
            nodes = np.asarray(processed.mesh.nodes, dtype=float)
            if entries.ndim != 2 or entries.shape[-1] != time_s.size:
                raise ValueError(
                    f"Variable {variable_name!r} is not a 1D spatial time series"
                )
            index = int(np.argmin(np.abs(nodes - spec["requested_position_m"])))
            values = entries[index, :].reshape(-1)
            actual_position = float(nodes[index])

        if values.shape != time_s.shape:
            raise ValueError(
                f"Output {spec['name']} has shape {values.shape}, expected {time_s.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Output {spec['name']} contains NaN or Inf")

        outputs[spec["name"]] = {
            "values": values,
            "spec": dict(spec),
            "actual_position_m": actual_position,
        }
    return outputs


def compute_frequency_response(
    *,
    time_s: np.ndarray,
    delta_current_a: np.ndarray,
    dc_outputs: dict[str, dict[str, Any]],
    ac_outputs: dict[str, dict[str, Any]],
    frequency_plan: FrequencyPlan,
    input_fft_min_fraction: float,
    baseline_sample_index: int = 0,
    baseline_sample_time_s: float = 0.0,
) -> dict[str, Any]:
    """Compute output/input frequency-response data at target FFT bins."""

    fft_slice = slice(0, frequency_plan.fft_sample_count)
    input_fft_full = np.fft.rfft(delta_current_a[fft_slice])
    input_fft = input_fft_full[frequency_plan.bin_indices]
    max_input_fft = float(np.max(np.abs(input_fft_full)))
    if np.any(np.abs(input_fft) < input_fft_min_fraction * max_input_fft):
        raise ValueError("Input FFT is too small at one or more target frequencies")

    responses: dict[str, np.ndarray] = {}
    baseline_values: dict[str, float] = {}
    delta_rms: dict[str, float] = {}
    baseline_index = int(baseline_sample_index)
    if baseline_index < 0 or baseline_index > int(frequency_plan.fft_sample_count):
        raise ValueError("baseline_sample_index is outside the analysis window")
    for name, dc_entry in dc_outputs.items():
        delta = ac_outputs[name]["values"] - dc_entry["values"]
        output_fft = np.fft.rfft(delta[fft_slice])
        response = output_fft[frequency_plan.bin_indices] / input_fft
        if not np.all(np.isfinite(response)):
            raise ValueError(f"Frequency response for {name} contains NaN or Inf")
        responses[name] = response
        baseline_values[name] = float(dc_entry["values"][baseline_index])
        delta_rms[name] = float(np.sqrt(np.mean(delta[fft_slice] ** 2)))

    return {
        "frequency_hz": frequency_plan.frequency_hz,
        "omega_rad_s": 2.0 * np.pi * frequency_plan.frequency_hz,
        "bin_indices": frequency_plan.bin_indices,
        "input_fft": input_fft,
        "responses": responses,
        "baseline_values": baseline_values,
        "baseline_sample_index": baseline_index,
        "baseline_sample_time_s": float(baseline_sample_time_s),
        "delta_rms": delta_rms,
        "time_s": time_s,
        "delta_current_a": delta_current_a,
    }


def run_lockin_validation(
    *,
    config: dict[str, Any],
    soc: float,
    c_rate: float,
    fidelity_name: str,
    frequency_profile_name: str,
    solver_name: str,
    repo_root: Path,
    frequency_plan: FrequencyPlan,
    warmup_duration_s: float,
    reference_responses: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run single-frequency lock-in validation for configured sample points."""

    lockin_config = config["lockin_validation"]
    selected = _float_in(soc, lockin_config["sample_soc_points"]) and _float_in(
        c_rate, lockin_config["sample_c_rates"]
    )
    base_summary = {
        "enabled": bool(lockin_config.get("enabled", True)),
        "selected_for_lockin": bool(selected),
        "amplitude_error_threshold": float(
            lockin_config["amplitude_error_threshold"]
        ),
    }
    if not selected or not base_summary["enabled"]:
        return {
            **base_summary,
            "status": "not_selected",
            "checks": [],
            "passed": None,
        }

    parameter_set = str(config["parameter_set"])
    parameter_values = pybamm.ParameterValues(parameter_set)
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    bias_current_a = float(c_rate) * nominal_capacity_ah
    profile = config["frequency_profiles"][frequency_profile_name]
    ac_amplitude_a = (
        float(profile["ac_amplitude_fraction_of_1c"]) * nominal_capacity_ah
    )
    prebias_duration_s = float(config["workpoint"]["prebias_duration_s"])
    initial_soc = initial_soc_for_alignment(
        config=config,
        soc=float(soc),
        c_rate=float(c_rate),
        prebias_duration_s=prebias_duration_s,
        warmup_duration_s=warmup_duration_s,
        analysis_duration_s=frequency_plan.duration_s,
    )

    solver = build_solver(solver_name, config)
    var_pts = {
        key: int(value)
        for key, value in config["fidelities"][fidelity_name]["var_pts"].items()
    }
    model_options = _model_options_with_stage_temperature(config)
    disable_voltage_events = bool(
        config.get("events", {}).get(
            "disable_voltage_cutoff_events_for_identification",
            False,
        )
    )
    prebias_solution = _solve_prebias(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        initial_soc=initial_soc,
        duration_s=prebias_duration_s,
        output_dt_s=float(config["workpoint"]["prebias_output_dt_s"]),
        current_a=bias_current_a,
        disable_voltage_events=disable_voltage_events,
    )

    position_values = position_samples_m(parameter_values)
    output_specs = expand_output_specs(config["outputs"], position_values)
    outputs_to_check = [str(name) for name in lockin_config["outputs_to_check"]]
    output_specs = [spec for spec in output_specs if spec["name"] in outputs_to_check]
    missing = sorted(set(outputs_to_check) - {spec["name"] for spec in output_specs})
    if missing:
        raise ValueError(f"Unknown lock-in output(s): {missing}")

    selected_indices = _resolve_frequency_indices(
        lockin_config["frequency_indices"],
        frequency_plan.frequency_hz.size,
    )
    response_t = response_timebase(frequency_plan, warmup_duration_s)
    analysis_slice, analysis_time_s = analysis_window(
        response_t,
        frequency_plan,
        warmup_duration_s,
    )
    checks = []
    for frequency_index in selected_indices:
        frequency_hz = float(frequency_plan.frequency_hz[frequency_index])
        dc_current = np.full_like(response_t, bias_current_a, dtype=float)
        delta_current = ac_amplitude_a * np.sin(2.0 * np.pi * frequency_hz * response_t)
        ac_current = dc_current + delta_current

        dc_solution = _solve_response_from_prebias(
            parameter_set=parameter_set,
            model_options=model_options,
            var_pts=var_pts,
            solver=solver,
            initial_soc=initial_soc,
            prebias_solution=prebias_solution,
            t_eval_s=response_t,
            current_a=dc_current,
            disable_voltage_events=disable_voltage_events,
        )
        ac_solution = _solve_response_from_prebias(
            parameter_set=parameter_set,
            model_options=model_options,
            var_pts=var_pts,
            solver=solver,
            initial_soc=initial_soc,
            prebias_solution=prebias_solution,
            t_eval_s=response_t,
            current_a=ac_current,
            disable_voltage_events=disable_voltage_events,
        )
        assert_aligned_timebase(dc_solution.t, ac_solution.t, response_t)

        dc_outputs = extract_outputs(dc_solution, output_specs, response_t)
        ac_outputs = extract_outputs(ac_solution, output_specs, response_t)
        input_coeff = _lockin_coeff(
            delta_current[analysis_slice][:-1],
            analysis_time_s[:-1],
            frequency_hz,
        )
        for output_name in outputs_to_check:
            delta_output = (
                ac_outputs[output_name]["values"] - dc_outputs[output_name]["values"]
            )
            output_coeff = _lockin_coeff(
                delta_output[analysis_slice][:-1],
                analysis_time_s[:-1],
                frequency_hz,
            )
            lockin_response = output_coeff / input_coeff
            reference_response = reference_responses[output_name][frequency_index]
            amplitude_error = abs(abs(lockin_response) - abs(reference_response)) / max(
                abs(reference_response), 1.0e-30
            )
            phase_error_rad = float(np.angle(lockin_response / reference_response))
            checks.append(
                {
                    "output": output_name,
                    "frequency_index": int(frequency_index),
                    "frequency_hz": frequency_hz,
                    "lockin_response_real": float(np.real(lockin_response)),
                    "lockin_response_imag": float(np.imag(lockin_response)),
                    "reference_response_real": float(np.real(reference_response)),
                    "reference_response_imag": float(np.imag(reference_response)),
                    "amplitude_error": float(amplitude_error),
                    "phase_error_rad": phase_error_rad,
                    "passed": bool(
                        amplitude_error
                        <= float(lockin_config["amplitude_error_threshold"])
                    ),
                }
            )

    passed = all(check["passed"] for check in checks)
    return {
        **base_summary,
        "status": "passed" if passed else "failed",
        "outputs_to_check": outputs_to_check,
        "frequency_indices": [int(index) for index in selected_indices],
        "checks": checks,
        "passed": bool(passed),
        "requires_rerun": not bool(passed),
        "rerun_guidance": (
            "If failed, retry with a smaller AC amplitude for nonlinear distortion "
            "or a larger AC amplitude if numerical noise dominates."
        ),
    }


def build_metadata(
    *,
    config: dict[str, Any],
    soc: float,
    c_rate: float,
    initial_soc: float,
    nominal_capacity_ah: float,
    bias_current_a: float,
    ac_amplitude_a: float,
    fidelity_name: str,
    solver_name: str,
    solver: pybamm.BaseSolver,
    var_pts: dict[str, int],
    frequency_profile_name: str,
    frequency_plan: FrequencyPlan,
    warmup_duration_s: float,
    baseline_sample_index: int,
    baseline_sample_time_s: float,
    response_t: np.ndarray,
    output_specs: list[dict[str, Any]],
    response_data: dict[str, Any],
    lockin_summary: dict[str, Any] | None,
    model_dir: Path,
    data_dir: Path,
    repo_root: Path,
    pybamm_start_strategy: str,
    voltage_events_disabled: bool,
) -> dict[str, Any]:
    """Build JSON metadata for one extracted work point."""

    response_soc_drift = 0.0
    if c_rate != 0:
        response_soc_drift = -float(c_rate) * (
            float(warmup_duration_s) + frequency_plan.duration_s
        ) / 3600.0
    prebias_soc_delta = -float(c_rate) * float(
        config["workpoint"]["prebias_duration_s"]
    ) / 3600.0
    soc_estimates = soc_estimates_for_response(
        initial_soc=float(initial_soc),
        c_rate=float(c_rate),
        prebias_duration_s=float(config["workpoint"]["prebias_duration_s"]),
        warmup_duration_s=float(warmup_duration_s),
        analysis_duration_s=float(frequency_plan.duration_s),
    )

    output_metadata = {}
    for spec in output_specs:
        name = spec["name"]
        output_metadata[name] = {
            "variable": spec["variable"],
            "kind": spec["kind"],
            "position_name": spec["position_name"],
            "requested_position_m": spec["requested_position_m"],
        }

    thermal_config = dict(config.get("thermal", {}))
    return {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pybamm_version": pybamm.__version__,
        "model": "pybamm.lithium_ion.DFN",
        "model_role": "high_fidelity_frequency_response_generator",
        "parameter_set": config["parameter_set"],
        "model_options": dict(config["model_options"]),
        "thermal": {
            "temperature_k": (
                None
                if thermal_config.get("temperature_k") is None
                else float(thermal_config["temperature_k"])
            ),
            "temperature_c": (
                None
                if thermal_config.get("temperature_k") is None
                else float(thermal_config["temperature_k"]) - 273.15
            ),
            "temperature_source": thermal_config.get("temperature_source", "config"),
        },
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "workpoint": {
            "soc": float(soc),
            "c_rate": float(c_rate),
            "bias_current_a": float(bias_current_a),
            "nominal_capacity_ah": float(nominal_capacity_ah),
            "initial_soc_for_prebias": float(initial_soc),
            "soc_alignment_anchor": soc_alignment_anchor(config),
            "target_soc_at_response_start": bool(
                config["workpoint"].get("target_soc_at_response_start", True)
            ),
            "prebias_duration_s": float(config["workpoint"]["prebias_duration_s"]),
            "prebias_soc_delta": float(prebias_soc_delta),
            "response_soc_drift_estimate": float(response_soc_drift),
            **soc_estimates,
        },
        "fidelity": {"name": fidelity_name, "var_pts": var_pts},
        "solver": {
            "name": solver_name,
            "class": type(solver).__name__,
            "rtol": float(getattr(solver, "rtol", np.nan)),
            "atol": float(getattr(solver, "atol", np.nan)),
        },
        "pybamm_start_strategy": pybamm_start_strategy,
        "event_handling": {
            "voltage_cutoff_events_disabled_for_identification": bool(
                voltage_events_disabled
            ),
            "removed_event_names": (
                [
                    "Minimum voltage [V]",
                    "Maximum voltage [V]",
                    "Minimum voltage switch [V]",
                    "Maximum voltage switch [V]",
                ]
                if voltage_events_disabled
                else []
            ),
            "note": (
                "Voltage cut-off events are simulation stop conditions, not DFN "
                "state equations. They are disabled here to extract local small-signal "
                "responses near otherwise cutoff-limited operating points."
            ),
        },
        "frequency_profile": frequency_profile_name,
        "frequency_plan": {
            "requested_f_min_hz": frequency_plan.requested_f_min_hz,
            "effective_f_min_hz": frequency_plan.effective_f_min_hz,
            "f_max_hz": frequency_plan.f_max_hz,
            "frequency_hz": [float(x) for x in frequency_plan.frequency_hz],
            "omega_rad_s": [float(x) for x in response_data["omega_rad_s"]],
            "bin_indices": [int(x) for x in frequency_plan.bin_indices],
            "num_samples": int(frequency_plan.t_eval_s.size),
            "fft_sample_count": int(frequency_plan.fft_sample_count),
            "dt_s": frequency_plan.dt_s,
            "sample_rate_hz": frequency_plan.sample_rate_hz,
            "duration_s": frequency_plan.duration_s,
            "drift_guard_applied": frequency_plan.drift_guard_applied,
            "duration_guard_applied": frequency_plan.duration_guard_applied,
        },
        "response_window": {
            "warmup_duration_s": float(warmup_duration_s),
            "warmup_cycles_at_effective_f_min": (
                float(warmup_duration_s) * frequency_plan.effective_f_min_hz
            ),
            "analysis_start_s": float(warmup_duration_s),
            "analysis_duration_s": float(frequency_plan.duration_s),
            "analysis_sample_count": int(frequency_plan.t_eval_s.size),
            "total_duration_s": float(response_t[-1]),
            "total_sample_count": int(response_t.size),
            "baseline_sample_index": int(baseline_sample_index),
            "baseline_sample_time_s": float(baseline_sample_time_s),
            "lowest_frequency_validated": None
            if lockin_summary is None
            else _lowest_frequency_validated(lockin_summary),
        },
        "ac_perturbation": {
            "amplitude_a": float(ac_amplitude_a),
            "amplitude_fraction_of_1c": float(
                config["frequency_profiles"][frequency_profile_name][
                    "ac_amplitude_fraction_of_1c"
                ]
            ),
        },
        "outputs": output_metadata,
        "baseline_values": response_data["baseline_values"],
        "delta_rms": response_data["delta_rms"],
        "lockin_validation": lockin_summary,
        "output_files": {
            "model_dir": str(model_dir.relative_to(repo_root)),
            "data_dir": str(data_dir.relative_to(repo_root)),
            "response_npz": str((model_dir / "response.npz").relative_to(repo_root)),
            "metadata_json": str((model_dir / "metadata.json").relative_to(repo_root)),
            "model_py": str((model_dir / "model.py").relative_to(repo_root)),
            "timeseries_npz": str((data_dir / "timeseries.npz").relative_to(repo_root)),
        },
    }


def _lowest_frequency_validated(lockin_summary: dict[str, Any]) -> bool | None:
    """Return whether selected lock-in checks passed at the lowest configured frequency."""

    if not lockin_summary.get("selected_for_lockin"):
        return None
    low_checks = [
        check
        for check in lockin_summary.get("checks", [])
        if int(check.get("frequency_index", -1)) == 0
    ]
    if not low_checks:
        return None
    return bool(all(bool(check.get("passed")) for check in low_checks))


def write_workpoint_outputs(
    *,
    model_dir: Path,
    data_dir: Path,
    metadata: dict[str, Any],
    response_data: dict[str, Any],
    response_t: np.ndarray,
    dc_current: np.ndarray,
    ac_current: np.ndarray,
    dc_outputs: dict[str, dict[str, Any]],
    ac_outputs: dict[str, dict[str, Any]],
) -> None:
    """Write response arrays, metadata, model facade, and raw time series."""

    response_payload: dict[str, Any] = {
        "frequency_hz": response_data["frequency_hz"],
        "omega_rad_s": response_data["omega_rad_s"],
        "bin_indices": response_data["bin_indices"],
        "input_fft": response_data["input_fft"],
        "output_names": np.array(list(response_data["responses"].keys())),
    }
    for name, values in response_data["responses"].items():
        response_payload[f"H__{name}"] = values
        response_payload[f"baseline__{name}"] = np.array(
            response_data["baseline_values"][name]
        )
    np.savez_compressed(model_dir / "response.npz", **response_payload)

    timeseries_payload: dict[str, Any] = {
        "time_s": response_t,
        "current_dc_a": dc_current,
        "current_ac_a": ac_current,
        "delta_current_a": ac_current - dc_current,
    }
    for name in dc_outputs:
        timeseries_payload[f"dc__{name}"] = dc_outputs[name]["values"]
        timeseries_payload[f"ac__{name}"] = ac_outputs[name]["values"]
        timeseries_payload[f"delta__{name}"] = (
            ac_outputs[name]["values"] - dc_outputs[name]["values"]
        )
    np.savez_compressed(data_dir / "timeseries.npz", **timeseries_payload)

    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (model_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")


def _solve_prebias(
    *,
    parameter_set: str,
    model_options: dict[str, Any],
    var_pts: dict[str, int],
    solver: pybamm.BaseSolver,
    initial_soc: float,
    duration_s: float,
    output_dt_s: float,
    current_a: float,
    disable_voltage_events: bool,
) -> pybamm.Solution:
    prebias_samples = max(2, int(np.ceil(duration_s / output_dt_s)) + 1)
    time_s = np.linspace(0.0, duration_s, prebias_samples)
    current = np.full_like(time_s, current_a, dtype=float)
    simulation = _build_current_function_simulation(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        time_s=time_s,
        current_a=current,
        disable_voltage_events=disable_voltage_events,
    )
    return simulation.solve(t_eval=time_s, initial_soc=initial_soc)


def _solve_response_from_prebias(
    *,
    parameter_set: str,
    model_options: dict[str, Any],
    var_pts: dict[str, int],
    solver: pybamm.BaseSolver,
    initial_soc: float,
    prebias_solution: pybamm.Solution,
    t_eval_s: np.ndarray,
    current_a: np.ndarray,
    disable_voltage_events: bool,
) -> pybamm.Solution:
    simulation = _build_current_function_simulation(
        parameter_set=parameter_set,
        model_options=model_options,
        var_pts=var_pts,
        solver=solver,
        time_s=t_eval_s,
        current_a=current_a,
        disable_voltage_events=disable_voltage_events,
    )
    simulation.build(initial_soc=initial_soc)
    simulation.built_model.set_initial_conditions_from(prebias_solution.last_state)
    return simulation.solve(t_eval=t_eval_s)


def _build_current_function_simulation(
    *,
    parameter_set: str,
    model_options: dict[str, Any],
    var_pts: dict[str, int],
    solver: pybamm.BaseSolver,
    time_s: np.ndarray,
    current_a: np.ndarray,
    disable_voltage_events: bool = False,
) -> pybamm.Simulation:
    parameter_values = pybamm.ParameterValues(parameter_set)
    updates = {
        "Current function [A]": pybamm.Interpolant(
            time_s,
            current_a,
            pybamm.t,
        )
    }
    temperature_k = _thermal_temperature_from_options(model_options)
    if temperature_k is not None:
        updates["Ambient temperature [K]"] = float(temperature_k)
        updates["Initial temperature [K]"] = float(temperature_k)
    parameter_values.update(updates, check_already_exists=False)
    model_options_for_pybamm = dict(model_options)
    model_options_for_pybamm.pop("_stage_temperature_k", None)
    model = pybamm.lithium_ion.DFN(options=model_options_for_pybamm)
    if disable_voltage_events:
        model.events = [
            event
            for event in model.events
            if "voltage" not in event.name.lower()
        ]
    return pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        var_pts=var_pts,
        solver=solver,
    )


def _thermal_temperature_from_options(model_options: dict[str, Any]) -> float | None:
    """Return a fixed thermal initialization temperature hidden in model options."""

    private_key = "_stage_temperature_k"
    if private_key not in model_options:
        return None
    return float(model_options[private_key])


def _model_options_with_stage_temperature(config: dict[str, Any]) -> dict[str, Any]:
    """Return PyBaMM model options plus an internal fixed-temperature marker."""

    model_options = dict(config["model_options"])
    temperature_k = config.get("thermal", {}).get("temperature_k")
    if temperature_k is not None:
        model_options["_stage_temperature_k"] = float(temperature_k)
    return model_options


def _workpoint_output_dirs(
    *,
    config: dict[str, Any],
    repo_root: Path,
    soc: float,
    c_rate: float,
) -> tuple[Path, Path]:
    soc_dir, crate_dir = workpoint_dir_name(soc, c_rate)
    model_dir = repo_root / config["output"]["model_dir"] / soc_dir / crate_dir
    data_dir = repo_root / config["output"]["data_dir"] / soc_dir / crate_dir
    return model_dir, data_dir


def _lookup_f_min(
    abs_c_rate: float,
    f_min_by_abs_c_rate_hz: dict[Any, Any],
) -> float:
    points = sorted((float(k), float(v)) for k, v in f_min_by_abs_c_rate_hz.items())
    for c_rate, f_min in points:
        if abs_c_rate <= c_rate + 1.0e-12:
            return f_min
    return points[-1][1]


def _float_token(value: float, decimals: int) -> str:
    return f"{float(value):.{decimals}f}".replace(".", "p")


def _signed_float_token(value: float, decimals: int) -> str:
    prefix = "p" if float(value) >= 0 else "m"
    return prefix + _float_token(abs(float(value)), decimals)


def _float_in(value: float, values: list[Any], tol: float = 1.0e-9) -> bool:
    return any(abs(float(value) - float(candidate)) <= tol for candidate in values)


def _resolve_frequency_indices(indices: list[Any], size: int) -> list[int]:
    resolved = []
    for raw_index in indices:
        index = int(raw_index)
        if index < 0:
            index = size + index
        if not 0 <= index < size:
            raise IndexError(f"Frequency index {raw_index} out of range for {size}")
        if index not in resolved:
            resolved.append(index)
    return resolved


def _lockin_coeff(signal: np.ndarray, time_s: np.ndarray, frequency_hz: float) -> complex:
    basis = np.exp(-1.0j * 2.0 * np.pi * frequency_hz * time_s)
    return np.sum(signal * basis)


def _model_py_source() -> str:
    return '''"""Frequency-response facade for one SOC/C-rate work point."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METADATA = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
_DATA = np.load(HERE / "response.npz", allow_pickle=False)
AVAILABLE_OUTPUTS = [str(name) for name in _DATA["output_names"]]


def frequency_response(omega_rad_s, outputs=None):
    """Return complex H(jw) values interpolated on log-frequency."""

    omega = np.asarray(omega_rad_s, dtype=float)
    scalar_input = omega.ndim == 0
    omega_flat = np.atleast_1d(omega)
    if np.any(omega_flat <= 0.0):
        raise ValueError("omega_rad_s must be positive")

    if outputs is None:
        selected = AVAILABLE_OUTPUTS
        scalar_output = False
    elif isinstance(outputs, str):
        selected = [outputs]
        scalar_output = True
    else:
        selected = list(outputs)
        scalar_output = False

    omega_grid = _DATA["omega_rad_s"]
    log_grid = np.log(omega_grid)
    log_query = np.log(omega_flat)
    if np.any(log_query < log_grid[0]) or np.any(log_query > log_grid[-1]):
        raise ValueError("Requested omega is outside the saved frequency range")

    result = {}
    for name in selected:
        if name not in AVAILABLE_OUTPUTS:
            raise KeyError(f"Unknown output {name!r}")
        values = _DATA[f"H__{name}"]
        interp = np.interp(log_query, log_grid, values.real) + 1j * np.interp(
            log_query, log_grid, values.imag
        )
        result[name] = interp[0] if scalar_input else interp.reshape(omega.shape)

    if scalar_output:
        return result[selected[0]]
    return result


def voltage_frequency_response(omega_rad_s):
    """Return current-to-terminal-voltage frequency response."""

    return frequency_response(omega_rad_s, outputs="voltage_terminal")
'''
