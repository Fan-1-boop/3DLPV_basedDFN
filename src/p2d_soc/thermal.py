"""Thermal DFN/P2D truth-model utilities for stage 10 validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pybamm

from p2d_soc.baseline import CURRENT_SIGN_CONVENTION
from p2d_soc.time_domain_validation import (
    ProfileSignal,
    build_profile_signal,
    build_solver,
)


TEMPERATURE_OUTPUT_CANDIDATES = (
    "Cell temperature [K]",
    "Volume-averaged cell temperature [K]",
    "X-averaged cell temperature [K]",
)


@dataclass(frozen=True)
class ThermalTruthCase:
    """One thermal truth-model case definition."""

    profile_name: str
    temperature_c: float
    fidelity_name: str
    solver_name: str

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + 273.15

    @property
    def token(self) -> str:
        return f"{self.profile_name}_{_temperature_token(self.temperature_k)}_{self.fidelity_name}"


def load_stage6_profiles(config: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Load profile definitions from the referenced stage 6 config."""

    stage6_path = repo_root / config["reference"]["stage6_config"]
    import yaml

    with stage6_path.open("r", encoding="utf-8") as stream:
        stage6 = yaml.safe_load(stream)
    return stage6["profiles"]


def thermal_parameter_values(
    *,
    parameter_set: str,
    ambient_temperature_k: float,
) -> pybamm.ParameterValues:
    """Return parameter values with ambient and initial temperature fixed."""

    values = pybamm.ParameterValues(parameter_set)
    values.update(
        {
            "Ambient temperature [K]": float(ambient_temperature_k),
            "Initial temperature [K]": float(ambient_temperature_k),
        },
        check_already_exists=False,
    )
    return values


def solve_thermal_profile(
    *,
    signal: ProfileSignal,
    config: dict[str, Any],
    fidelity_name: str,
    solver_name: str,
    ambient_temperature_k: float,
) -> tuple[pybamm.Solution, dict[str, Any]]:
    """Solve a lumped-thermal DFN profile on the configured time grid."""

    parameter_values = thermal_parameter_values(
        parameter_set=str(config["parameter_set"]),
        ambient_temperature_k=ambient_temperature_k,
    )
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
        "ambient_temperature_k": float(ambient_temperature_k),
        "ambient_temperature_c": float(ambient_temperature_k - 273.15),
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


def extract_thermal_outputs(
    solution: pybamm.Solution,
    expected_time_s: np.ndarray,
    *,
    ambient_temperature_k: float,
) -> dict[str, np.ndarray | str]:
    """Extract voltage and cell temperature from a thermal DFN solution."""

    if not np.array_equal(solution.t, expected_time_s):
        raise ValueError("DFN solution time vector does not exactly match t_eval")
    voltage = np.asarray(solution["Terminal voltage [V]"](expected_time_s), dtype=float).reshape(-1)
    temperature = None
    selected_name = None
    for name in TEMPERATURE_OUTPUT_CANDIDATES:
        try:
            values = np.asarray(solution[name](expected_time_s), dtype=float).reshape(-1)
        except KeyError:
            continue
        if values.shape == expected_time_s.shape and np.all(np.isfinite(values)):
            temperature = values
            selected_name = name
            break
    if temperature is None:
        temperature = np.full_like(expected_time_s, float(ambient_temperature_k), dtype=float)
        selected_name = "ambient_temperature_fallback"
    if voltage.shape != expected_time_s.shape:
        raise ValueError("DFN voltage shape does not match t_eval")
    if not np.all(np.isfinite(voltage)):
        raise ValueError("DFN voltage contains NaN or Inf")
    return {
        "voltage_v": voltage,
        "cell_temperature_k": temperature,
        "temperature_output_name": selected_name,
        "ambient_temperature_k": np.full_like(
            expected_time_s,
            float(ambient_temperature_k),
            dtype=float,
        ),
    }


def run_thermal_truth_case(
    *,
    case: ThermalTruthCase,
    config: dict[str, Any],
    profiles: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Run one stage 10 thermal truth-model case and write CSV/metadata."""

    parameter_values = pybamm.ParameterValues(str(config["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    dt_s = float(config["sampling"]["dt_s"])
    signal = build_profile_signal(
        name=case.profile_name,
        profile_config=profiles[case.profile_name],
        dt_s=dt_s,
        nominal_capacity_ah=nominal_capacity_ah,
        rest_c_rate_threshold=float(config["metrics"]["rest_c_rate_threshold"]),
    )
    solution, dfn_metadata = solve_thermal_profile(
        signal=signal,
        config=config,
        fidelity_name=case.fidelity_name,
        solver_name=case.solver_name,
        ambient_temperature_k=case.temperature_k,
    )

    data_dir = repo_root / config["output"]["data_dir"]
    report_dir = repo_root / config["output"]["report_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{case.token}.csv"
    metadata_path = report_dir / f"{case.token}_metadata.json"

    if not dfn_metadata["timebase_aligned"]:
        metadata = {
            "success": False,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "case": case.__dict__,
            "dfn": dfn_metadata,
            "reason": "DFN solution stopped before the requested t_eval grid; no interpolation was used.",
            "output_files": {"metadata_json": str(metadata_path.relative_to(repo_root))},
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return thermal_summary_row(metadata)

    outputs = extract_thermal_outputs(
        solution,
        signal.time_s,
        ambient_temperature_k=case.temperature_k,
    )
    frame = pd.DataFrame(
        {
            "time_s": signal.time_s,
            "current_a": signal.current_a,
            "c_rate": signal.c_rate,
            "soc_coulomb_counted": signal.soc,
            "segment_id": signal.segment_id,
            "segment_kind": signal.segment_kind,
            "dfn_voltage_v": outputs["voltage_v"],
            "cell_temperature_k": outputs["cell_temperature_k"],
            "ambient_temperature_k": outputs["ambient_temperature_k"],
        }
    )
    frame.to_csv(csv_path, index=False)
    temperature = np.asarray(outputs["cell_temperature_k"], dtype=float)
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "case": {
            "profile": case.profile_name,
            "temperature_c": case.temperature_c,
            "temperature_k": case.temperature_k,
            "fidelity": case.fidelity_name,
            "solver": case.solver_name,
        },
        "profile_description": signal.description,
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "dfn": dfn_metadata,
        "metrics": {
            "duration_s": float(signal.time_s[-1] - signal.time_s[0]),
            "voltage_min_v": float(np.min(outputs["voltage_v"])),
            "voltage_max_v": float(np.max(outputs["voltage_v"])),
            "temperature_min_k": float(np.min(temperature)),
            "temperature_max_k": float(np.max(temperature)),
            "temperature_rise_k": float(np.max(temperature) - case.temperature_k),
            "temperature_output_name": str(outputs["temperature_output_name"]),
            "finite_outputs": bool(
                np.all(np.isfinite(outputs["voltage_v"]))
                and np.all(np.isfinite(temperature))
            ),
        },
        "output_files": {
            "csv": str(csv_path.relative_to(repo_root)),
            "metadata_json": str(metadata_path.relative_to(repo_root)),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return thermal_summary_row(metadata)


def thermal_summary_row(metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten one stage 10 metadata payload into a report row."""

    case = metadata.get("case", {})
    if "profile" not in case and "profile_name" in case:
        case = {
            "profile": case.get("profile_name"),
            "temperature_c": case.get("temperature_c"),
            "temperature_k": case.get("temperature_k"),
            "fidelity": case.get("fidelity_name"),
            "solver": case.get("solver_name"),
        }
    metrics = metadata.get("metrics", {})
    return {
        "profile": case.get("profile"),
        "temperature_c": case.get("temperature_c"),
        "temperature_k": case.get("temperature_k"),
        "fidelity": case.get("fidelity"),
        "solver": case.get("solver"),
        "success": bool(metadata.get("success")),
        "voltage_limit_event_hit": bool(
            metadata.get("dfn", {}).get("voltage_limit_event_hit", False)
        ),
        "timebase_aligned": bool(metadata.get("dfn", {}).get("timebase_aligned", False)),
        "voltage_min_v": metrics.get("voltage_min_v"),
        "voltage_max_v": metrics.get("voltage_max_v"),
        "temperature_min_k": metrics.get("temperature_min_k"),
        "temperature_max_k": metrics.get("temperature_max_k"),
        "temperature_rise_k": metrics.get("temperature_rise_k"),
        "finite_outputs": metrics.get("finite_outputs"),
        "metadata_json": metadata.get("output_files", {}).get("metadata_json"),
    }


def write_thermal_summary(
    *,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write stage 10 thermal truth-model summary reports."""

    report_dir = repo_root / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": config,
                "row_count": len(rows),
                "successful_case_count": int(sum(bool(row.get("success")) for row in rows)),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path


def _temperature_token(temperature_k: float) -> str:
    return f"temp_{float(temperature_k):.2f}".replace(".", "p")
