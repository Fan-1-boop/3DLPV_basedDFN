"""LPV output-blending model built from local Loewner ROMs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg


@dataclass(frozen=True)
class LocalROMRecord:
    """Metadata and arrays for one local voltage ROM."""

    soc: float
    c_rate: float
    metadata_path: Path
    rom_path: Path
    source_frequency_response_dir: Path
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    baseline_voltage: float
    validation_omega_rad_s: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class LPVGridData:
    """Rectangular SOC/C-rate grid of local continuous-time ROMs."""

    soc_grid: np.ndarray
    c_rate_grid: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    baseline_voltage: np.ndarray
    nominal_capacity_ah: float
    target_output: str
    local_records: list[LocalROMRecord]
    rom_paths: np.ndarray
    source_frequency_response_paths: np.ndarray


class LPVVoltageModel:
    """Discrete-time LPV voltage model using output blending."""

    def __init__(
        self,
        *,
        soc_grid: np.ndarray,
        c_rate_grid: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        ad: np.ndarray,
        bd: np.ndarray,
        baseline_voltage: np.ndarray,
        nominal_capacity_ah: float,
        dt_s: float,
        current_bias_filter_tau_s: float,
        out_of_bounds: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.soc_grid = np.asarray(soc_grid, dtype=float)
        self.c_rate_grid = np.asarray(c_rate_grid, dtype=float)
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.c = np.asarray(c, dtype=float)
        self.d = np.asarray(d, dtype=float)
        self.ad = np.asarray(ad, dtype=float)
        self.bd = np.asarray(bd, dtype=float)
        self.baseline_voltage = np.asarray(baseline_voltage, dtype=float)
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.dt_s = float(dt_s)
        self.current_bias_filter_tau_s = float(current_bias_filter_tau_s)
        self.out_of_bounds = str(out_of_bounds)
        self.metadata = metadata or {}
        self.order = int(self.a.shape[2])
        self.reset()

    def reset(self, initial_bias_current_a: float | None = None) -> None:
        """Reset all local dynamic states and optional slow current bias."""

        self.state = np.zeros(
            (self.soc_grid.size, self.c_rate_grid.size, self.order),
            dtype=float,
        )
        self.bias_current_slow_a = 0.0 if initial_bias_current_a is None else float(initial_bias_current_a)
        self._bias_initialized = initial_bias_current_a is not None
        self.step_count = 0
        self.clip_count = 0

    def step(self, current_a: float, soc: float, dt_s: float | None = None) -> dict[str, Any]:
        """Advance all local ROM states using slow-bias C-rate scheduling."""

        dt = self.dt_s if dt_s is None else float(dt_s)
        ad, bd = self._discrete_matrices(dt)
        current = float(current_a)
        if not self._bias_initialized:
            self.bias_current_slow_a = current
            self._bias_initialized = True
        else:
            tau = self.current_bias_filter_tau_s
            if tau <= 0.0:
                self.bias_current_slow_a = current
            else:
                alpha = dt / (tau + dt)
                self.bias_current_slow_a += alpha * (current - self.bias_current_slow_a)

        actual_c_rate = current / self.nominal_capacity_ah
        scheduled_c_rate = self.bias_current_slow_a / self.nominal_capacity_ah
        delta_current_a = current - self.bias_current_slow_a
        weights = bilinear_weights(
            self.soc_grid,
            self.c_rate_grid,
            float(soc),
            scheduled_c_rate,
            out_of_bounds=self.out_of_bounds,
        )
        if weights["soc_clipped"] or weights["c_rate_clipped"]:
            self.clip_count += 1

        local_dynamic_voltage = (
            np.einsum("ijon,ijn->ij", self.c, self.state)
            + self.d[:, :, 0, 0] * delta_current_a
        )
        dynamic_voltage = bilinear_interpolate(local_dynamic_voltage, weights)
        baseline_voltage = bilinear_interpolate(self.baseline_voltage, weights)
        voltage = float(baseline_voltage + dynamic_voltage)

        self.state = (
            np.einsum("ijmn,ijn->ijm", ad, self.state)
            + bd[:, :, :, 0] * delta_current_a
        )
        self.step_count += 1
        return {
            "voltage_terminal_v": voltage,
            "baseline_voltage_v": float(baseline_voltage),
            "dynamic_voltage_v": float(dynamic_voltage),
            "current_a": current,
            "soc": float(soc),
            "c_rate": float(scheduled_c_rate),
            "actual_c_rate": float(actual_c_rate),
            "scheduled_c_rate": float(scheduled_c_rate),
            "delta_current_a": float(delta_current_a),
            "bias_current_slow_a": float(self.bias_current_slow_a),
            "weights": weights,
            "clip_count": int(self.clip_count),
            "step_count": int(self.step_count),
        }

    def baseline_voltage_at(self, soc: float, c_rate: float) -> float:
        """Return bilinear baseline terminal voltage."""

        weights = bilinear_weights(
            self.soc_grid,
            self.c_rate_grid,
            float(soc),
            float(c_rate),
            out_of_bounds=self.out_of_bounds,
        )
        return float(bilinear_interpolate(self.baseline_voltage, weights))

    def scheduling_weights(self, soc: float, c_rate: float) -> dict[str, Any]:
        """Return bilinear interpolation weights for a scheduling point."""

        return bilinear_weights(
            self.soc_grid,
            self.c_rate_grid,
            float(soc),
            float(c_rate),
            out_of_bounds=self.out_of_bounds,
        )

    def frequency_response_at(
        self,
        soc: float,
        c_rate: float,
        omega_rad_s: np.ndarray | float,
    ) -> np.ndarray | complex:
        """Return blended continuous-time current-to-dynamic-voltage response."""

        omega = np.asarray(omega_rad_s, dtype=float)
        scalar_input = omega.ndim == 0
        omega_flat = np.atleast_1d(omega)
        if np.any(omega_flat <= 0.0):
            raise ValueError("omega_rad_s must be positive")

        weights = bilinear_weights(
            self.soc_grid,
            self.c_rate_grid,
            float(soc),
            float(c_rate),
            out_of_bounds=self.out_of_bounds,
        )
        output = np.zeros(omega_flat.shape, dtype=complex)
        for entry in weights["entries"]:
            i = int(entry["soc_index"])
            j = int(entry["c_rate_index"])
            output += float(entry["weight"]) * evaluate_continuous_frequency_response(
                omega_flat,
                self.a[i, j],
                self.b[i, j],
                self.c[i, j],
                self.d[i, j],
            )
        if scalar_input:
            return complex(output[0])
        return output.reshape(omega.shape)

    def _discrete_matrices(self, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        if dt_s < 0.0:
            raise ValueError("dt_s must be non-negative")
        if dt_s == 0.0:
            identity = np.eye(self.order, dtype=float)
            ad = np.broadcast_to(identity, self.a.shape).copy()
            bd = np.zeros_like(self.b, dtype=float)
            return ad, bd
        if np.isclose(dt_s, self.dt_s, rtol=0.0, atol=1.0e-15):
            return self.ad, self.bd
        return discretize_rom_grid(self.a, self.b, dt_s)


def discover_rom_metadata(config: dict[str, Any], repo_root: Path) -> list[Path]:
    """Return local Loewner ROM metadata files."""

    return sorted((repo_root / config["input"]["rom_dir"]).glob("soc_*/crate_*/metadata.json"))


def load_lpv_grid_data(config: dict[str, Any], repo_root: Path) -> LPVGridData:
    """Load all local ROMs and arrange them on a rectangular grid."""

    target_output = str(config["input"]["target_output"])
    required_order = int(config["input"]["required_order"])
    records = [
        load_local_rom(path, config=config, repo_root=repo_root)
        for path in discover_rom_metadata(config, repo_root)
    ]
    if not records:
        raise ValueError("No local ROM metadata files found")

    records = sorted(records, key=lambda item: (item.soc, item.c_rate))
    soc_grid = np.asarray(sorted({item.soc for item in records}), dtype=float)
    c_rate_grid = np.asarray(sorted({item.c_rate for item in records}), dtype=float)
    configured_soc = np.asarray(config["scheduling"]["soc_grid"], dtype=float)
    configured_c_rate = np.asarray(config["scheduling"]["c_rate_grid"], dtype=float)
    if not np.allclose(soc_grid, configured_soc):
        raise ValueError(f"ROM SOC grid {soc_grid} does not match configured grid {configured_soc}")
    if not np.allclose(c_rate_grid, configured_c_rate):
        raise ValueError(
            f"ROM C-rate grid {c_rate_grid} does not match configured grid {configured_c_rate}"
        )

    orders = {int(item.a.shape[0]) for item in records}
    if orders != {required_order}:
        raise ValueError(f"Expected uniform order {required_order}, found {sorted(orders)}")

    capacities = {round(float(item.metadata["workpoint"]["nominal_capacity_ah"]), 12) for item in records}
    if len(capacities) != 1:
        raise ValueError(f"Nominal capacity mismatch across ROMs: {sorted(capacities)}")
    nominal_capacity_ah = float(records[0].metadata["workpoint"]["nominal_capacity_ah"])

    ns = soc_grid.size
    nc = c_rate_grid.size
    order = required_order
    a = np.full((ns, nc, order, order), np.nan, dtype=float)
    b = np.full((ns, nc, order, 1), np.nan, dtype=float)
    c = np.full((ns, nc, 1, order), np.nan, dtype=float)
    d = np.full((ns, nc, 1, 1), np.nan, dtype=float)
    baseline_voltage = np.full((ns, nc), np.nan, dtype=float)
    rom_paths = np.empty((ns, nc), dtype="<U260")
    source_paths = np.empty((ns, nc), dtype="<U260")

    soc_index = {float(value): index for index, value in enumerate(soc_grid)}
    c_rate_index = {float(value): index for index, value in enumerate(c_rate_grid)}
    for record in records:
        i = soc_index[record.soc]
        j = c_rate_index[record.c_rate]
        a[i, j] = record.a
        b[i, j] = record.b
        c[i, j] = record.c
        d[i, j] = record.d
        baseline_voltage[i, j] = record.baseline_voltage
        rom_paths[i, j] = str(record.rom_path.relative_to(repo_root))
        source_paths[i, j] = str(record.source_frequency_response_dir.relative_to(repo_root))

    if not all(np.all(np.isfinite(array)) for array in (a, b, c, d, baseline_voltage)):
        raise ValueError("ROM grid is incomplete or contains non-finite values")
    if len(records) != ns * nc:
        raise ValueError(f"Expected {ns * nc} ROMs, found {len(records)}")

    return LPVGridData(
        soc_grid=soc_grid,
        c_rate_grid=c_rate_grid,
        a=a,
        b=b,
        c=c,
        d=d,
        baseline_voltage=baseline_voltage,
        nominal_capacity_ah=nominal_capacity_ah,
        target_output=target_output,
        local_records=records,
        rom_paths=rom_paths,
        source_frequency_response_paths=source_paths,
    )


def load_local_rom(metadata_path: Path, *, config: dict[str, Any], repo_root: Path) -> LocalROMRecord:
    """Load one local Loewner ROM and its baseline voltage."""

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("success"):
        raise ValueError(f"Failed ROM metadata cannot be used: {metadata_path}")
    target_output = str(config["input"]["target_output"])
    if metadata["target_output"] != target_output:
        raise ValueError(f"{metadata_path} targets {metadata['target_output']}, expected {target_output}")
    required_order = int(config["input"]["required_order"])
    if int(metadata["rom"]["order"]) != required_order:
        raise ValueError(f"{metadata_path} has order {metadata['rom']['order']}, expected {required_order}")

    rom_path = metadata_path.parent / "rom.npz"
    rom = np.load(rom_path, allow_pickle=False)
    a = np.asarray(rom["A"], dtype=float)
    b = np.asarray(rom["B"], dtype=float)
    c = np.asarray(rom["C"], dtype=float)
    d = np.asarray(rom["D"], dtype=float)
    if a.shape != (required_order, required_order) or b.shape != (required_order, 1):
        raise ValueError(f"Invalid A/B dimensions in {rom_path}")
    if c.shape != (1, required_order) or d.shape != (1, 1):
        raise ValueError(f"Invalid C/D dimensions in {rom_path}")
    if not all(np.all(np.isfinite(array)) for array in (a, b, c, d)):
        raise ValueError(f"Non-finite ROM matrix in {rom_path}")

    source_dir = repo_root / Path(metadata["source_frequency_response_dir"])
    response = np.load(source_dir / "response.npz", allow_pickle=False)
    baseline_key = f"baseline__{target_output}"
    if baseline_key not in response:
        raise KeyError(f"{source_dir / 'response.npz'} does not contain {baseline_key}")
    omega = np.asarray(response["omega_rad_s"], dtype=float)
    if np.any(omega <= 0.0) or not np.all(np.isfinite(omega)):
        raise ValueError(f"Invalid validation omega in {source_dir / 'response.npz'}")

    return LocalROMRecord(
        soc=float(metadata["workpoint"]["soc"]),
        c_rate=float(metadata["workpoint"]["c_rate"]),
        metadata_path=metadata_path,
        rom_path=rom_path,
        source_frequency_response_dir=source_dir,
        a=a,
        b=b,
        c=c,
        d=d,
        baseline_voltage=float(response[baseline_key]),
        validation_omega_rad_s=omega,
        metadata=metadata,
    )


def discretize_rom_grid(a: np.ndarray, b: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretize a rectangular grid of continuous ROMs with zero-order hold."""

    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError("dt_s must be positive")
    ns, nc, order, _ = a.shape
    ad = np.empty_like(a, dtype=float)
    bd = np.empty_like(b, dtype=float)
    for i in range(ns):
        for j in range(nc):
            ad[i, j], bd[i, j] = discretize_zoh(a[i, j], b[i, j], dt)
    return ad, bd


def discretize_zoh(a: np.ndarray, b: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretize one continuous state-space pair using augmented-matrix ZOH."""

    order = a.shape[0]
    augmented = np.zeros((order + 1, order + 1), dtype=float)
    augmented[:order, :order] = a
    augmented[:order, order:] = b
    exponential = linalg.expm(augmented * float(dt_s))
    return exponential[:order, :order], exponential[:order, order:]


def evaluate_continuous_frequency_response(
    omega_rad_s: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Evaluate one continuous local ROM at requested angular frequencies."""

    eye = np.eye(a.shape[0])
    values = []
    for omega in omega_rad_s:
        values.append((c @ linalg.solve(1.0j * float(omega) * eye - a, b))[0, 0] + d[0, 0])
    return np.asarray(values, dtype=complex)


def bilinear_weights(
    soc_grid: np.ndarray,
    c_rate_grid: np.ndarray,
    soc: float,
    c_rate: float,
    *,
    out_of_bounds: str,
) -> dict[str, Any]:
    """Return bilinear weights and clipping metadata for a scheduling point."""

    if out_of_bounds != "clip":
        raise ValueError("Only out_of_bounds='clip' is currently supported")
    soc_clipped_value = float(np.clip(soc, soc_grid[0], soc_grid[-1]))
    c_rate_clipped_value = float(np.clip(c_rate, c_rate_grid[0], c_rate_grid[-1]))
    soc_i0, soc_i1, soc_t = _bracket(soc_grid, soc_clipped_value)
    c_i0, c_i1, c_t = _bracket(c_rate_grid, c_rate_clipped_value)

    raw_entries = [
        (soc_i0, c_i0, (1.0 - soc_t) * (1.0 - c_t)),
        (soc_i1, c_i0, soc_t * (1.0 - c_t)),
        (soc_i0, c_i1, (1.0 - soc_t) * c_t),
        (soc_i1, c_i1, soc_t * c_t),
    ]
    merged: dict[tuple[int, int], float] = {}
    for i, j, weight in raw_entries:
        merged[(i, j)] = merged.get((i, j), 0.0) + float(weight)
    entries = [
        {
            "soc_index": int(i),
            "c_rate_index": int(j),
            "soc": float(soc_grid[i]),
            "c_rate": float(c_rate_grid[j]),
            "weight": float(weight),
        }
        for (i, j), weight in sorted(merged.items())
        if abs(weight) > 1.0e-15
    ]
    return {
        "requested_soc": float(soc),
        "requested_c_rate": float(c_rate),
        "soc": soc_clipped_value,
        "c_rate": c_rate_clipped_value,
        "soc_clipped": bool(soc_clipped_value != float(soc)),
        "c_rate_clipped": bool(c_rate_clipped_value != float(c_rate)),
        "entries": entries,
        "weight_sum": float(sum(entry["weight"] for entry in entries)),
    }


def bilinear_interpolate(table: np.ndarray, weights: dict[str, Any]) -> Any:
    """Apply a bilinear weight record to a 2D table."""

    value = 0.0
    for entry in weights["entries"]:
        value = value + float(entry["weight"]) * table[int(entry["soc_index"]), int(entry["c_rate_index"])]
    return value


def write_lpv_outputs(
    *,
    grid_data: LPVGridData,
    config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Write LPV model arrays, metadata, and a callable facade."""

    model_dir = repo_root / config["output"]["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    dt_s = float(config["discretization"]["dt_s"])
    ad, bd = discretize_rom_grid(grid_data.a, grid_data.b, dt_s)
    npz_path = model_dir / "voltage_lpv_model.npz"
    np.savez_compressed(
        npz_path,
        soc_grid=grid_data.soc_grid,
        c_rate_grid=grid_data.c_rate_grid,
        A=grid_data.a,
        B=grid_data.b,
        C=grid_data.c,
        D=grid_data.d,
        Ad=ad,
        Bd=bd,
        baseline_voltage=grid_data.baseline_voltage,
        nominal_capacity_ah=np.array(grid_data.nominal_capacity_ah, dtype=float),
        dt_s=np.array(dt_s, dtype=float),
        current_bias_filter_tau_s=np.array(
            float(config["online"]["current_bias_filter_tau_s"]),
            dtype=float,
        ),
        rom_paths=grid_data.rom_paths,
        source_frequency_response_paths=grid_data.source_frequency_response_paths,
    )

    local_metadata = []
    for record in grid_data.local_records:
        local_metadata.append(
            {
                "soc": record.soc,
                "c_rate": record.c_rate,
                "rom_path": str(record.rom_path.relative_to(repo_root)),
                "source_frequency_response_dir": str(
                    record.source_frequency_response_dir.relative_to(repo_root)
                ),
                "baseline_voltage_v": record.baseline_voltage,
                "rom_passed_stage4_thresholds": bool(record.metadata["rom"]["passed_thresholds"]),
                "stage4_fit_mean_rel_error": float(
                    record.metadata["rom"]["error_metrics"]["fit_mean_rel_error"]
                ),
                "stage4_fit_max_rel_error": float(
                    record.metadata["rom"]["error_metrics"]["fit_max_rel_error"]
                ),
                "source_event_cutoffs_disabled": bool(
                    (record.metadata.get("source_event_handling") or {}).get(
                        "voltage_cutoff_events_disabled_for_identification",
                        False,
                    )
                ),
            }
        )

    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_rom_dir": config["input"]["rom_dir"],
        "target_output": grid_data.target_output,
        "model_role": "lpv_output_blending_voltage_dynamic_compensator",
        "grid": {
            "soc": [float(item) for item in grid_data.soc_grid],
            "c_rate": [float(item) for item in grid_data.c_rate_grid],
            "workpoint_count": int(grid_data.soc_grid.size * grid_data.c_rate_grid.size),
        },
        "rom": {
            "local_order": int(grid_data.a.shape[2]),
            "state_count_if_all_local_roms_run": int(
                grid_data.soc_grid.size * grid_data.c_rate_grid.size * grid_data.a.shape[2]
            ),
            "output_blending": True,
            "matrix_interpolation": False,
        },
        "baseline": {
            "source": "stage3 response.npz baseline__voltage_terminal values",
            "table_shape": list(grid_data.baseline_voltage.shape),
        },
        "discretization": dict(config["discretization"]),
        "scheduling": dict(config["scheduling"]),
        "online": dict(config["online"]),
        "nominal_capacity_ah": grid_data.nominal_capacity_ah,
        "local_roms": local_metadata,
        "output_files": {
            "model_npz": str(npz_path.relative_to(repo_root)),
            "metadata_json": str((model_dir / "metadata.json").relative_to(repo_root)),
            "model_py": str((model_dir / "model.py").relative_to(repo_root)),
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (model_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")
    return metadata


def load_lpv_model(path: str | Path) -> LPVVoltageModel:
    """Load a saved LPV voltage model directory or NPZ path."""

    base_path = Path(path)
    if base_path.is_dir():
        npz_path = base_path / "voltage_lpv_model.npz"
        metadata_path = base_path / "metadata.json"
    else:
        npz_path = base_path
        metadata_path = base_path.with_name("metadata.json")
    data = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return LPVVoltageModel(
        soc_grid=data["soc_grid"],
        c_rate_grid=data["c_rate_grid"],
        a=data["A"],
        b=data["B"],
        c=data["C"],
        d=data["D"],
        ad=data["Ad"],
        bd=data["Bd"],
        baseline_voltage=data["baseline_voltage"],
        nominal_capacity_ah=float(data["nominal_capacity_ah"]),
        dt_s=float(data["dt_s"]),
        current_bias_filter_tau_s=float(data["current_bias_filter_tau_s"]),
        out_of_bounds=str(metadata["scheduling"]["out_of_bounds"]),
        metadata=metadata,
    )


def validate_lpv_model(
    *,
    model: LPVVoltageModel,
    grid_data: LPVGridData,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run stage 5 numerical validation checks."""

    validation_config = config["validation"]
    floor = float(validation_config["relative_error_floor"])
    grid_abs_errors = []
    grid_rel_errors = []
    for record in grid_data.local_records:
        i = int(np.where(np.isclose(grid_data.soc_grid, record.soc))[0][0])
        j = int(np.where(np.isclose(grid_data.c_rate_grid, record.c_rate))[0][0])
        reference = evaluate_continuous_frequency_response(
            record.validation_omega_rad_s,
            grid_data.a[i, j],
            grid_data.b[i, j],
            grid_data.c[i, j],
            grid_data.d[i, j],
        )
        modeled = model.frequency_response_at(
            record.soc,
            record.c_rate,
            record.validation_omega_rad_s,
        )
        abs_error = np.abs(modeled - reference)
        rel_error = abs_error / np.maximum(np.abs(reference), floor)
        grid_abs_errors.append(float(np.max(abs_error)))
        grid_rel_errors.append(float(np.max(rel_error)))

    weight_checks = _validate_weights(model)
    discrete_pole_max_abs = _max_discrete_pole_abs(model.ad)
    continuity = _continuity_metrics(model, validation_config)
    time_smoke = _time_smoke(model, validation_config)

    max_abs = float(np.max(grid_abs_errors))
    max_rel = float(np.max(grid_rel_errors))
    passed = bool(
        max_abs <= float(validation_config["grid_regression_max_abs_error"])
        and max_rel <= float(validation_config["grid_regression_max_rel_error"])
        and weight_checks["passed"]
        and discrete_pole_max_abs < 1.0
        and continuity["finite"]
        and time_smoke["finite"]
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "passed": passed,
        "grid_regression": {
            "max_abs_error": max_abs,
            "max_rel_error": max_rel,
            "passed": bool(
                max_abs <= float(validation_config["grid_regression_max_abs_error"])
                and max_rel <= float(validation_config["grid_regression_max_rel_error"])
            ),
            "checked_workpoints": len(grid_data.local_records),
        },
        "weights": weight_checks,
        "discrete_poles": {
            "max_abs": discrete_pole_max_abs,
            "passed": bool(discrete_pole_max_abs < 1.0),
        },
        "continuity": continuity,
        "time_smoke": time_smoke,
    }


def write_stage5_reports(
    *,
    validation: dict[str, Any],
    metadata: dict[str, Any],
    config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write JSON and CSV quality reports for the LPV artifact."""

    report_dir = repo_root / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "summary.json"
    csv_path = report_dir / "summary.csv"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "model_metadata": metadata,
        "validation": validation,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    flat = {
        "passed": validation["passed"],
        "grid_regression_max_abs_error": validation["grid_regression"]["max_abs_error"],
        "grid_regression_max_rel_error": validation["grid_regression"]["max_rel_error"],
        "weight_max_sum_error": validation["weights"]["max_weight_sum_error"],
        "discrete_pole_max_abs": validation["discrete_poles"]["max_abs"],
        "continuity_baseline_max_adjacent_diff_v": validation["continuity"][
            "baseline_max_adjacent_diff_v"
        ],
        "continuity_dynamic_response_max_adjacent_abs": validation["continuity"][
            "dynamic_response_max_adjacent_abs"
        ],
        "time_smoke_voltage_min_v": validation["time_smoke"]["voltage_min_v"],
        "time_smoke_voltage_max_v": validation["time_smoke"]["voltage_max_v"],
        "time_smoke_clip_count": validation["time_smoke"]["clip_count"],
        "state_count": metadata["rom"]["state_count_if_all_local_roms_run"],
    }
    pd.DataFrame([flat]).to_csv(csv_path, index=False)
    return csv_path, json_path


def _validate_weights(model: LPVVoltageModel) -> dict[str, Any]:
    soc_points = _grid_with_midpoints(model.soc_grid)
    c_rate_points = _grid_with_midpoints(model.c_rate_grid)
    sum_errors = []
    min_weights = []
    for soc in soc_points:
        for c_rate in c_rate_points:
            weights = model.scheduling_weights(float(soc), float(c_rate))
            sum_errors.append(abs(weights["weight_sum"] - 1.0))
            min_weights.extend(entry["weight"] for entry in weights["entries"])
    max_sum_error = float(np.max(sum_errors))
    min_weight = float(np.min(min_weights))
    return {
        "passed": bool(max_sum_error <= 1.0e-12 and min_weight >= -1.0e-12),
        "checked_points": int(len(soc_points) * len(c_rate_points)),
        "max_weight_sum_error": max_sum_error,
        "min_weight": min_weight,
    }


def _max_discrete_pole_abs(ad: np.ndarray) -> float:
    max_abs = 0.0
    for i in range(ad.shape[0]):
        for j in range(ad.shape[1]):
            poles = np.linalg.eigvals(ad[i, j])
            max_abs = max(max_abs, float(np.max(np.abs(poles))))
    return max_abs


def _continuity_metrics(model: LPVVoltageModel, validation_config: dict[str, Any]) -> dict[str, Any]:
    soc_values = np.linspace(
        model.soc_grid[0],
        model.soc_grid[-1],
        int(validation_config["continuity_soc_samples"]),
    )
    c_rate_values = np.linspace(
        model.c_rate_grid[0],
        model.c_rate_grid[-1],
        int(validation_config["continuity_c_rate_samples"]),
    )
    baseline = np.empty((soc_values.size, c_rate_values.size), dtype=float)
    response_mag = np.empty_like(baseline)
    omega = 2.0 * np.pi * float(validation_config["continuity_frequency_hz"])
    for i, soc in enumerate(soc_values):
        for j, c_rate in enumerate(c_rate_values):
            baseline[i, j] = model.baseline_voltage_at(float(soc), float(c_rate))
            response_mag[i, j] = abs(model.frequency_response_at(float(soc), float(c_rate), omega))
    finite = bool(np.all(np.isfinite(baseline)) and np.all(np.isfinite(response_mag)))
    return {
        "finite": finite,
        "soc_samples": int(soc_values.size),
        "c_rate_samples": int(c_rate_values.size),
        "frequency_hz": float(validation_config["continuity_frequency_hz"]),
        "baseline_max_adjacent_diff_v": _max_adjacent_diff(baseline),
        "dynamic_response_max_adjacent_abs": _max_adjacent_diff(response_mag),
    }


def _time_smoke(model: LPVVoltageModel, validation_config: dict[str, Any]) -> dict[str, Any]:
    smoke = validation_config["time_smoke"]
    model.reset()
    dt = model.dt_s
    soc = float(smoke["initial_soc"])
    currents = []
    for segment in smoke["segments"]:
        count = max(1, int(round(float(segment["duration_s"]) / dt)))
        current = float(segment["c_rate"]) * model.nominal_capacity_ah
        currents.extend([current] * count)
    voltages = []
    state_norms = []
    for current in currents:
        result = model.step(current, soc)
        voltages.append(float(result["voltage_terminal_v"]))
        state_norms.append(float(np.linalg.norm(model.state)))
        soc -= float(current) * dt / (3600.0 * model.nominal_capacity_ah)
    voltages_array = np.asarray(voltages, dtype=float)
    state_norms_array = np.asarray(state_norms, dtype=float)
    return {
        "finite": bool(np.all(np.isfinite(voltages_array)) and np.all(np.isfinite(state_norms_array))),
        "samples": int(voltages_array.size),
        "voltage_min_v": float(np.min(voltages_array)),
        "voltage_max_v": float(np.max(voltages_array)),
        "state_norm_max": float(np.max(state_norms_array)),
        "clip_count": int(model.clip_count),
        "final_soc": float(soc),
    }


def _bracket(grid: np.ndarray, value: float) -> tuple[int, int, float]:
    if value <= grid[0]:
        return 0, 0, 0.0
    if value >= grid[-1]:
        last = grid.size - 1
        return last, last, 0.0
    upper = int(np.searchsorted(grid, value, side="right"))
    lower = upper - 1
    fraction = (float(value) - float(grid[lower])) / float(grid[upper] - grid[lower])
    return lower, upper, float(fraction)


def _grid_with_midpoints(grid: np.ndarray) -> np.ndarray:
    mids = 0.5 * (grid[:-1] + grid[1:])
    return np.sort(np.concatenate([grid, mids]))


def _max_adjacent_diff(values: np.ndarray) -> float:
    diffs = []
    if values.shape[0] > 1:
        diffs.append(np.max(np.abs(np.diff(values, axis=0))))
    if values.shape[1] > 1:
        diffs.append(np.max(np.abs(np.diff(values, axis=1))))
    return float(np.max(diffs)) if diffs else 0.0


def _model_py_source() -> str:
    return '''"""LPV voltage output-blending facade."""

from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.lpv import load_lpv_model


_MODEL = load_lpv_model(HERE)
METADATA = _MODEL.metadata


def load_model():
    """Return a fresh LPV voltage model instance."""

    return load_lpv_model(HERE)


def reset():
    """Reset the shared model instance."""

    return _MODEL.reset()


def step(current_a, soc, dt_s=None):
    """Advance one sample using slow-bias C-rate scheduling by default."""

    return _MODEL.step(current_a=current_a, soc=soc, dt_s=dt_s)


def frequency_response_at(soc, c_rate, omega_rad_s):
    """Return blended current-to-dynamic-voltage frequency response."""

    return _MODEL.frequency_response_at(soc=soc, c_rate=c_rate, omega_rad_s=omega_rad_s)


def baseline_voltage_at(soc, c_rate):
    """Return the interpolated baseline terminal voltage."""

    return _MODEL.baseline_voltage_at(soc=soc, c_rate=c_rate)
'''
