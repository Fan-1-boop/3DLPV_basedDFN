"""Temperature-scheduled LPV voltage output-blending model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg

from p2d_soc.lpv import (
    discretize_zoh,
    evaluate_continuous_frequency_response,
)


@dataclass(frozen=True)
class ThermalLocalROMRecord:
    """Metadata and arrays for one local temperature/SOC/C-rate voltage ROM."""

    temperature_k: float
    soc: float
    c_rate: float
    metadata_path: Path
    rom_path: Path
    source_frequency_response_dir: Path
    native_order: int
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    baseline_voltage: float
    validation_omega_rad_s: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ThermalLPVGridData:
    """Rectangular temperature/SOC/C-rate grid of continuous local ROMs."""

    temperature_grid_k: np.ndarray
    soc_grid: np.ndarray
    c_rate_grid: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    baseline_voltage: np.ndarray
    nominal_capacity_ah: float
    target_output: str
    local_records: list[ThermalLocalROMRecord]
    rom_paths: np.ndarray
    source_frequency_response_paths: np.ndarray
    native_order: np.ndarray


class ThermalLPVVoltageModel:
    """Discrete-time LPV voltage model scheduled by SOC, C-rate, and temperature."""

    def __init__(
        self,
        *,
        temperature_grid_k: np.ndarray,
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
        temperature_filter_tau_s: float,
        out_of_bounds: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.temperature_grid_k = np.asarray(temperature_grid_k, dtype=float)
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
        self.temperature_filter_tau_s = float(temperature_filter_tau_s)
        self.out_of_bounds = str(out_of_bounds)
        self.metadata = metadata or {}
        self.order = int(self.a.shape[3])
        self.reset()

    def reset(
        self,
        initial_bias_current_a: float | None = None,
        initial_temperature_k: float | None = None,
    ) -> None:
        """Reset local states, current bias, and optional slow temperature state."""

        self.state = np.zeros(
            (
                self.temperature_grid_k.size,
                self.soc_grid.size,
                self.c_rate_grid.size,
                self.order,
            ),
            dtype=float,
        )
        self.bias_current_slow_a = 0.0 if initial_bias_current_a is None else float(initial_bias_current_a)
        self._bias_initialized = initial_bias_current_a is not None
        self.temperature_slow_k = (
            float(self.temperature_grid_k[len(self.temperature_grid_k) // 2])
            if initial_temperature_k is None
            else float(initial_temperature_k)
        )
        self._temperature_initialized = initial_temperature_k is not None
        self.step_count = 0
        self.clip_count = 0
        self.temperature_clip_count = 0

    def step(
        self,
        current_a: float,
        soc: float,
        temperature_k: float,
        dt_s: float | None = None,
    ) -> dict[str, Any]:
        """Advance all local ROM states using slow C-rate and temperature scheduling."""

        dt = self.dt_s if dt_s is None else float(dt_s)
        if dt < 0.0:
            raise ValueError("dt_s must be non-negative")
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

        measured_temperature = float(temperature_k)
        if not self._temperature_initialized:
            self.temperature_slow_k = measured_temperature
            self._temperature_initialized = True
        else:
            tau_t = self.temperature_filter_tau_s
            if tau_t <= 0.0:
                self.temperature_slow_k = measured_temperature
            else:
                alpha_t = dt / (tau_t + dt)
                self.temperature_slow_k += alpha_t * (
                    measured_temperature - self.temperature_slow_k
                )

        actual_c_rate = current / self.nominal_capacity_ah
        scheduled_c_rate = self.bias_current_slow_a / self.nominal_capacity_ah
        delta_current_a = current - self.bias_current_slow_a
        weights = trilinear_weights(
            self.temperature_grid_k,
            self.soc_grid,
            self.c_rate_grid,
            self.temperature_slow_k,
            float(soc),
            scheduled_c_rate,
            out_of_bounds=self.out_of_bounds,
        )
        if weights["soc_clipped"] or weights["c_rate_clipped"] or weights["temperature_clipped"]:
            self.clip_count += 1
        if weights["temperature_clipped"]:
            self.temperature_clip_count += 1

        local_dynamic_voltage = (
            np.einsum("tijon,tijn->tij", self.c, self.state)
            + self.d[:, :, :, 0, 0] * delta_current_a
        )
        dynamic_voltage = trilinear_interpolate(local_dynamic_voltage, weights)
        baseline_voltage = trilinear_interpolate(self.baseline_voltage, weights)
        voltage = float(baseline_voltage + dynamic_voltage)
        self.state = (
            np.einsum("tijmn,tijn->tijm", ad, self.state)
            + bd[:, :, :, :, 0] * delta_current_a
        )
        self.step_count += 1
        return {
            "voltage_terminal_v": voltage,
            "baseline_voltage_v": float(baseline_voltage),
            "dynamic_voltage_v": float(dynamic_voltage),
            "current_a": current,
            "soc": float(soc),
            "temperature_k": measured_temperature,
            "scheduled_temperature_k": float(self.temperature_slow_k),
            "actual_c_rate": float(actual_c_rate),
            "scheduled_c_rate": float(scheduled_c_rate),
            "delta_current_a": float(delta_current_a),
            "bias_current_slow_a": float(self.bias_current_slow_a),
            "weights": weights,
            "clip_count": int(self.clip_count),
            "temperature_clip_count": int(self.temperature_clip_count),
            "step_count": int(self.step_count),
        }

    def baseline_voltage_at(self, soc: float, c_rate: float, temperature_k: float) -> float:
        """Return trilinear baseline terminal voltage."""

        weights = trilinear_weights(
            self.temperature_grid_k,
            self.soc_grid,
            self.c_rate_grid,
            float(temperature_k),
            float(soc),
            float(c_rate),
            out_of_bounds=self.out_of_bounds,
        )
        return float(trilinear_interpolate(self.baseline_voltage, weights))

    def scheduling_weights(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
    ) -> dict[str, Any]:
        """Return trilinear interpolation weights for a scheduling point."""

        return trilinear_weights(
            self.temperature_grid_k,
            self.soc_grid,
            self.c_rate_grid,
            float(temperature_k),
            float(soc),
            float(c_rate),
            out_of_bounds=self.out_of_bounds,
        )

    def frequency_response_at(
        self,
        soc: float,
        c_rate: float,
        temperature_k: float,
        omega_rad_s: np.ndarray | float,
    ) -> np.ndarray | complex:
        """Return blended current-to-dynamic-voltage response."""

        omega = np.asarray(omega_rad_s, dtype=float)
        scalar_input = omega.ndim == 0
        omega_flat = np.atleast_1d(omega)
        if np.any(omega_flat <= 0.0):
            raise ValueError("omega_rad_s must be positive")
        weights = self.scheduling_weights(soc=soc, c_rate=c_rate, temperature_k=temperature_k)
        output = np.zeros(omega_flat.shape, dtype=complex)
        for entry in weights["entries"]:
            t = int(entry["temperature_index"])
            i = int(entry["soc_index"])
            j = int(entry["c_rate_index"])
            output += float(entry["weight"]) * evaluate_continuous_frequency_response(
                omega_flat,
                self.a[t, i, j],
                self.b[t, i, j],
                self.c[t, i, j],
                self.d[t, i, j],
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
        return discretize_thermal_rom_grid(self.a, self.b, dt_s)


def temperature_token(temperature_k: float) -> str:
    """Return the temperature directory token used by stage 11 artifacts."""

    return f"temp_{float(temperature_k):.2f}".replace(".", "p")


def load_thermal_lpv_grid_data(config: dict[str, Any], repo_root: Path) -> ThermalLPVGridData:
    """Load all local thermal ROMs into a rectangular grid."""

    target_output = str(config["input"]["target_output"])
    allow_variable_order = bool(config["input"].get("allow_variable_order", False))
    padding_pole = float(config["input"].get("padding_pole", -1.0))
    temperature_grid = np.asarray(config["scheduling"]["temperature_grid_k"], dtype=float)
    metadata_paths: list[tuple[float, Path]] = []
    for temperature_k in temperature_grid:
        temp_dir = repo_root / config["input"]["rom_root_dir"] / temperature_token(temperature_k)
        metadata_paths.extend(
            (float(temperature_k), metadata_path)
            for metadata_path in sorted(temp_dir.glob("soc_*/crate_*/metadata.json"))
        )
    required_order_setting = config["input"]["required_order"]
    if str(required_order_setting).lower() == "auto":
        if not metadata_paths:
            raise ValueError("No thermal local ROM metadata files found")
        required_order = max(
            int(json.loads(metadata_path.read_text(encoding="utf-8"))["rom"]["order"])
            for _, metadata_path in metadata_paths
        )
    else:
        required_order = int(required_order_setting)
    records = []
    for temperature_k, metadata_path in metadata_paths:
        records.append(
            load_thermal_local_rom(
                metadata_path,
                temperature_k=float(temperature_k),
                target_output=target_output,
                required_order=required_order,
                allow_variable_order=allow_variable_order,
                padding_pole=padding_pole,
                repo_root=repo_root,
            )
        )
    if not records:
        raise ValueError("No thermal local ROM metadata files found")
    soc_grid = np.asarray(sorted({record.soc for record in records}), dtype=float)
    c_rate_grid = np.asarray(sorted({record.c_rate for record in records}), dtype=float)
    if not np.allclose(soc_grid, np.asarray(config["scheduling"]["soc_grid"], dtype=float)):
        raise ValueError("Thermal ROM SOC grid does not match configured grid")
    if not np.allclose(c_rate_grid, np.asarray(config["scheduling"]["c_rate_grid"], dtype=float)):
        raise ValueError("Thermal ROM C-rate grid does not match configured grid")
    capacities = {
        round(float(record.metadata["workpoint"]["nominal_capacity_ah"]), 12)
        for record in records
    }
    if len(capacities) != 1:
        raise ValueError(f"Nominal capacity mismatch across ROMs: {sorted(capacities)}")
    nominal_capacity_ah = float(records[0].metadata["workpoint"]["nominal_capacity_ah"])
    nt = temperature_grid.size
    ns = soc_grid.size
    nc = c_rate_grid.size
    order = required_order
    a = np.full((nt, ns, nc, order, order), np.nan, dtype=float)
    b = np.full((nt, ns, nc, order, 1), np.nan, dtype=float)
    c = np.full((nt, ns, nc, 1, order), np.nan, dtype=float)
    d = np.full((nt, ns, nc, 1, 1), np.nan, dtype=float)
    baseline_voltage = np.full((nt, ns, nc), np.nan, dtype=float)
    rom_paths = np.empty((nt, ns, nc), dtype="<U260")
    source_paths = np.empty((nt, ns, nc), dtype="<U260")
    native_order = np.full((nt, ns, nc), -1, dtype=int)
    temp_index = {round(float(value), 9): index for index, value in enumerate(temperature_grid)}
    soc_index = {float(value): index for index, value in enumerate(soc_grid)}
    c_rate_index = {float(value): index for index, value in enumerate(c_rate_grid)}
    for record in records:
        t = temp_index[round(record.temperature_k, 9)]
        i = soc_index[record.soc]
        j = c_rate_index[record.c_rate]
        a[t, i, j] = record.a
        b[t, i, j] = record.b
        c[t, i, j] = record.c
        d[t, i, j] = record.d
        baseline_voltage[t, i, j] = record.baseline_voltage
        rom_paths[t, i, j] = str(record.rom_path.relative_to(repo_root))
        source_paths[t, i, j] = str(record.source_frequency_response_dir.relative_to(repo_root))
        native_order[t, i, j] = int(record.native_order)
    if len(records) != nt * ns * nc:
        raise ValueError(f"Expected {nt * ns * nc} ROMs, found {len(records)}")
    if not all(np.all(np.isfinite(array)) for array in (a, b, c, d, baseline_voltage)):
        raise ValueError("Thermal ROM grid contains missing or non-finite arrays")
    return ThermalLPVGridData(
        temperature_grid_k=temperature_grid,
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
        native_order=native_order,
    )


def load_thermal_local_rom(
    metadata_path: Path,
    *,
    temperature_k: float,
    target_output: str,
    required_order: int,
    repo_root: Path,
    allow_variable_order: bool = False,
    padding_pole: float = -1.0,
) -> ThermalLocalROMRecord:
    """Load one local thermal Loewner ROM."""

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["target_output"] != target_output:
        raise ValueError(f"{metadata_path} targets {metadata['target_output']}, expected {target_output}")
    native_order = int(metadata["rom"]["order"])
    if allow_variable_order:
        if native_order > required_order:
            raise ValueError(
                f"{metadata_path} has order {native_order}, above configured max {required_order}"
            )
    elif native_order != required_order:
        raise ValueError(f"{metadata_path} has order {native_order}, expected {required_order}")
    rom_path = metadata_path.parent / "rom.npz"
    rom = np.load(rom_path, allow_pickle=False)
    a = np.asarray(rom["A"], dtype=float)
    b = np.asarray(rom["B"], dtype=float)
    c = np.asarray(rom["C"], dtype=float)
    d = np.asarray(rom["D"], dtype=float)
    if allow_variable_order and native_order < required_order:
        a, b, c, d = pad_state_space_order(
            a=a,
            b=b,
            c=c,
            d=d,
            target_order=required_order,
            padding_pole=padding_pole,
        )
    source_dir = repo_root / Path(metadata["source_frequency_response_dir"])
    response = np.load(source_dir / "response.npz", allow_pickle=False)
    baseline_key = f"baseline__{target_output}"
    if baseline_key not in response:
        raise KeyError(f"{source_dir / 'response.npz'} does not contain {baseline_key}")
    return ThermalLocalROMRecord(
        temperature_k=float(temperature_k),
        soc=float(metadata["workpoint"]["soc"]),
        c_rate=float(metadata["workpoint"]["c_rate"]),
        metadata_path=metadata_path,
        rom_path=rom_path,
        source_frequency_response_dir=source_dir,
        native_order=native_order,
        a=a,
        b=b,
        c=c,
        d=d,
        baseline_voltage=float(response[baseline_key]),
        validation_omega_rad_s=np.asarray(response["omega_rad_s"], dtype=float),
        metadata=metadata,
    )


def pad_state_space_order(
    *,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    target_order: int,
    padding_pole: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Embed a lower-order SISO ROM into a stable higher-order realization."""

    native_order = int(a.shape[0])
    target_order = int(target_order)
    if native_order == target_order:
        return a, b, c, d
    if native_order > target_order:
        raise ValueError(f"native_order={native_order} exceeds target_order={target_order}")
    if a.shape != (native_order, native_order) or b.shape != (native_order, 1):
        raise ValueError("Invalid A/B shapes for state-space padding")
    if c.shape != (1, native_order) or d.shape != (1, 1):
        raise ValueError("Invalid C/D shapes for state-space padding")
    padded_a = np.zeros((target_order, target_order), dtype=float)
    padded_b = np.zeros((target_order, 1), dtype=float)
    padded_c = np.zeros((1, target_order), dtype=float)
    padded_a[:native_order, :native_order] = a
    padded_b[:native_order, :] = b
    padded_c[:, :native_order] = c
    if target_order > native_order:
        padded_a[native_order:, native_order:] = np.eye(target_order - native_order) * float(
            padding_pole
        )
    return padded_a, padded_b, padded_c, np.asarray(d, dtype=float)


def discretize_thermal_rom_grid(a: np.ndarray, b: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretize a temperature/SOC/C-rate grid of continuous ROMs."""

    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    nt, ns, nc, order, _ = a.shape
    ad = np.empty_like(a, dtype=float)
    bd = np.empty_like(b, dtype=float)
    for t in range(nt):
        for i in range(ns):
            for j in range(nc):
                ad[t, i, j], bd[t, i, j] = discretize_zoh(a[t, i, j], b[t, i, j], dt_s)
    return ad, bd


def trilinear_weights(
    temperature_grid_k: np.ndarray,
    soc_grid: np.ndarray,
    c_rate_grid: np.ndarray,
    temperature_k: float,
    soc: float,
    c_rate: float,
    *,
    out_of_bounds: str,
) -> dict[str, Any]:
    """Return trilinear interpolation weights and clipping metadata."""

    if out_of_bounds != "clip":
        raise ValueError("Only out_of_bounds='clip' is currently supported")
    temp_clipped = float(np.clip(temperature_k, temperature_grid_k[0], temperature_grid_k[-1]))
    soc_clipped = float(np.clip(soc, soc_grid[0], soc_grid[-1]))
    c_rate_clipped = float(np.clip(c_rate, c_rate_grid[0], c_rate_grid[-1]))
    t0, t1, tt = _bracket(temperature_grid_k, temp_clipped)
    s0, s1, st = _bracket(soc_grid, soc_clipped)
    c0, c1, ct = _bracket(c_rate_grid, c_rate_clipped)
    merged: dict[tuple[int, int, int], float] = {}
    for ti, tw in ((t0, 1.0 - tt), (t1, tt)):
        for si, sw in ((s0, 1.0 - st), (s1, st)):
            for ci, cw in ((c0, 1.0 - ct), (c1, ct)):
                merged[(ti, si, ci)] = merged.get((ti, si, ci), 0.0) + tw * sw * cw
    entries = [
        {
            "temperature_index": int(t),
            "soc_index": int(i),
            "c_rate_index": int(j),
            "temperature_k": float(temperature_grid_k[t]),
            "soc": float(soc_grid[i]),
            "c_rate": float(c_rate_grid[j]),
            "weight": float(weight),
        }
        for (t, i, j), weight in sorted(merged.items())
        if abs(weight) > 1.0e-15
    ]
    return {
        "requested_temperature_k": float(temperature_k),
        "requested_soc": float(soc),
        "requested_c_rate": float(c_rate),
        "temperature_k": temp_clipped,
        "soc": soc_clipped,
        "c_rate": c_rate_clipped,
        "temperature_clipped": bool(temp_clipped != float(temperature_k)),
        "soc_clipped": bool(soc_clipped != float(soc)),
        "c_rate_clipped": bool(c_rate_clipped != float(c_rate)),
        "entries": entries,
        "weight_sum": float(sum(entry["weight"] for entry in entries)),
    }


def trilinear_interpolate(table: np.ndarray, weights: dict[str, Any]) -> Any:
    """Apply trilinear weight records to a 3D table."""

    value = 0.0
    for entry in weights["entries"]:
        value = value + float(entry["weight"]) * table[
            int(entry["temperature_index"]),
            int(entry["soc_index"]),
            int(entry["c_rate_index"]),
        ]
    return value


def write_thermal_lpv_outputs(
    *,
    grid_data: ThermalLPVGridData,
    config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Write thermal LPV arrays, metadata, and callable facade."""

    model_dir = repo_root / config["output"]["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    dt_s = float(config["discretization"]["dt_s"])
    ad, bd = discretize_thermal_rom_grid(grid_data.a, grid_data.b, dt_s)
    npz_path = model_dir / "thermal_voltage_lpv_model.npz"
    np.savez_compressed(
        npz_path,
        temperature_grid_k=grid_data.temperature_grid_k,
        soc_grid=grid_data.soc_grid,
        c_rate_grid=grid_data.c_rate_grid,
        A=grid_data.a,
        B=grid_data.b,
        C=grid_data.c,
        D=grid_data.d,
        Ad=ad,
        Bd=bd,
        baseline_voltage=grid_data.baseline_voltage,
        native_order=grid_data.native_order,
        nominal_capacity_ah=np.array(grid_data.nominal_capacity_ah, dtype=float),
        dt_s=np.array(dt_s, dtype=float),
        current_bias_filter_tau_s=np.array(
            float(config["online"]["current_bias_filter_tau_s"]),
            dtype=float,
        ),
        temperature_filter_tau_s=np.array(
            float(config["online"]["temperature_filter_tau_s"]),
            dtype=float,
        ),
        rom_paths=grid_data.rom_paths,
        source_frequency_response_paths=grid_data.source_frequency_response_paths,
    )
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_rom_dir": config["input"]["rom_root_dir"],
        "target_output": grid_data.target_output,
        "model_role": "thermal_lpv_output_blending_voltage_dynamic_compensator",
        "grid": {
            "temperature_k": [float(item) for item in grid_data.temperature_grid_k],
            "soc": [float(item) for item in grid_data.soc_grid],
            "c_rate": [float(item) for item in grid_data.c_rate_grid],
            "workpoint_count": int(
                grid_data.temperature_grid_k.size
                * grid_data.soc_grid.size
                * grid_data.c_rate_grid.size
            ),
        },
        "rom": {
            "local_order": int(grid_data.a.shape[3]),
            "native_order_min": int(np.min(grid_data.native_order)),
            "native_order_max": int(np.max(grid_data.native_order)),
            "variable_order": bool(np.min(grid_data.native_order) != np.max(grid_data.native_order)),
            "padding_pole": float(config["input"].get("padding_pole", -1.0)),
            "state_count_if_all_local_roms_run": int(
                grid_data.temperature_grid_k.size
                * grid_data.soc_grid.size
                * grid_data.c_rate_grid.size
                * grid_data.a.shape[3]
            ),
            "output_blending": True,
            "matrix_interpolation": False,
        },
        "discretization": dict(config["discretization"]),
        "scheduling": dict(config["scheduling"]),
        "online": dict(config["online"]),
        "nominal_capacity_ah": grid_data.nominal_capacity_ah,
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


def load_thermal_lpv_model(path: str | Path) -> ThermalLPVVoltageModel:
    """Load a saved thermal LPV voltage model directory or NPZ path."""

    base_path = Path(path)
    if base_path.is_dir():
        npz_path = base_path / "thermal_voltage_lpv_model.npz"
        metadata_path = base_path / "metadata.json"
    else:
        npz_path = base_path
        metadata_path = base_path.with_name("metadata.json")
    data = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return ThermalLPVVoltageModel(
        temperature_grid_k=data["temperature_grid_k"],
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
        temperature_filter_tau_s=float(data["temperature_filter_tau_s"]),
        out_of_bounds=str(metadata["scheduling"]["out_of_bounds"]),
        metadata=metadata,
    )


def validate_thermal_lpv_model(
    *,
    model: ThermalLPVVoltageModel,
    grid_data: ThermalLPVGridData,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run compact stage 11 thermal LPV validation checks."""

    validation_config = config["validation"]
    floor = float(validation_config["relative_error_floor"])
    grid_abs_errors = []
    grid_rel_errors = []
    for record in grid_data.local_records:
        reference = evaluate_continuous_frequency_response(
            record.validation_omega_rad_s,
            record.a,
            record.b,
            record.c,
            record.d,
        )
        modeled = model.frequency_response_at(
            soc=record.soc,
            c_rate=record.c_rate,
            temperature_k=record.temperature_k,
            omega_rad_s=record.validation_omega_rad_s,
        )
        abs_error = np.abs(modeled - reference)
        rel_error = abs_error / np.maximum(np.abs(reference), floor)
        grid_abs_errors.append(float(np.max(abs_error)))
        grid_rel_errors.append(float(np.max(rel_error)))
    discrete_pole_max_abs = _max_discrete_pole_abs(model.ad)
    weight_checks = _validate_weights(model)
    max_abs = float(np.max(grid_abs_errors))
    max_rel = float(np.max(grid_rel_errors))
    passed = bool(
        max_abs <= float(validation_config["grid_regression_max_abs_error"])
        and max_rel <= float(validation_config["grid_regression_max_rel_error"])
        and weight_checks["passed"]
        and discrete_pole_max_abs < 1.0
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "passed": passed,
        "finite_arrays": bool(
            all(np.all(np.isfinite(array)) for array in (model.a, model.b, model.c, model.d))
        ),
        "grid_regression": {
            "max_abs_error": max_abs,
            "max_rel_error": max_rel,
            "checked_workpoints": len(grid_data.local_records),
        },
        "weights": weight_checks,
        "discrete_poles": {
            "max_abs": discrete_pole_max_abs,
            "passed": bool(discrete_pole_max_abs < 1.0),
        },
    }


def write_thermal_lpv_reports(
    *,
    validation: dict[str, Any],
    metadata: dict[str, Any],
    config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write stage 11 thermal LPV summary reports."""

    report_dir = repo_root / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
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
    pd.DataFrame(
        [
            {
                "passed": validation["passed"],
                "finite_arrays": validation["finite_arrays"],
                "grid_regression_max_abs_error": validation["grid_regression"][
                    "max_abs_error"
                ],
                "grid_regression_max_rel_error": validation["grid_regression"][
                    "max_rel_error"
                ],
                "discrete_pole_max_abs": validation["discrete_poles"]["max_abs"],
                "weight_max_sum_error": validation["weights"]["max_weight_sum_error"],
                "state_count": metadata["rom"]["state_count_if_all_local_roms_run"],
            }
        ]
    ).to_csv(csv_path, index=False)
    return csv_path, json_path


def _validate_weights(model: ThermalLPVVoltageModel) -> dict[str, Any]:
    temp_points = _grid_with_midpoints(model.temperature_grid_k)
    soc_points = _grid_with_midpoints(model.soc_grid)
    c_rate_points = _grid_with_midpoints(model.c_rate_grid)
    sum_errors = []
    min_weights = []
    for temp in temp_points:
        for soc in soc_points:
            for c_rate in c_rate_points:
                weights = model.scheduling_weights(
                    soc=float(soc),
                    c_rate=float(c_rate),
                    temperature_k=float(temp),
                )
                sum_errors.append(abs(weights["weight_sum"] - 1.0))
                min_weights.extend(entry["weight"] for entry in weights["entries"])
    max_sum_error = float(np.max(sum_errors))
    min_weight = float(np.min(min_weights))
    return {
        "passed": bool(max_sum_error <= 1.0e-12 and min_weight >= -1.0e-12),
        "checked_points": int(len(temp_points) * len(soc_points) * len(c_rate_points)),
        "max_weight_sum_error": max_sum_error,
        "min_weight": min_weight,
    }


def _max_discrete_pole_abs(ad: np.ndarray) -> float:
    max_abs = 0.0
    for index in np.ndindex(ad.shape[:3]):
        poles = np.linalg.eigvals(ad[index])
        max_abs = max(max_abs, float(np.max(np.abs(poles))))
    return max_abs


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


def _model_py_source() -> str:
    return '''"""Thermal LPV voltage output-blending facade."""

from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.thermal_lpv import load_thermal_lpv_model


_MODEL = load_thermal_lpv_model(HERE)
METADATA = _MODEL.metadata


def load_model():
    return load_thermal_lpv_model(HERE)


def reset(initial_bias_current_a=None, initial_temperature_k=None):
    return _MODEL.reset(
        initial_bias_current_a=initial_bias_current_a,
        initial_temperature_k=initial_temperature_k,
    )


def step(current_a, soc, temperature_k, dt_s=None):
    return _MODEL.step(
        current_a=current_a,
        soc=soc,
        temperature_k=temperature_k,
        dt_s=dt_s,
    )


def frequency_response_at(soc, c_rate, temperature_k, omega_rad_s):
    return _MODEL.frequency_response_at(
        soc=soc,
        c_rate=c_rate,
        temperature_k=temperature_k,
        omega_rad_s=omega_rad_s,
    )


def baseline_voltage_at(soc, c_rate, temperature_k):
    return _MODEL.baseline_voltage_at(
        soc=soc,
        c_rate=c_rate,
        temperature_k=temperature_k,
    )
'''
