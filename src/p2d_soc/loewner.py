"""Loewner reduced-order modeling utilities."""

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
class WorkpointData:
    """Frequency-response data for one SOC/C-rate work point."""

    source_dir: Path
    metadata: dict[str, Any]
    omega_rad_s: np.ndarray
    response: np.ndarray
    output_name: str

    @property
    def soc(self) -> float:
        return float(self.metadata["workpoint"]["soc"])

    @property
    def c_rate(self) -> float:
        return float(self.metadata["workpoint"]["c_rate"])


@dataclass(frozen=True)
class LoewnerFit:
    """Fitted ROM and diagnostics for a candidate order."""

    order: int
    poles_before: np.ndarray
    poles_after: np.ndarray
    residues: np.ndarray
    d: float
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    error_metrics: dict[str, float]
    stability_reflected: bool
    singular_values: np.ndarray


def discover_workpoints(config: dict[str, Any], repo_root: Path) -> list[Path]:
    """Return metadata files for successful frequency-response work points."""

    source_root = repo_root / config["input"]["frequency_response_dir"]
    return sorted(source_root.glob("soc_*/crate_*/metadata.json"))


def load_workpoint(metadata_path: Path, config: dict[str, Any]) -> WorkpointData:
    """Load one work point and validate it matches stage 4 input requirements."""

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("success"):
        raise ValueError(f"Skipping failed work point: {metadata_path}")
    required_fidelity = config["input"]["required_fidelity"]
    required_profile = config["input"]["required_frequency_profile"]
    if metadata["fidelity"]["name"] != required_fidelity:
        raise ValueError(
            f"{metadata_path} has fidelity {metadata['fidelity']['name']!r}, "
            f"expected {required_fidelity!r}"
        )
    if metadata["frequency_profile"] != required_profile:
        raise ValueError(
            f"{metadata_path} has profile {metadata['frequency_profile']!r}, "
            f"expected {required_profile!r}"
        )

    response_path = metadata_path.parent / "response.npz"
    response_data = np.load(response_path, allow_pickle=False)
    output_name = str(config["input"]["target_output"])
    key = f"H__{output_name}"
    if key not in response_data:
        raise KeyError(f"{response_path} does not contain {key}")
    omega = np.asarray(response_data["omega_rad_s"], dtype=float)
    response = np.asarray(response_data[key], dtype=complex)
    if omega.ndim != 1 or response.ndim != 1 or omega.shape != response.shape:
        raise ValueError(f"Invalid response shape in {response_path}")
    if np.any(omega <= 0) or not np.all(np.isfinite(omega)):
        raise ValueError(f"Invalid omega values in {response_path}")
    if not np.all(np.isfinite(response)):
        raise ValueError(f"Invalid response values in {response_path}")

    return WorkpointData(
        source_dir=metadata_path.parent,
        metadata=metadata,
        omega_rad_s=omega,
        response=response,
        output_name=output_name,
    )


def fit_workpoint(workpoint: WorkpointData, config: dict[str, Any]) -> tuple[LoewnerFit, list[dict[str, Any]]]:
    """Fit scan orders and return the configured export-order ROM."""

    scan_rows = []
    fits: dict[int, LoewnerFit] = {}
    for order in config["loewner"]["scan_orders"]:
        fit = fit_order(workpoint, config, int(order))
        fits[int(order)] = fit
        scan_rows.append(
            {
                "order": int(order),
                "fit_max_rel_error": fit.error_metrics["fit_max_rel_error"],
                "fit_mean_rel_error": fit.error_metrics["fit_mean_rel_error"],
                "all_max_rel_error": fit.error_metrics["all_max_rel_error"],
                "all_mean_rel_error": fit.error_metrics["all_mean_rel_error"],
                "lowest_rel_error": fit.error_metrics["lowest_rel_error"],
                "stable_before": bool(np.all(fit.poles_before.real < 0.0)),
                "stability_reflected": fit.stability_reflected,
            }
        )

    export_order = int(config["loewner"]["export_order"])
    if export_order not in fits:
        raise ValueError(f"export_order={export_order} is not in scan_orders")
    return fits[export_order], scan_rows


def fit_order(workpoint: WorkpointData, config: dict[str, Any], order: int) -> LoewnerFit:
    """Fit a fixed-order stable pole-residue ROM using Loewner poles."""

    drop_count = int(config["loewner"]["drop_lowest_frequency_count"])
    omega = workpoint.omega_rad_s
    response = workpoint.response
    if drop_count < 0 or drop_count >= omega.size - 2:
        raise ValueError("Invalid drop_lowest_frequency_count")

    d = estimate_feedthrough(
        response,
        int(config["loewner"]["feedthrough_high_frequency_points"]),
    )
    fit_omega = omega[drop_count:]
    fit_response = response[drop_count:]
    poles_before, singular_values = loewner_poles(fit_omega, fit_response - d, order)
    poles_after = stabilize_poles(
        poles_before,
        reflect=bool(config["stability"]["reflect_unstable_poles"]),
        stable_real_floor=float(config["stability"]["stable_real_floor"]),
    )
    residues = fit_residues(
        fit_omega=fit_omega,
        fit_response=fit_response,
        poles=poles_after,
        d=d,
    )
    a, b, c = real_state_space_from_poles_residues(
        poles_after,
        residues,
        pair_tolerance=float(config["stability"]["pole_pair_tolerance"]),
    )
    modeled = evaluate_state_space(omega, a, b, c, d)
    error_metrics = compute_error_metrics(
        omega=omega,
        reference=response,
        modeled=modeled,
        drop_count=drop_count,
        relative_error_floor=float(config["loewner"]["relative_error_floor"]),
    )

    return LoewnerFit(
        order=order,
        poles_before=poles_before,
        poles_after=poles_after,
        residues=residues,
        d=d,
        a=a,
        b=b,
        c=c,
        error_metrics=error_metrics,
        stability_reflected=bool(
            np.any(np.abs(poles_before - poles_after) > 1.0e-12)
        ),
        singular_values=singular_values,
    )


def estimate_feedthrough(response: np.ndarray, high_frequency_points: int) -> float:
    """Estimate the real feedthrough from the highest-frequency response values."""

    count = max(1, min(int(high_frequency_points), response.size))
    return float(np.mean(response[-count:].real))


def loewner_poles(
    omega_rad_s: np.ndarray,
    response_minus_d: np.ndarray,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate reduced poles using a scalar Loewner realization."""

    s_pos = 1.0j * omega_rad_s
    s = np.concatenate([s_pos, -s_pos])
    h = np.concatenate([response_minus_d, np.conj(response_minus_d)])
    sort_order = np.argsort(s.imag)
    s = s[sort_order]
    h = h[sort_order]

    left_mask = np.arange(s.size) % 2 == 0
    mu = s[left_mask]
    v = h[left_mask]
    lam = s[~left_mask]
    w = h[~left_mask]
    if order >= min(mu.size, lam.size):
        raise ValueError(
            f"order={order} is too large for {omega_rad_s.size} frequency samples"
        )

    loewner = (v[:, None] - w[None, :]) / (mu[:, None] - lam[None, :])
    shifted = (
        mu[:, None] * v[:, None] - lam[None, :] * w[None, :]
    ) / (mu[:, None] - lam[None, :])

    u, singular_values, vh = linalg.svd(loewner, full_matrices=False)
    ur = u[:, :order]
    vr = vh.conj().T[:, :order]
    e = -ur.conj().T @ loewner @ vr
    a = -ur.conj().T @ shifted @ vr
    standard_a = linalg.solve(e, a)
    return linalg.eigvals(standard_a), singular_values


def stabilize_poles(
    poles: np.ndarray,
    *,
    reflect: bool,
    stable_real_floor: float,
) -> np.ndarray:
    """Reflect non-stable continuous-time poles into the left half-plane."""

    stable = np.array(poles, dtype=complex, copy=True)
    if not reflect:
        return stable
    for index, pole in enumerate(stable):
        if pole.real >= -stable_real_floor:
            stable[index] = complex(-max(abs(pole.real), stable_real_floor), pole.imag)
    return stable


def fit_residues(
    *,
    fit_omega: np.ndarray,
    fit_response: np.ndarray,
    poles: np.ndarray,
    d: float,
) -> np.ndarray:
    """Fit residues for fixed stable poles by least squares."""

    s_pos = 1.0j * fit_omega
    s = np.concatenate([s_pos, -s_pos])
    target = np.concatenate([fit_response - d, np.conj(fit_response - d)])
    basis = np.column_stack([1.0 / (s - pole) for pole in poles])
    residues, *_ = linalg.lstsq(basis, target)
    return residues.astype(complex)


def real_state_space_from_poles_residues(
    poles: np.ndarray,
    residues: np.ndarray,
    *,
    pair_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a stable pole-residue model into real continuous state-space."""

    used = np.zeros(poles.size, dtype=bool)
    a_blocks: list[np.ndarray] = []
    b_blocks: list[np.ndarray] = []
    c_blocks: list[np.ndarray] = []

    for index, pole in enumerate(poles):
        if used[index]:
            continue
        residue = residues[index]
        if abs(pole.imag) <= pair_tolerance:
            used[index] = True
            a_blocks.append(np.array([[pole.real]], dtype=float))
            b_blocks.append(np.array([[1.0]], dtype=float))
            c_blocks.append(np.array([[residue.real]], dtype=float))
            continue

        target = np.conj(pole)
        distances = np.abs(poles - target)
        distances[used] = np.inf
        distances[index] = np.inf
        pair_index = int(np.argmin(distances))
        if not np.isfinite(distances[pair_index]) or distances[pair_index] > pair_tolerance:
            raise ValueError(f"Could not find conjugate pole for {pole}")

        used[index] = True
        used[pair_index] = True
        if pole.imag < 0:
            pole = poles[pair_index]
            residue = residues[pair_index]

        alpha = residue.real
        beta = residue.imag
        a_blocks.append(np.array([[pole.real, pole.imag], [-pole.imag, pole.real]]))
        b_blocks.append(np.array([[1.0], [0.0]]))
        c_blocks.append(np.array([[2.0 * alpha, 2.0 * beta]]))

    a = linalg.block_diag(*a_blocks)
    b = np.vstack(b_blocks)
    c = np.hstack(c_blocks)
    return a.astype(float), b.astype(float), c.astype(float)


def evaluate_state_space(
    omega_rad_s: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: float,
) -> np.ndarray:
    """Evaluate continuous-time state-space frequency response."""

    eye = np.eye(a.shape[0])
    output = []
    for omega in omega_rad_s:
        value = (c @ linalg.solve(1.0j * float(omega) * eye - a, b))[0, 0] + d
        output.append(value)
    return np.asarray(output, dtype=complex)


def compute_error_metrics(
    *,
    omega: np.ndarray,
    reference: np.ndarray,
    modeled: np.ndarray,
    drop_count: int,
    relative_error_floor: float,
) -> dict[str, float]:
    """Compute compact fit and all-frequency error metrics."""

    abs_error = np.abs(modeled - reference)
    rel_error = abs_error / np.maximum(np.abs(reference), relative_error_floor)
    fit_slice = slice(drop_count, None)
    return {
        "all_max_rel_error": float(np.max(rel_error)),
        "all_mean_rel_error": float(np.mean(rel_error)),
        "all_rms_abs_error": float(np.sqrt(np.mean(abs_error**2))),
        "fit_max_rel_error": float(np.max(rel_error[fit_slice])),
        "fit_mean_rel_error": float(np.mean(rel_error[fit_slice])),
        "fit_rms_abs_error": float(np.sqrt(np.mean(abs_error[fit_slice] ** 2))),
        "lowest_rel_error": float(rel_error[0]),
        "lowest_abs_error": float(abs_error[0]),
        "lowest_omega_rad_s": float(omega[0]),
    }


def output_paths(
    *,
    config: dict[str, Any],
    repo_root: Path,
    source_dir: Path,
) -> Path:
    """Map a frequency-response workpoint directory to a ROM output directory."""

    source_root = repo_root / config["input"]["frequency_response_dir"]
    relative = source_dir.relative_to(source_root)
    return repo_root / config["output"]["rom_dir"] / relative


def write_rom_outputs(
    *,
    workpoint: WorkpointData,
    fit: LoewnerFit,
    scan_rows: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Write ROM arrays, metadata, and a lightweight model facade."""

    rom_dir = output_paths(config=config, repo_root=repo_root, source_dir=workpoint.source_dir)
    rom_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rom_dir / "rom.npz",
        A=fit.a,
        B=fit.b,
        C=fit.c,
        D=np.array([[fit.d]], dtype=float),
        poles_before=fit.poles_before,
        poles_after=fit.poles_after,
        residues=fit.residues,
        singular_values=fit.singular_values,
    )

    thresholds = config["quality_thresholds"]
    passed_thresholds = (
        fit.error_metrics["fit_max_rel_error"] <= float(thresholds["fit_max_rel_error"])
        and fit.error_metrics["fit_mean_rel_error"]
        <= float(thresholds["fit_mean_rel_error"])
    )
    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_frequency_response_dir": str(workpoint.source_dir.relative_to(repo_root)),
        "target_output": workpoint.output_name,
        "workpoint": workpoint.metadata["workpoint"],
        "source_frequency_plan": workpoint.metadata["frequency_plan"],
        "source_event_handling": workpoint.metadata.get("event_handling"),
        "rom": {
            "order": int(fit.a.shape[0]),
            "configured_export_order": int(config["loewner"]["export_order"]),
            "feedthrough_d": fit.d,
            "stability_reflected": fit.stability_reflected,
            "poles_before": complex_array_to_records(fit.poles_before),
            "poles_after": complex_array_to_records(fit.poles_after),
            "error_metrics": fit.error_metrics,
            "passed_thresholds": bool(passed_thresholds),
        },
        "scan": scan_rows,
        "output_files": {
            "rom_npz": str((rom_dir / "rom.npz").relative_to(repo_root)),
            "metadata_json": str((rom_dir / "metadata.json").relative_to(repo_root)),
            "model_py": str((rom_dir / "model.py").relative_to(repo_root)),
        },
    }
    (rom_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (rom_dir / "model.py").write_text(_model_py_source(), encoding="utf-8")
    return metadata


def write_reports(
    *,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write stage 4 CSV and JSON summaries."""

    report_dir = repo_root / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": config,
                "row_count": len(rows),
                "failed_threshold_count": int(
                    sum(not bool(row["passed_thresholds"]) for row in rows)
                ),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path


def summary_row(workpoint: WorkpointData, metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten one ROM metadata record for the summary table."""

    metrics = metadata["rom"]["error_metrics"]
    work = metadata["workpoint"]
    return {
        "soc": float(work["soc"]),
        "c_rate": float(work["c_rate"]),
        "order": int(metadata["rom"]["order"]),
        "stability_reflected": bool(metadata["rom"]["stability_reflected"]),
        "passed_thresholds": bool(metadata["rom"]["passed_thresholds"]),
        "fit_max_rel_error": metrics["fit_max_rel_error"],
        "fit_mean_rel_error": metrics["fit_mean_rel_error"],
        "all_max_rel_error": metrics["all_max_rel_error"],
        "all_mean_rel_error": metrics["all_mean_rel_error"],
        "lowest_rel_error": metrics["lowest_rel_error"],
        "feedthrough_d": float(metadata["rom"]["feedthrough_d"]),
        "source_event_cutoffs_disabled": bool(
            (metadata.get("source_event_handling") or {}).get(
                "voltage_cutoff_events_disabled_for_identification",
                False,
            )
        ),
        "rom_metadata": metadata["output_files"]["metadata_json"],
    }


def complex_array_to_records(values: np.ndarray) -> list[dict[str, float]]:
    """Convert complex array to JSON-friendly records."""

    return [
        {"real": float(np.real(value)), "imag": float(np.imag(value))}
        for value in values
    ]


def _model_py_source() -> str:
    return '''"""Loewner ROM facade for one SOC/C-rate work point."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METADATA = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
_DATA = np.load(HERE / "rom.npz", allow_pickle=False)
A = _DATA["A"]
B = _DATA["B"]
C = _DATA["C"]
D = float(_DATA["D"][0, 0])


def frequency_response(omega_rad_s):
    """Return the ROM current-to-voltage response H(jw)."""

    omega = np.asarray(omega_rad_s, dtype=float)
    scalar_input = omega.ndim == 0
    omega_flat = np.atleast_1d(omega)
    if np.any(omega_flat <= 0.0):
        raise ValueError("omega_rad_s must be positive")
    eye = np.eye(A.shape[0])
    values = []
    for item in omega_flat:
        values.append((C @ np.linalg.solve(1j * item * eye - A, B))[0, 0] + D)
    out = np.asarray(values, dtype=complex)
    if scalar_input:
        return out[0]
    return out.reshape(omega.shape)


def voltage_frequency_response(omega_rad_s):
    """Return current-to-terminal-voltage ROM response."""

    return frequency_response(omega_rad_s)
'''

