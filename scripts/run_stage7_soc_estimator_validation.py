"""Run stage 7 SOC observer validation against PyBaMM DFN voltage."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from p2d_soc.baseline import CURRENT_SIGN_CONVENTION
from p2d_soc.lpv import load_lpv_model
from p2d_soc.soc_estimator import LPVSOCObserver, LPVSOCObserverConfig
from p2d_soc.time_domain_validation import (
    ProfileSignal,
    build_profile_signal,
    coulomb_count_soc,
    dfn_solution_to_voltage,
    solve_dfn_profile,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage7_soc_estimator.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", default="all")
    parser.add_argument("--fidelity", default="medium_high")
    parser.add_argument("--solver", default=None)
    parser.add_argument("--initial-error", default="all")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_configs(stage7_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    stage7_config = load_yaml(stage7_path)
    stage6_path = Path(stage7_config["reference"]["stage6_config"])
    if not stage6_path.is_absolute():
        stage6_path = REPO_ROOT / stage6_path
    return stage7_config, load_yaml(stage6_path)


def apply_online_config(lpv_model: Any, stage7_config: dict[str, Any]) -> None:
    """Apply Stage 7 online settings to the LPV voltage model."""

    online_config = stage7_config.get("online", {})
    if "current_bias_filter_tau_s" in online_config:
        lpv_model.current_bias_filter_tau_s = float(
            online_config["current_bias_filter_tau_s"]
        )


def selected_profiles(profile: str, stage6_config: dict[str, Any]) -> list[str]:
    if profile == "all":
        return list(stage6_config["profiles"].keys())
    if profile not in stage6_config["profiles"]:
        raise KeyError(f"Unknown profile {profile!r}")
    return [profile]


def selected_initial_errors(value: str, stage7_config: dict[str, Any]) -> list[float]:
    if value == "all":
        return [float(item) for item in stage7_config["validation"]["initial_soc_errors"]]
    return [float(value)]


def error_tag(initial_error: float) -> str:
    sign = "p" if initial_error >= 0.0 else "m"
    return f"err_{sign}{abs(initial_error):.3f}".replace(".", "p")


def run_profile_validation(
    *,
    profile_name: str,
    initial_errors: list[float],
    stage7_config: dict[str, Any],
    stage6_config: dict[str, Any],
    fidelity_name: str,
    solver_name: str,
) -> list[dict[str, Any]]:
    """Solve one DFN profile once, then run all requested initial SOC offsets."""

    lpv_model_dir = REPO_ROOT / stage7_config["input"]["lpv_model_dir"]
    capacity_model = load_lpv_model(lpv_model_dir)
    apply_online_config(capacity_model, stage7_config)
    dt_s = float(stage6_config["sampling"]["dt_s"])
    signal = build_profile_signal(
        name=profile_name,
        profile_config=stage6_config["profiles"][profile_name],
        dt_s=dt_s,
        nominal_capacity_ah=capacity_model.nominal_capacity_ah,
        rest_c_rate_threshold=float(stage6_config["metrics"]["rest_c_rate_threshold"]),
    )
    solution, dfn_metadata = solve_dfn_profile(
        signal=signal,
        config=stage6_config,
        fidelity_name=fidelity_name,
        solver_name=solver_name,
    )
    if not dfn_metadata["timebase_aligned"]:
        return [
            write_case_failure_metadata(
                profile_name=profile_name,
                fidelity_name=fidelity_name,
                initial_error=initial_error,
                error_type="TimebaseNotAligned",
                error_message="DFN solution stopped before the requested t_eval grid.",
                stage7_config=stage7_config,
                dfn_metadata=dfn_metadata,
            )
            for initial_error in initial_errors
        ]

    measured_voltage = dfn_solution_to_voltage(solution, signal.time_s)
    rows = []
    for initial_error in initial_errors:
        rows.append(
            run_initial_error_case(
                signal=signal,
                measured_voltage_v=measured_voltage,
                dfn_metadata=dfn_metadata,
                initial_error=initial_error,
                stage7_config=stage7_config,
                fidelity_name=fidelity_name,
            )
        )
    return rows


def run_initial_error_case(
    *,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    dfn_metadata: dict[str, Any],
    initial_error: float,
    stage7_config: dict[str, Any],
    fidelity_name: str,
) -> dict[str, Any]:
    """Run one closed-loop SOC observer case and write outputs."""

    data_dir = REPO_ROOT / stage7_config["output"]["data_dir"]
    report_dir = REPO_ROOT / stage7_config["output"]["report_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    tag = error_tag(initial_error)
    csv_path = data_dir / f"{signal.name}_{fidelity_name}_{tag}.csv"
    metadata_path = report_dir / f"{signal.name}_{fidelity_name}_{tag}_metadata.json"
    figure_path = report_dir / f"{signal.name}_{fidelity_name}_{tag}.png"

    lpv_model = load_lpv_model(REPO_ROOT / stage7_config["input"]["lpv_model_dir"])
    apply_online_config(lpv_model, stage7_config)
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    observer = LPVSOCObserver(lpv_model=lpv_model, config=observer_config)
    initial_soc_estimate = float(
        np.clip(
            signal.initial_soc + float(initial_error),
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    open_loop_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=signal.current_a,
            initial_soc=initial_soc_estimate,
            nominal_capacity_ah=lpv_model.nominal_capacity_ah,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    trace = run_observer_trace(
        observer=observer,
        signal=signal,
        measured_voltage_v=measured_voltage_v,
        initial_soc_estimate=initial_soc_estimate,
    )
    metrics = compute_case_metrics(
        signal=signal,
        measured_voltage_v=measured_voltage_v,
        open_loop_soc=open_loop_soc,
        trace=trace,
        initial_soc_estimate=initial_soc_estimate,
        observer_config=observer_config,
        stage7_config=stage7_config,
    )
    frame = build_case_frame(
        signal=signal,
        measured_voltage_v=measured_voltage_v,
        open_loop_soc=open_loop_soc,
        trace=trace,
    )
    frame.to_csv(csv_path, index=False)
    plot_case(
        signal=signal,
        measured_voltage_v=measured_voltage_v,
        open_loop_soc=open_loop_soc,
        trace=trace,
        figure_path=figure_path,
    )

    metadata = {
        "success": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": signal.name,
        "profile_description": signal.description,
        "fidelity": fidelity_name,
        "initial_soc_error_requested": float(initial_error),
        "initial_soc_estimate": initial_soc_estimate,
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "lpv_model_dir": stage7_config["input"]["lpv_model_dir"],
        "observer_config": stage7_config["observer"],
        "online_config": stage7_config.get("online", {}),
        "dfn": dfn_metadata,
        "metrics": metrics,
        "output_files": {
            "csv": str(csv_path.relative_to(REPO_ROOT)),
            "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
            "figure": str(figure_path.relative_to(REPO_ROOT)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_row(metadata)


def run_observer_trace(
    *,
    observer: LPVSOCObserver,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    initial_soc_estimate: float,
) -> dict[str, np.ndarray]:
    """Run the observer over one profile and return vectorized diagnostics."""

    observer.reset(
        initial_soc=initial_soc_estimate,
        initial_current_a=float(signal.current_a[0]),
    )
    sample_dt = float(signal.time_s[1] - signal.time_s[0])
    keys = [
        "soc_hat",
        "soc_pred",
        "soc_correction",
        "voltage_pred_v",
        "measured_voltage_v",
        "voltage_residual_v",
        "filtered_residual_v",
        "baseline_slope_v_per_soc",
        "scheduled_c_rate",
        "actual_c_rate",
        "bias_current_slow_a",
        "delta_current_a",
        "lpv_voltage_baseline_v",
        "lpv_voltage_dynamic_v",
    ]
    bool_keys = ["soc_correction_enabled", "soc_clipped"]
    int_keys = ["lpv_clip_count"]
    values: dict[str, list[Any]] = {key: [] for key in keys + bool_keys + int_keys}
    reasons: list[str] = []

    for index, current in enumerate(signal.current_a):
        dt_s = 0.0 if index == 0 else sample_dt
        result = observer.step(
            current_a=float(current),
            measured_voltage_v=float(measured_voltage_v[index]),
            dt_s=dt_s,
        )
        for key in keys + bool_keys + int_keys:
            values[key].append(result[key])
        reasons.append(str(result["soc_correction_disabled_reason"]))

    trace = {
        key: np.asarray(items, dtype=float)
        for key, items in values.items()
        if key in keys
    }
    for key in bool_keys:
        trace[key] = np.asarray(values[key], dtype=bool)
    for key in int_keys:
        trace[key] = np.asarray(values[key], dtype=int)
    trace["soc_correction_disabled_reason"] = np.asarray(reasons, dtype="<U64")
    return trace


def compute_case_metrics(
    *,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    trace: dict[str, np.ndarray],
    initial_soc_estimate: float,
    observer_config: LPVSOCObserverConfig,
    stage7_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute SOC and voltage validation metrics for one observer run."""

    closed_loop_soc = trace["soc_hat"]
    open_loop_error = open_loop_soc - signal.soc
    closed_loop_error = closed_loop_soc - signal.soc
    voltage_residual = trace["voltage_residual_v"]
    abs_open_final = abs(float(open_loop_error[-1]))
    abs_closed_final = abs(float(closed_loop_error[-1]))
    reduction = (abs_open_final - abs_closed_final) / max(abs_open_final, 1.0e-12)
    finite_arrays = [
        open_loop_soc,
        closed_loop_soc,
        trace["voltage_pred_v"],
        voltage_residual,
        trace["baseline_slope_v_per_soc"],
    ]
    validation_config = stage7_config["validation"]
    warning_flags = {
        "voltage_rmse_over_limit": bool(
            rmse(voltage_residual) > float(validation_config["voltage_rmse_warn_v"])
        ),
        "max_voltage_residual_over_limit": bool(
            np.max(np.abs(voltage_residual))
            > float(validation_config["max_abs_voltage_residual_warn_v"])
        ),
        "soc_out_of_bounds": bool(
            np.any(closed_loop_soc < observer_config.soc_min)
            or np.any(closed_loop_soc > observer_config.soc_max)
        ),
        "nonfinite_output": bool(not all(np.all(np.isfinite(item)) for item in finite_arrays)),
    }
    improved = bool(abs_closed_final < abs_open_final)
    metrics = {
        "initial_soc_error": float(initial_soc_estimate - signal.soc[0]),
        "final_soc_error_open_loop": float(open_loop_error[-1]),
        "final_soc_error_closed_loop": float(closed_loop_error[-1]),
        "mean_abs_soc_error_open_loop": float(np.mean(np.abs(open_loop_error))),
        "mean_abs_soc_error_closed_loop": float(np.mean(np.abs(closed_loop_error))),
        "soc_error_reduction_fraction": float(reduction),
        "soc_error_improved": improved,
        "voltage_rmse_v": rmse(voltage_residual),
        "max_abs_voltage_residual_v": float(np.max(np.abs(voltage_residual))),
        "mean_abs_voltage_residual_v": float(np.mean(np.abs(voltage_residual))),
        "median_abs_baseline_slope_v_per_soc": float(
            np.median(np.abs(trace["baseline_slope_v_per_soc"]))
        ),
        "correction_disabled_fraction": float(
            np.mean(np.logical_not(trace["soc_correction_enabled"]))
        ),
        "lpv_clip_count": int(trace["lpv_clip_count"][-1]),
        "soc_min": float(np.min(closed_loop_soc)),
        "soc_max": float(np.max(closed_loop_soc)),
        "warning_flags": warning_flags,
        "warning": bool(any(warning_flags.values())),
    }
    metrics["diagnostic_reason"] = diagnostic_reason(
        profile_name=signal.name,
        metrics=metrics,
        observer_config=observer_config,
        stage7_config=stage7_config,
    )
    return metrics


def diagnostic_reason(
    *,
    profile_name: str,
    metrics: dict[str, Any],
    observer_config: LPVSOCObserverConfig,
    stage7_config: dict[str, Any],
) -> str:
    if metrics["soc_error_improved"]:
        return "improved"
    if (
        metrics["median_abs_baseline_slope_v_per_soc"]
        < 1.5 * observer_config.min_abs_slope_v_per_soc
        or metrics["correction_disabled_fraction"] > 0.5
    ):
        return "low_observability_or_correction_disabled"
    if metrics["voltage_rmse_v"] > float(stage7_config["validation"]["voltage_rmse_warn_v"]):
        return "lpv_voltage_error_dominant"
    if profile_name == "offgrid_dynamic":
        return "dynamic_boundary_condition"
    return "correction_gain_tuning_needed"


def rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def build_case_frame(
    *,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    trace: dict[str, np.ndarray],
) -> pd.DataFrame:
    payload: dict[str, Any] = {
        "time_s": signal.time_s,
        "current_a": signal.current_a,
        "c_rate": signal.c_rate,
        "true_soc": signal.soc,
        "open_loop_soc": open_loop_soc,
        "closed_loop_soc": trace["soc_hat"],
        "soc_error_open_loop": open_loop_soc - signal.soc,
        "soc_error_closed_loop": trace["soc_hat"] - signal.soc,
        "measured_voltage_v": measured_voltage_v,
    }
    for key, values in trace.items():
        payload[f"observer_{key}"] = values
    return pd.DataFrame(payload)


def plot_case(
    *,
    signal: ProfileSignal,
    measured_voltage_v: np.ndarray,
    open_loop_soc: np.ndarray,
    trace: dict[str, np.ndarray],
    figure_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    time_min = signal.time_s / 60.0
    axes[0].plot(time_min, signal.soc, label="True SOC", color="#111111")
    axes[0].plot(time_min, open_loop_soc, label="Open loop", color="#d62728", alpha=0.85)
    axes[0].plot(time_min, trace["soc_hat"], label="Closed loop", color="#2ca02c", alpha=0.85)
    axes[1].plot(
        time_min,
        measured_voltage_v - trace["voltage_pred_v"],
        label="Voltage residual",
        color="#1f77b4",
    )
    axes[1].plot(
        time_min,
        trace["filtered_residual_v"],
        label="Filtered residual",
        color="#9467bd",
        alpha=0.85,
    )
    axes[2].step(time_min, signal.c_rate, where="post", label="Current", color="#111111")
    axes[0].set_ylabel("SOC")
    axes[1].set_ylabel("Voltage [V]")
    axes[2].set_ylabel("C-rate")
    axes[2].set_xlabel("Time [min]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
    fig.suptitle(f"Stage 7 SOC observer - {signal.name}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def write_case_failure_metadata(
    *,
    profile_name: str,
    fidelity_name: str,
    initial_error: float,
    error_type: str,
    error_message: str,
    stage7_config: dict[str, Any],
    dfn_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report_dir = REPO_ROOT / stage7_config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    tag = error_tag(initial_error)
    metadata_path = report_dir / f"{profile_name}_{fidelity_name}_{tag}_metadata.json"
    metadata = {
        "success": False,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile_name,
        "fidelity": fidelity_name,
        "initial_soc_error_requested": float(initial_error),
        "error_type": error_type,
        "error_message": error_message,
        "dfn": dfn_metadata or {},
        "output_files": {
            "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_row(metadata)


def summary_row(metadata: dict[str, Any]) -> dict[str, Any]:
    base = {
        "profile": metadata["profile"],
        "success": bool(metadata["success"]),
        "fidelity": metadata.get("fidelity"),
        "initial_soc_error_requested": metadata.get("initial_soc_error_requested"),
        "initial_soc_estimate": metadata.get("initial_soc_estimate"),
        "voltage_limit_event_hit": bool(metadata.get("dfn", {}).get("voltage_limit_event_hit", False)),
        "timebase_aligned": bool(metadata.get("dfn", {}).get("timebase_aligned", False)),
        "metadata_json": metadata.get("output_files", {}).get("metadata_json"),
    }
    if not metadata["success"]:
        return {
            **base,
            "error_type": metadata.get("error_type"),
            "error_message": metadata.get("error_message"),
        }
    metrics = metadata["metrics"]
    return {
        **base,
        "initial_soc_error": metrics["initial_soc_error"],
        "final_soc_error_open_loop": metrics["final_soc_error_open_loop"],
        "final_soc_error_closed_loop": metrics["final_soc_error_closed_loop"],
        "mean_abs_soc_error_open_loop": metrics["mean_abs_soc_error_open_loop"],
        "mean_abs_soc_error_closed_loop": metrics["mean_abs_soc_error_closed_loop"],
        "soc_error_reduction_fraction": metrics["soc_error_reduction_fraction"],
        "soc_error_improved": metrics["soc_error_improved"],
        "voltage_rmse_v": metrics["voltage_rmse_v"],
        "max_abs_voltage_residual_v": metrics["max_abs_voltage_residual_v"],
        "correction_disabled_fraction": metrics["correction_disabled_fraction"],
        "lpv_clip_count": metrics["lpv_clip_count"],
        "soc_min": metrics["soc_min"],
        "soc_max": metrics["soc_max"],
        "warning": metrics["warning"],
        "diagnostic_reason": metrics["diagnostic_reason"],
    }


def write_summary_reports(
    *,
    rows: list[dict[str, Any]],
    stage7_config: dict[str, Any],
) -> tuple[Path, Path]:
    report_dir = REPO_ROOT / stage7_config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    json_path = report_dir / "summary.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    successful = frame[frame["success"] == True] if not frame.empty else frame
    if successful.empty:
        acceptance = {
            "passed": False,
            "successful_case_count": 0,
            "improved_case_count": 0,
            "median_reduction_fraction": None,
        }
    else:
        improved_count = int(successful["soc_error_improved"].fillna(False).sum())
        required = min(
            int(stage7_config["validation"]["improvement_required_cases"]),
            int(len(successful)),
        )
        median_reduction = float(successful["soc_error_reduction_fraction"].median())
        acceptance = {
            "passed": bool(
                improved_count >= required
                and median_reduction
                >= float(stage7_config["validation"]["median_reduction_fraction_min"])
            ),
            "successful_case_count": int(len(successful)),
            "improved_case_count": improved_count,
            "improvement_required_cases": required,
            "median_reduction_fraction": median_reduction,
            "median_reduction_fraction_min": float(
                stage7_config["validation"]["median_reduction_fraction_min"]
            ),
        }
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": stage7_config,
                "acceptance": acceptance,
                "row_count": len(rows),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path


def main() -> int:
    args = parse_args()
    stage7_config, stage6_config = load_configs(args.config)
    solver_name = args.solver or str(stage6_config["solver"]["default"])
    profiles = selected_profiles(args.profile, stage6_config)
    initial_errors = selected_initial_errors(args.initial_error, stage7_config)

    rows = []
    results = []
    for profile_name in profiles:
        print(
            "Running stage 7 SOC observer validation: "
            f"profile={profile_name}, fidelity={args.fidelity}, "
            f"solver={solver_name}, initial_errors={initial_errors}"
        )
        try:
            profile_rows = run_profile_validation(
                profile_name=profile_name,
                initial_errors=initial_errors,
                stage7_config=stage7_config,
                stage6_config=stage6_config,
                fidelity_name=args.fidelity,
                solver_name=solver_name,
            )
            rows.extend(profile_rows)
            for row in profile_rows:
                results.append(
                    {
                        "profile": row["profile"],
                        "initial_soc_error_requested": row.get(
                            "initial_soc_error_requested"
                        ),
                        "success": bool(row["success"]),
                        "soc_error_reduction_fraction": row.get(
                            "soc_error_reduction_fraction"
                        ),
                        "soc_error_improved": row.get("soc_error_improved"),
                        "metadata": row.get("metadata_json"),
                    }
                )
            print(f"Completed profile={profile_name}, cases={len(profile_rows)}")
        except Exception as exc:
            print(f"Failed profile={profile_name}: {type(exc).__name__}: {exc}")
            if args.fail_fast:
                raise
            for initial_error in initial_errors:
                row = write_case_failure_metadata(
                    profile_name=profile_name,
                    fidelity_name=args.fidelity,
                    initial_error=initial_error,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    stage7_config=stage7_config,
                )
                rows.append(row)
                results.append(row)

    csv_path, json_path = write_summary_reports(rows=rows, stage7_config=stage7_config)
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "results": results,
                "acceptance": summary["acceptance"],
                "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": str(json_path.relative_to(REPO_ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    failed = [item for item in results if not item.get("success")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
