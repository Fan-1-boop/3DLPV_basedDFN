"""Stage 18 mainline-only multi-condition capability validation."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybamm

from p2d_soc.soc_estimator import LPVSOCObserverConfig, ThermalLPVSOCObserver
from p2d_soc.stage12c_wide_soc_benchmark import (
    WideBenchmarkCase,
    apply_online_settings,
    apply_voltage_noise,
    build_signal,
    compute_metrics,
    finite_nanmax,
    json_sanitize,
    load_or_build_truth,
    markdown_table,
    nanmedian,
    relpath,
    run_thermal_observer_trace,
    temperature_tag,
    write_case_trace,
)
from p2d_soc.thermal_lpv import load_thermal_lpv_model
from p2d_soc.time_domain_validation import coulomb_count_soc


MAINLINE_METHOD = "thermal_voltage_observer"
DEFAULT_DISPLAY_NAME = "三维热LPV电压模型 + 电压残差校正"
SUITE_LABELS = {
    "operating_map": "基础多工况",
    "initial_error_convergence": "初始误差收敛",
    "sensor_bias": "传感器扰动",
    "temperature_bias": "温度观测偏差",
    "aging_stress": "老化失配",
}
PROFILE_LABELS = {
    "hppc_validation": "HPPC脉冲",
    "dst_like_dynamic": "DST动态",
    "fuds_like_dynamic": "FUDS动态",
    "udds_like_mild": "UDDS轻载",
    "constant_1c_discharge": "恒1C放电",
    "mixed_charge_discharge": "混合充放电",
    "low_soc_high_current": "低SOC大电流",
    "high_soc_charge": "高SOC充电",
    "mid_soc_pulse": "中SOC脉冲",
    "offgrid_dynamic": "离网动态",
    "low_soc_discharge": "低SOC放电",
    "high_soc_mild_charge": "高SOC轻充",
}


def build_capability_cases(
    *,
    config: dict[str, Any],
    run_set: str,
    suite: str = "all",
    profile: str = "all",
    temperature_c: str = "all",
    fidelity_override: str | None = None,
    solver_override: str | None = None,
) -> list[WideBenchmarkCase]:
    """Expand Stage 18 validation suites into concrete cases."""

    run_config = config["benchmark"][run_set]
    fidelity_name = str(fidelity_override or run_config["fidelity"])
    solver_name = str(solver_override or run_config["solver"])
    suite_names = select_strings(suite, run_config["suites"])
    cases: list[WideBenchmarkCase] = []
    profile_matched = profile == "all"

    for suite_name in suite_names:
        suite_config = run_config[suite_name]
        profiles = select_profiles(profile, suite_config["profiles"])
        if profiles:
            profile_matched = True
        temperatures = select_floats(temperature_c, suite_config["temperature_c"])
        initial_errors = [float(item) for item in suite_config.get("initial_soc_errors", [0.0])]

        if suite_name in {"operating_map", "initial_error_convergence"}:
            for profile_name in profiles:
                for temp_c in temperatures:
                    for initial_error in initial_errors:
                        cases.append(
                            base_case(
                                suite=suite_name,
                                profile_name=profile_name,
                                temperature_c=temp_c,
                                initial_soc_error=initial_error,
                                fidelity_name=fidelity_name,
                                solver_name=solver_name,
                            )
                        )
        elif suite_name == "sensor_bias":
            for profile_name in profiles:
                for temp_c in temperatures:
                    for initial_error in initial_errors:
                        for voltage_noise in suite_config["voltage_noise_std_v"]:
                            for current_bias in suite_config["current_bias_c_rate"]:
                                cases.append(
                                    base_case(
                                        suite=suite_name,
                                        profile_name=profile_name,
                                        temperature_c=temp_c,
                                        initial_soc_error=initial_error,
                                        voltage_noise_std_v=float(voltage_noise),
                                        current_bias_c_rate=float(current_bias),
                                        fidelity_name=fidelity_name,
                                        solver_name=solver_name,
                                    )
                                )
        elif suite_name == "temperature_bias":
            for profile_name in profiles:
                for temp_c in temperatures:
                    for initial_error in initial_errors:
                        for temperature_bias in suite_config["observer_temperature_bias_k"]:
                            cases.append(
                                base_case(
                                    suite=suite_name,
                                    profile_name=profile_name,
                                    temperature_c=temp_c,
                                    initial_soc_error=initial_error,
                                    observer_temperature_bias_k=float(temperature_bias),
                                    fidelity_name=fidelity_name,
                                    solver_name=solver_name,
                                )
                            )
        elif suite_name == "aging_stress":
            for profile_name in profiles:
                for temp_c in temperatures:
                    for initial_error in initial_errors:
                        for capacity_scale in suite_config["capacity_scale"]:
                            for lli_offset in suite_config["lli_initial_soc_offset"]:
                                for resistance_scale in suite_config["resistance_scale"]:
                                    cases.append(
                                        base_case(
                                            suite=suite_name,
                                            profile_name=profile_name,
                                            temperature_c=temp_c,
                                            initial_soc_error=initial_error,
                                            capacity_scale=float(capacity_scale),
                                            lli_initial_soc_offset=float(lli_offset),
                                            resistance_scale=float(resistance_scale),
                                            fidelity_name=fidelity_name,
                                            solver_name=solver_name,
                                        )
                                    )
        else:
            raise KeyError(f"Unsupported Stage 18 suite: {suite_name}")

    if not profile_matched:
        raise KeyError(f"Profile {profile!r} is not configured for selected Stage 18 suites")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        duplicates = sorted({case_id for case_id in case_ids if case_ids.count(case_id) > 1})
        raise ValueError(f"Duplicate Stage 18 case ids: {duplicates}")
    return cases


def base_case(
    *,
    suite: str,
    profile_name: str,
    temperature_c: float,
    initial_soc_error: float,
    fidelity_name: str,
    solver_name: str,
    observer_temperature_bias_k: float = 0.0,
    voltage_noise_std_v: float = 0.0,
    current_bias_c_rate: float = 0.0,
    capacity_scale: float = 1.0,
    lli_initial_soc_offset: float = 0.0,
    resistance_scale: float = 1.0,
) -> WideBenchmarkCase:
    return WideBenchmarkCase(
        suite=suite,
        profile_name=profile_name,
        temperature_c=float(temperature_c),
        initial_soc_error=float(initial_soc_error),
        observer_temperature_bias_k=float(observer_temperature_bias_k),
        voltage_noise_std_v=float(voltage_noise_std_v),
        current_bias_c_rate=float(current_bias_c_rate),
        capacity_scale=float(capacity_scale),
        lli_initial_soc_offset=float(lli_initial_soc_offset),
        resistance_scale=float(resistance_scale),
        fidelity_name=str(fidelity_name),
        solver_name=str(solver_name),
    )


def run_mainline_capability_validation(
    *,
    cases: list[WideBenchmarkCase],
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    repo_root: Path,
    run_set: str,
    write_trace: bool,
    write_figures: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    """Run Stage 18 and write single-method CSV, JSON, markdown, and figures."""

    if str(config.get("method", MAINLINE_METHOD)) != MAINLINE_METHOD:
        raise ValueError("Stage 18 is mainline-only and only supports thermal_voltage_observer")
    paths = output_paths(config=config, repo_root=repo_root, run_set=run_set)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    parameter_values = pybamm.ParameterValues(str(stage10_config["parameter_set"]))
    nominal_capacity_ah = float(parameter_values["Nominal cell capacity [A.h]"])
    rows: list[dict[str, Any]] = []
    trace_paths: dict[str, Path] = {}

    for case in cases:
        print(f"Running stage 18 case: {case.case_id}")
        try:
            row, trace_path = run_mainline_case(
                case=case,
                config=config,
                stage10_config=stage10_config,
                stage7_config=stage7_config,
                nominal_capacity_ah=nominal_capacity_ah,
                repo_root=repo_root,
                data_dir=paths["data_dir"],
                report_dir=paths["report_dir"],
                write_trace=write_trace,
            )
            rows.append(row)
            if trace_path is not None:
                trace_paths[case.case_id] = trace_path
        except Exception as exc:
            print(f"Failed Stage 18 case {case.case_id}: {type(exc).__name__}: {exc}")
            if fail_fast:
                raise
            rows.append(
                {
                    "case_id": case.case_id,
                    "suite": case.suite,
                    "suite_label": suite_label(case.suite),
                    "profile": case.profile_name,
                    "profile_label": profile_label(case.profile_name),
                    "method": MAINLINE_METHOD,
                    "method_display_name": display_name(config),
                    "success": False,
                    "fidelity": case.fidelity_name,
                    "truth_temperature_c": float(case.temperature_c),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    frame = pd.DataFrame(rows)
    csv_path = paths["report_dir"] / "summary.csv"
    frame.to_csv(csv_path, index=False)

    figure_paths: dict[str, list[Path]] = {"summary": [], "trace": []}
    if write_figures and not frame.empty:
        figure_paths["summary"] = write_summary_figures(
            rows=frame,
            figure_dir=paths["figure_dir"],
            config=config,
        )
        if write_trace:
            figure_paths["trace"] = write_trace_figures(
                cases=cases,
                rows=frame,
                trace_paths=trace_paths,
                figure_dir=paths["figure_dir"] / "traces",
                config=config,
                run_set=run_set,
            )

    suite_summary, profile_summary, gate_summary = build_summaries(frame, config=config)
    report_path = write_markdown_report(
        rows=frame,
        suite_summary=suite_summary,
        profile_summary=profile_summary,
        gate_summary=gate_summary,
        figure_paths=figure_paths,
        config=config,
        report_dir=paths["report_dir"],
        run_set=run_set,
    )
    json_path = paths["report_dir"] / "summary.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_set": run_set,
        "method": MAINLINE_METHOD,
        "method_display_name": display_name(config),
        "row_count": int(len(rows)),
        "case_count": int(len(cases)),
        "failed_case_count": int(sum(not bool(row.get("success", False)) for row in rows)),
        "suite_summary": suite_summary,
        "profile_summary": profile_summary,
        "gate_summary": gate_summary,
        "config": config,
        "output_files": {
            "summary_csv": relpath(csv_path, repo_root),
            "summary_json": relpath(json_path, repo_root),
            "capability_report": relpath(report_path, repo_root),
            "summary_figures": [relpath(path, repo_root) for path in figure_paths["summary"]],
            "trace_figures": [relpath(path, repo_root) for path in figure_paths["trace"]],
        },
        "rows": rows,
    }
    json_path.write_text(
        json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "summary_csv": relpath(csv_path, repo_root),
        "summary_json": relpath(json_path, repo_root),
        "capability_report": relpath(report_path, repo_root),
        "row_count": int(len(rows)),
        "case_count": int(len(cases)),
        "failed_case_count": int(sum(not bool(row.get("success", False)) for row in rows)),
        "summary_figure_count": len(figure_paths["summary"]),
        "trace_figure_count": len(figure_paths["trace"]),
    }


def run_mainline_case(
    *,
    case: WideBenchmarkCase,
    config: dict[str, Any],
    stage10_config: dict[str, Any],
    stage7_config: dict[str, Any],
    nominal_capacity_ah: float,
    repo_root: Path,
    data_dir: Path,
    report_dir: Path,
    write_trace: bool,
) -> tuple[dict[str, Any], Path | None]:
    """Run one Stage 18 case with the mainline observer only."""

    signal = build_signal(
        profile_name=case.profile_name,
        config=config,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    cache_seed_source = seed_truth_cache_from_sources(
        case=case,
        signal_time_s=signal.time_s,
        config=config,
        repo_root=repo_root,
        data_dir=data_dir,
        report_dir=report_dir,
    )
    truth = load_or_build_truth(
        case=case,
        signal=signal,
        config=config,
        stage10_config=stage10_config,
        stage7_config=stage7_config,
        repo_root=repo_root,
        data_dir=data_dir,
        report_dir=report_dir,
        nominal_capacity_ah=nominal_capacity_ah,
    )
    observer_config = LPVSOCObserverConfig.from_dict(stage7_config["observer"])
    initial_soc_estimate = float(
        np.clip(
            signal.initial_soc + case.initial_soc_error,
            observer_config.soc_min,
            observer_config.soc_max,
        )
    )
    observer_current_a = signal.current_a + case.current_bias_c_rate * nominal_capacity_ah
    observer_c_rate = observer_current_a / nominal_capacity_ah
    measured_voltage_v = apply_voltage_noise(
        voltage_v=truth["measured_voltage_v"],
        case=case,
        seed=int(config["truth"]["noise_seed"]),
    )
    observer_temperature_k = truth["cell_temperature_k"] + case.observer_temperature_bias_k
    open_loop_soc = np.clip(
        coulomb_count_soc(
            time_s=signal.time_s,
            current_a=observer_current_a,
            initial_soc=initial_soc_estimate,
            nominal_capacity_ah=nominal_capacity_ah * observer_config.capacity_scale,
        ),
        observer_config.soc_min,
        observer_config.soc_max,
    )
    thermal_model = load_thermal_lpv_model(repo_root / config["input"]["thermal_lpv_model_dir"])
    apply_online_settings(thermal_model, stage7_config, config)
    trace = run_thermal_observer_trace(
        observer=ThermalLPVSOCObserver(
            thermal_lpv_model=thermal_model,
            config=observer_config,
        ),
        time_s=signal.time_s,
        current_a=observer_current_a,
        measured_voltage_v=measured_voltage_v,
        temperature_k=observer_temperature_k,
        initial_soc_estimate=initial_soc_estimate,
    )
    trace_path = None
    if write_trace:
        trace_path = write_case_trace(
            case=case,
            signal=signal,
            truth=truth,
            observer_current_a=observer_current_a,
            observer_c_rate=observer_c_rate,
            observer_temperature_k=observer_temperature_k,
            measured_voltage_v=measured_voltage_v,
            open_loop_soc=open_loop_soc,
            traces={MAINLINE_METHOD: trace},
            data_dir=data_dir,
        )

    metrics = strip_non_mainline_diagnostics(
        compute_metrics(
            true_soc=truth["true_soc"],
            nominal_soc=signal.soc,
            measured_voltage_v=measured_voltage_v,
            open_loop_soc=open_loop_soc,
            trace=trace,
            observer_config=observer_config,
            config=config,
        )
    )
    extras = additional_metrics(
        time_s=signal.time_s,
        true_soc=truth["true_soc"],
        measured_voltage_v=measured_voltage_v,
        trace=trace,
    )
    row = {
        "case_id": case.case_id,
        "suite": case.suite,
        "suite_label": suite_label(case.suite),
        "profile": case.profile_name,
        "profile_label": profile_label(case.profile_name),
        "method": MAINLINE_METHOD,
        "method_display_name": display_name(config),
        "success": True,
        "fidelity": case.fidelity_name,
        "solver": case.solver_name,
        "truth_source": truth["truth_source"],
        "cache_seed_source": cache_seed_source,
        "fresh_truth_type": config["truth"]["fresh_type"],
        "aging_truth_type": config["truth"]["aging_type"] if case.suite == "aging_stress" else "",
        "truth_temperature_c": float(case.temperature_c),
        "truth_temperature_k": float(case.temperature_k),
        "observer_temperature_bias_k": float(case.observer_temperature_bias_k),
        "voltage_noise_std_v": float(case.voltage_noise_std_v),
        "current_bias_c_rate": float(case.current_bias_c_rate),
        "capacity_scale": float(case.capacity_scale),
        "lli_initial_soc_offset": float(case.lli_initial_soc_offset),
        "resistance_scale": float(case.resistance_scale),
        "initial_soc_error_requested": float(case.initial_soc_error),
        "initial_soc_estimate": float(initial_soc_estimate),
        "true_initial_soc": float(truth["true_soc"][0]),
        "nominal_initial_soc": float(signal.soc[0]),
        "voltage_limit_event_hit": bool(truth["metadata"].get("voltage_limit_event_hit", False)),
        "temperature_min_k": float(np.min(truth["cell_temperature_k"])),
        "temperature_max_k": float(np.max(truth["cell_temperature_k"])),
        "temperature_rise_k": float(np.max(truth["cell_temperature_k"]) - case.temperature_k),
        "trace_csv": relpath(trace_path, repo_root) if trace_path else "",
        **metrics,
        **extras,
    }
    return row, trace_path


def strip_non_mainline_diagnostics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Remove inert ECM/EKF diagnostic fields from the mainline-only report surface."""

    cleaned = dict(metrics)
    for key in (
        "ecm_parameter_clip_count",
        "ekf_max_cov_trace",
        "ekf_diverged",
        "ekf_fallback_count",
        "ekf_max_abs_voltage_bias_v",
    ):
        cleaned.pop(key, None)
    if "warning_flags_json" in cleaned:
        flags = json.loads(str(cleaned["warning_flags_json"]))
        flags = {key: value for key, value in flags.items() if not key.startswith("ekf_")}
        cleaned["warning_flags_json"] = json.dumps(flags, ensure_ascii=False)
        cleaned["warning"] = bool(any(flags.values()))
    return cleaned


def seed_truth_cache_from_sources(
    *,
    case: WideBenchmarkCase,
    signal_time_s: np.ndarray,
    config: dict[str, Any],
    repo_root: Path,
    data_dir: Path,
    report_dir: Path,
) -> str:
    """Seed Stage 18 truth cache from prior compatible cache outputs when present."""

    token = f"{case.profile_name}_{temperature_tag(case.temperature_k)}_{case.fidelity_name}"
    target_csv = data_dir / "truth_cache" / f"{token}.csv"
    target_metadata = report_dir / "truth_cache" / f"{token}_metadata.json"
    if target_csv.exists():
        return "stage18_existing"
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    target_metadata.parent.mkdir(parents=True, exist_ok=True)
    for source in config.get("truth", {}).get("cache_sources", []):
        source_name = str(source.get("name", "cache_source"))
        source_csv = resolve_path(repo_root, source["data_dir"]) / f"{token}.csv"
        source_metadata = resolve_path(repo_root, source["report_dir"]) / f"{token}_metadata.json"
        if not source_csv.exists():
            continue
        frame = pd.read_csv(source_csv, usecols=["time_s"])
        source_time = np.asarray(frame["time_s"], dtype=float)
        if source_time.shape != signal_time_s.shape or not np.allclose(source_time, signal_time_s):
            continue
        shutil.copy2(source_csv, target_csv)
        if source_metadata.exists():
            shutil.copy2(source_metadata, target_metadata)
        else:
            target_metadata.write_text(
                json.dumps(
                    {
                        "success": True,
                        "generated_at": datetime.now().isoformat(timespec="seconds"),
                        "source": source_name,
                        "case": {
                            "profile": case.profile_name,
                            "temperature_c": case.temperature_c,
                            "temperature_k": case.temperature_k,
                            "fidelity": case.fidelity_name,
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return source_name
    return "solved_or_loaded_by_stage18"


def additional_metrics(
    *,
    time_s: np.ndarray,
    true_soc: np.ndarray,
    measured_voltage_v: np.ndarray,
    trace: dict[str, np.ndarray],
) -> dict[str, Any]:
    estimated_soc = np.asarray(trace["soc_hat"], dtype=float)
    soc_error = estimated_soc - np.asarray(true_soc, dtype=float)
    voltage_residual = np.asarray(trace["voltage_residual_v"], dtype=float)
    return {
        "soc_mae": float(np.mean(np.abs(soc_error))),
        "max_abs_soc_error": float(np.max(np.abs(soc_error))),
        "voltage_mae_v": float(np.mean(np.abs(voltage_residual))),
        "voltage_range_v": float(np.ptp(np.asarray(measured_voltage_v, dtype=float))),
        "duration_s": float(np.asarray(time_s, dtype=float)[-1] - np.asarray(time_s, dtype=float)[0]),
        "settling_time_2pct_s": settling_time_s(time_s, np.abs(soc_error), 0.02),
        "settling_time_1pct_s": settling_time_s(time_s, np.abs(soc_error), 0.01),
    }


def settling_time_s(time_s: np.ndarray, abs_error: np.ndarray, threshold: float) -> float:
    """First time from which all remaining SOC error samples stay within threshold."""

    time = np.asarray(time_s, dtype=float)
    error = np.asarray(abs_error, dtype=float)
    valid = np.isfinite(error) & (error <= float(threshold))
    if valid.size == 0:
        return float("nan")
    suffix_ok = np.flip(np.cumprod(np.flip(valid).astype(int))).astype(bool)
    indices = np.flatnonzero(suffix_ok)
    if indices.size == 0:
        return float("nan")
    return float(time[int(indices[0])] - time[0])


def build_summaries(
    rows: pd.DataFrame,
    *,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if rows.empty or "success" not in rows:
        return [], [], {}
    successful = rows[rows["success"] == True].copy()
    if successful.empty:
        return [], [], {}
    suite_summary = [
        summary_row({"suite": suite, "suite_label": suite_label(suite)}, group)
        for suite, group in successful.groupby("suite", sort=False)
    ]
    profile_summary = [
        summary_row(
            {"profile": profile, "profile_label": profile_label(profile)},
            group,
        )
        for profile, group in successful.groupby("profile", sort=False)
    ]
    operating = successful[successful["suite"] == "operating_map"]
    gate_summary = {
        "fresh_case_count": int(len(operating)),
        "fresh_median_soc_rmse": nanmedian(operating["soc_rmse"]) if not operating.empty else float("nan"),
        "fresh_median_voltage_rmse_v": nanmedian(operating["voltage_rmse_v"]) if not operating.empty else float("nan"),
        "fresh_soc_rmse_gate": float(config["validation"]["fresh_soc_rmse_gate"]),
        "fresh_voltage_rmse_gate_v": float(config["validation"]["fresh_voltage_rmse_gate_v"]),
    }
    gate_summary["fresh_soc_gate_pass"] = bool(
        np.isfinite(gate_summary["fresh_median_soc_rmse"])
        and gate_summary["fresh_median_soc_rmse"] < gate_summary["fresh_soc_rmse_gate"]
    )
    gate_summary["fresh_voltage_gate_pass"] = bool(
        np.isfinite(gate_summary["fresh_median_voltage_rmse_v"])
        and gate_summary["fresh_median_voltage_rmse_v"] < gate_summary["fresh_voltage_rmse_gate_v"]
    )
    return suite_summary, profile_summary, gate_summary


def summary_row(prefix: dict[str, Any], group: pd.DataFrame) -> dict[str, Any]:
    return {
        **prefix,
        "case_count": int(len(group)),
        "warning_count": int(group["warning"].sum()),
        "median_soc_rmse": nanmedian(group["soc_rmse"]),
        "median_soc_mae": nanmedian(group["soc_mae"]),
        "median_final_abs_soc_error": nanmedian(group["final_abs_soc_error"]),
        "median_max_abs_soc_error": nanmedian(group["max_abs_soc_error"]),
        "median_voltage_rmse_v": nanmedian(group["voltage_rmse_v"]),
        "median_voltage_mae_v": nanmedian(group["voltage_mae_v"]),
        "median_max_abs_voltage_residual_v": nanmedian(group["max_abs_voltage_residual_v"]),
        "median_settling_time_2pct_s": nanmedian(group["settling_time_2pct_s"]),
        "median_settling_time_1pct_s": nanmedian(group["settling_time_1pct_s"]),
        "max_lpv_clip_count": int(group["lpv_clip_count"].max()),
        "max_temperature_clip_count": int(group["temperature_clip_count"].max()),
        "max_correction_disabled_fraction": finite_nanmax(group["correction_disabled_fraction"]),
    }


def write_summary_figures(
    *,
    rows: pd.DataFrame,
    figure_dir: Path,
    config: dict[str, Any],
) -> list[Path]:
    configure_chinese_font()
    figure_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(config["figures"].get("dpi", 180))
    successful = rows[rows["success"] == True].copy()
    paths: list[Path] = []
    for plotter in (
        plot_soc_rmse_heatmap,
        plot_voltage_rmse_heatmap,
        plot_suite_boxplots,
        plot_initial_error_convergence,
        plot_aging_mismatch,
    ):
        path = plotter(successful, figure_dir=figure_dir, dpi=dpi)
        if path is not None:
            paths.append(path)
    return paths


def plot_soc_rmse_heatmap(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    return plot_operating_heatmap(
        rows,
        metric="soc_rmse",
        scale=100.0,
        units="%SOC",
        title="SOC RMSE 多工况热力图",
        filename="soc_rmse_operating_map.png",
        figure_dir=figure_dir,
        dpi=dpi,
    )


def plot_voltage_rmse_heatmap(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    return plot_operating_heatmap(
        rows,
        metric="voltage_rmse_v",
        scale=1000.0,
        units="mV",
        title="电压 RMSE 多工况热力图",
        filename="voltage_rmse_operating_map.png",
        figure_dir=figure_dir,
        dpi=dpi,
    )


def plot_operating_heatmap(
    rows: pd.DataFrame,
    *,
    metric: str,
    scale: float,
    units: str,
    title: str,
    filename: str,
    figure_dir: Path,
    dpi: int,
) -> Path | None:
    operating = rows[rows["suite"] == "operating_map"].copy()
    if operating.empty:
        return None
    initial_errors = sorted(float(item) for item in operating["initial_soc_error_requested"].unique())
    profiles = [item for item in PROFILE_LABELS if item in set(operating["profile"])]
    temperatures = sorted(float(item) for item in operating["truth_temperature_c"].unique())
    fig, axes = plt.subplots(
        1,
        len(initial_errors),
        figsize=(5.0 * len(initial_errors), max(5.0, 0.38 * len(profiles) + 2.0)),
        squeeze=False,
        constrained_layout=True,
    )
    values = operating[metric].to_numpy(dtype=float) * scale
    vmin = 0.0
    vmax = float(np.nanpercentile(values, 95)) if np.any(np.isfinite(values)) else 1.0
    vmax = max(vmax, 1.0)
    image = None
    for axis, initial_error in zip(axes[0], initial_errors):
        subset = operating[np.isclose(operating["initial_soc_error_requested"], initial_error)]
        pivot = subset.pivot_table(
            index="profile",
            columns="truth_temperature_c",
            values=metric,
            aggfunc="median",
        ).reindex(index=profiles, columns=temperatures)
        data = pivot.to_numpy(dtype=float) * scale
        image = axis.imshow(data, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
        axis.set_title(f"初始误差 {initial_error * 100:+.0f}%")
        axis.set_xticks(range(len(temperatures)))
        axis.set_xticklabels([f"{temp:.0f}C" for temp in temperatures])
        axis.set_yticks(range(len(profiles)))
        axis.set_yticklabels([profile_label(item) for item in profiles])
        axis.set_xlabel("环境温度")
        for row_index in range(data.shape[0]):
            for col_index in range(data.shape[1]):
                value = data[row_index, col_index]
                if np.isfinite(value):
                    axis.text(col_index, row_index, f"{value:.1f}", ha="center", va="center", fontsize=8)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        cbar.set_label(units)
    path = figure_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_suite_boxplots(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    if rows.empty:
        return None
    suites = [suite for suite in SUITE_LABELS if suite in set(rows["suite"])]
    if not suites:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    metrics = [
        ("soc_rmse", 100.0, "SOC RMSE (%SOC)"),
        ("voltage_rmse_v", 1000.0, "电压 RMSE (mV)"),
    ]
    for axis, (metric, scale, ylabel) in zip(axes, metrics):
        data = [
            rows[rows["suite"] == suite][metric].to_numpy(dtype=float) * scale
            for suite in suites
        ]
        axis.boxplot(data, labels=[suite_label(suite) for suite in suites], showfliers=False)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelrotation=20)
    fig.suptitle("不同工况族下的精度分布", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = figure_dir / "suite_accuracy_boxplots.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_initial_error_convergence(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    subset = rows[rows["suite"] == "initial_error_convergence"].copy()
    if subset.empty:
        return None
    grouped = (
        subset.groupby("initial_soc_error_requested")[["settling_time_2pct_s", "settling_time_1pct_s"]]
        .median()
        .reset_index()
        .sort_values("initial_soc_error_requested")
    )
    x = np.arange(len(grouped))
    width = 0.34
    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    values_2 = grouped["settling_time_2pct_s"].to_numpy(dtype=float)
    values_1 = grouped["settling_time_1pct_s"].to_numpy(dtype=float)
    axis.bar(x - width / 2, values_2, width, label="进入2%误差带")
    axis.bar(x + width / 2, values_1, width, label="进入1%误差带")
    axis.set_xticks(x)
    axis.set_xticklabels([f"{item * 100:+.0f}%" for item in grouped["initial_soc_error_requested"]])
    axis.set_xlabel("初始 SOC 误差")
    axis.set_ylabel("收敛时间 (s)")
    axis.set_title("初始 SOC 误差收敛能力")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = figure_dir / "initial_soc_error_convergence.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_aging_mismatch(rows: pd.DataFrame, *, figure_dir: Path, dpi: int) -> Path | None:
    aging = rows[rows["suite"] == "aging_stress"].copy()
    if aging.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    capacities = sorted(float(item) for item in aging["capacity_scale"].unique())
    soc_data = [
        aging[np.isclose(aging["capacity_scale"], cap)]["soc_rmse"].to_numpy(dtype=float) * 100.0
        for cap in capacities
    ]
    axes[0].boxplot(soc_data, labels=[f"{cap:.2f}" for cap in capacities], showfliers=False)
    axes[0].set_xlabel("容量比例")
    axes[0].set_ylabel("SOC RMSE (%SOC)")
    axes[0].set_title("容量失配下的 SOC 精度")
    resistances = sorted(float(item) for item in aging["resistance_scale"].unique())
    voltage_data = [
        aging[np.isclose(aging["resistance_scale"], resistance)]["voltage_rmse_v"].to_numpy(dtype=float) * 1000.0
        for resistance in resistances
    ]
    axes[1].boxplot(voltage_data, labels=[f"{resistance:.2f}" for resistance in resistances], showfliers=False)
    axes[1].set_xlabel("电阻比例")
    axes[1].set_ylabel("电压 RMSE (mV)")
    axes[1].set_title("电阻失配下的电压精度")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("老化失配鲁棒性", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = figure_dir / "aging_mismatch_accuracy.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_trace_figures(
    *,
    cases: list[WideBenchmarkCase],
    rows: pd.DataFrame,
    trace_paths: dict[str, Path],
    figure_dir: Path,
    config: dict[str, Any],
    run_set: str,
) -> list[Path]:
    configure_chinese_font()
    figure_dir.mkdir(parents=True, exist_ok=True)
    limit = int(config["figures"].get(f"{run_set}_trace_figure_limit", 8))
    selected = select_trace_cases(cases=cases, rows=rows, limit=limit)
    paths: list[Path] = []
    for case in selected:
        trace_path = trace_paths.get(case.case_id)
        if trace_path is None or not trace_path.exists():
            continue
        trace = pd.read_csv(trace_path)
        paths.append(write_trace_figure(case=case, trace=trace, figure_dir=figure_dir, dpi=int(config["figures"].get("dpi", 180))))
    return paths


def select_trace_cases(
    *,
    cases: list[WideBenchmarkCase],
    rows: pd.DataFrame,
    limit: int,
) -> list[WideBenchmarkCase]:
    if limit <= 0:
        return []
    case_map = {case.case_id: case for case in cases}
    selected_ids: list[str] = []
    for suite in SUITE_LABELS:
        for case in cases:
            if case.suite == suite and case.case_id not in selected_ids:
                selected_ids.append(case.case_id)
                break
    if "warning" in rows:
        for case_id in rows[rows["warning"] == True]["case_id"].drop_duplicates().astype(str).tolist():
            if case_id not in selected_ids:
                selected_ids.append(case_id)
    for case in cases:
        if len(selected_ids) >= limit:
            break
        if case.case_id not in selected_ids:
            selected_ids.append(case.case_id)
    return [case_map[case_id] for case_id in selected_ids[:limit] if case_id in case_map]


def write_trace_figure(
    *,
    case: WideBenchmarkCase,
    trace: pd.DataFrame,
    figure_dir: Path,
    dpi: int,
) -> Path:
    time_min = trace["time_s"].to_numpy(dtype=float) / 60.0
    soc_hat_col = f"{MAINLINE_METHOD}_soc_hat"
    voltage_residual_col = f"{MAINLINE_METHOD}_voltage_residual_v"
    fig, axes = plt.subplots(5, 1, figsize=(10.0, 10.5), sharex=True)
    axes[0].plot(time_min, trace["observer_c_rate"], color="#2f5597")
    axes[0].set_ylabel("C-rate")
    axes[0].set_title(
        f"{suite_label(case.suite)} / {profile_label(case.profile_name)} / {case.temperature_c:.0f}C / 初始误差 {case.initial_soc_error * 100:+.0f}%"
    )
    axes[1].plot(time_min, trace["cell_temperature_k"] - 273.15, label="真实温度", color="#c55a11")
    axes[1].plot(time_min, trace["observer_temperature_k"] - 273.15, label="观测温度", color="#8064a2", linestyle="--")
    axes[1].set_ylabel("温度 (C)")
    axes[1].legend(loc="best", fontsize=8)
    axes[2].plot(time_min, trace["true_soc"] * 100.0, label="真实 SOC", color="#1f7a1f")
    axes[2].plot(time_min, trace[soc_hat_col] * 100.0, label="估计 SOC", color="#1f4e79", linestyle="--")
    axes[2].set_ylabel("SOC (%)")
    axes[2].legend(loc="best", fontsize=8)
    axes[3].plot(time_min, (trace[soc_hat_col] - trace["true_soc"]) * 100.0, color="#7f6000")
    axes[3].axhline(0.0, color="#666666", linewidth=0.8)
    axes[3].set_ylabel("SOC误差 (%)")
    axes[4].plot(time_min, trace[voltage_residual_col] * 1000.0, color="#b03a2e")
    axes[4].axhline(0.0, color="#666666", linewidth=0.8)
    axes[4].set_ylabel("电压残差 (mV)")
    axes[4].set_xlabel("时间 (min)")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.tight_layout()
    path = figure_dir / f"trace_{case.case_id}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_markdown_report(
    *,
    rows: pd.DataFrame,
    suite_summary: list[dict[str, Any]],
    profile_summary: list[dict[str, Any]],
    gate_summary: dict[str, Any],
    figure_paths: dict[str, list[Path]],
    config: dict[str, Any],
    report_dir: Path,
    run_set: str,
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "mainline_capability_validation_report.md"
    successful = rows[rows["success"] == True] if "success" in rows else rows.iloc[0:0]
    failed = rows[rows["success"] == False] if "success" in rows else rows.iloc[0:0]
    warnings = successful[successful["warning"] == True] if "warning" in successful else successful.iloc[0:0]
    overall = summary_row({"scope": "all"}, successful) if not successful.empty else {}
    lines = [
        f"# Stage 18 主线模型多工况能力验证报告 ({run_set})",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 实验覆盖范围",
        "",
        f"- 验证方法：{display_name(config)} (`{MAINLINE_METHOD}`)",
        "- 目标：只验证当前主线模型在多工况下的 SOC 估计和电压预测能力。",
        "- 未纳入：ECM、EKF、Stage14 全局 LPV、Stage15 全时域 LPV。",
        f"- Case 数：{len(rows)}，成功：{len(successful)}，失败：{len(failed)}。",
        "",
        "## 总体精度结论",
        "",
        markdown_table(
            [overall] if overall else [],
            [
                "scope",
                "case_count",
                "warning_count",
                "median_soc_rmse",
                "median_soc_mae",
                "median_final_abs_soc_error",
                "median_voltage_rmse_v",
                "median_voltage_mae_v",
                "median_settling_time_2pct_s",
            ],
        ),
        "",
        "## 展示门槛",
        "",
        markdown_table(
            [gate_summary],
            [
                "fresh_case_count",
                "fresh_median_soc_rmse",
                "fresh_soc_rmse_gate",
                "fresh_soc_gate_pass",
                "fresh_median_voltage_rmse_v",
                "fresh_voltage_rmse_gate_v",
                "fresh_voltage_gate_pass",
            ],
        ),
        "",
        "## 不同工况下的 SOC 精度",
        "",
        markdown_table(
            suite_summary,
            [
                "suite_label",
                "case_count",
                "warning_count",
                "median_soc_rmse",
                "median_soc_mae",
                "median_final_abs_soc_error",
                "median_max_abs_soc_error",
            ],
        ),
        "",
        "## 电压预测精度",
        "",
        markdown_table(
            suite_summary,
            [
                "suite_label",
                "case_count",
                "median_voltage_rmse_v",
                "median_voltage_mae_v",
                "median_max_abs_voltage_residual_v",
            ],
        ),
        "",
        "## 初始误差收敛能力",
        "",
        markdown_table(
            suite_summary,
            [
                "suite_label",
                "case_count",
                "median_settling_time_2pct_s",
                "median_settling_time_1pct_s",
            ],
        ),
        "",
        "## 温度/传感器/老化扰动鲁棒性",
        "",
        markdown_table(
            [row for row in suite_summary if row.get("suite") in {"temperature_bias", "sensor_bias", "aging_stress"}],
            [
                "suite_label",
                "case_count",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "max_lpv_clip_count",
                "max_temperature_clip_count",
                "max_correction_disabled_fraction",
            ],
        ),
        "",
        "## Profile 摘要",
        "",
        markdown_table(
            profile_summary,
            [
                "profile_label",
                "case_count",
                "median_soc_rmse",
                "median_voltage_rmse_v",
                "median_max_abs_soc_error",
            ],
        ),
        "",
        "## 典型轨迹展示",
        "",
    ]
    for group in ("summary", "trace"):
        for figure in figure_paths.get(group, []):
            lines.append(f"- [{figure.name}]({markdown_relpath(figure, report_dir)})")
    lines.extend(
        [
            "",
            "## 异常与边界工况说明",
            "",
            f"- Warning case 数：{len(warnings)}。",
            "- Warning 判据沿用 Stage12C：SOC RMSE、电压 RMSE、最大电压残差、SOC 越界、非有限值和 clip 诊断。",
            "- 报告保留边界工况，不隐藏温度偏差、传感器扰动或老化失配造成的性能下降。",
        ]
    )
    if not warnings.empty:
        worst = warnings.sort_values(["soc_rmse", "voltage_rmse_v"], ascending=False).head(10)
        lines.extend(
            [
                "",
                "### Warning case 前 10 项",
                "",
                markdown_table(
                    worst.to_dict(orient="records"),
                    [
                        "case_id",
                        "suite_label",
                        "profile_label",
                        "truth_temperature_c",
                        "initial_soc_error_requested",
                        "soc_rmse",
                        "voltage_rmse_v",
                        "max_abs_voltage_residual_v",
                    ],
                ),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def configure_chinese_font() -> None:
    candidates = [
        Path("C:/Windows/Fonts/Noto Sans SC (TrueType).otf"),
        Path("C:/Windows/Fonts/NotoSansSC-Regular.otf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            font_manager.fontManager.addfont(str(candidate))
            prop = font_manager.FontProperties(fname=str(candidate))
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def output_paths(
    *,
    config: dict[str, Any],
    repo_root: Path,
    run_set: str,
) -> dict[str, Path]:
    return {
        "data_dir": repo_root / config["output"]["data_dir"] / run_set,
        "report_dir": repo_root / config["output"]["report_dir"] / run_set,
        "figure_dir": repo_root / config["output"]["figure_dir"] / run_set,
    }


def select_strings(value: str, configured: list[Any]) -> list[str]:
    if value == "all":
        return [str(item) for item in configured]
    selected = str(value)
    configured_values = [str(item) for item in configured]
    if selected not in configured_values:
        raise KeyError(f"Value {selected!r} is not configured")
    return [selected]


def select_profiles(value: str, configured: list[Any]) -> list[str]:
    if value == "all":
        return [str(item) for item in configured]
    selected = str(value)
    return [selected] if selected in [str(item) for item in configured] else []


def select_floats(value: str, configured: list[Any]) -> list[float]:
    if value == "all":
        return [float(item) for item in configured]
    selected = float(value)
    configured_values = [float(item) for item in configured]
    if not any(abs(selected - item) <= 1.0e-12 for item in configured_values):
        raise KeyError(f"Value {selected!r} is not configured")
    return [selected]


def display_name(config: dict[str, Any]) -> str:
    return str(config.get("method_display_name", DEFAULT_DISPLAY_NAME))


def suite_label(suite: str) -> str:
    return SUITE_LABELS.get(str(suite), str(suite))


def profile_label(profile: str) -> str:
    return PROFILE_LABELS.get(str(profile), str(profile))


def resolve_path(repo_root: Path, path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else repo_root / path


def markdown_relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path, start=start).replace(os.sep, "/")
