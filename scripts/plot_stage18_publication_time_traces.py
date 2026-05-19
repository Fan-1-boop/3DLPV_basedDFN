"""Plot publication-style Stage 18 time-domain traces."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "stage18_mainline_capability_validation" / "full"
REPORT_DIR = REPO_ROOT / "reports" / "stage18_mainline_capability_validation" / "full"
FIGURE_DIR = REPO_ROOT / "figures" / "stage18_mainline_capability_validation" / "full" / "publication_traces"
SUMMARY_CSV = REPORT_DIR / "summary.csv"
INDEX_MD = REPORT_DIR / "publication_trace_index.md"

METHOD_DISPLAY_NAME = "三维热LPV电压模型 + 电压残差校正"
METHOD_PREFIX = "thermal_voltage_observer"
REQUIRED_COLUMNS = [
    "time_s",
    "observer_c_rate",
    "measured_voltage_v",
    f"{METHOD_PREFIX}_voltage_pred_v",
    "true_soc",
    f"{METHOD_PREFIX}_soc_hat",
    f"{METHOD_PREFIX}_voltage_residual_v",
]


@dataclass(frozen=True)
class TraceSpec:
    label: str
    title: str
    case_id: str
    filename: str


TRACE_SPECS = [
    TraceSpec(
        label="HPPC脉冲",
        title="HPPC脉冲 | 25C | 初始SOC误差0%",
        case_id="operating_map_hppc_validation_temp_298p15_err_p0p000_medium_high",
        filename="publication_trace_hppc_25c_err0.png",
    ),
    TraceSpec(
        label="DST动态",
        title="DST动态 | 25C | 初始SOC误差0%",
        case_id="operating_map_dst_like_dynamic_temp_298p15_err_p0p000_medium_high",
        filename="publication_trace_dst_25c_err0.png",
    ),
    TraceSpec(
        label="恒1C放电",
        title="恒1C放电 | 25C | 初始SOC误差0%",
        case_id="operating_map_constant_1c_discharge_temp_298p15_err_p0p000_medium_high",
        filename="publication_trace_constant_1c_25c_err0.png",
    ),
    TraceSpec(
        label="低SOC大电流",
        title="低SOC大电流 | 15C | 初始SOC误差0%",
        case_id="operating_map_low_soc_high_current_temp_288p15_err_p0p000_medium_high",
        filename="publication_trace_low_soc_high_current_15c_err0.png",
    ),
    TraceSpec(
        label="高SOC充电",
        title="高SOC充电 | 25C | 初始SOC误差0%",
        case_id="operating_map_high_soc_charge_temp_298p15_err_p0p000_medium_high",
        filename="publication_trace_high_soc_charge_25c_err0.png",
    ),
    TraceSpec(
        label="老化失配HPPC",
        title="老化失配HPPC | 25C | 容量0.90 | LLI -3% | 电阻1.20",
        case_id="aging_stress_hppc_validation_temp_298p15_err_p0p000_cap_0p900_lli_m0p030_r_1p200_medium_high",
        filename="publication_trace_aging_hppc_25c_cap090_lli_m3_r120.png",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--summary-csv", type=Path, default=SUMMARY_CSV)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--index-md", type=Path, default=INDEX_MD)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_chinese_font()
    summary = load_summary(args.summary_csv)
    resolved = validate_specs(data_dir=args.data_dir, summary=summary)
    if args.dry_run:
        for spec, trace_path, _ in resolved:
            print(f"OK {spec.label}: {relative_to_repo(trace_path)}")
        return 0

    args.figure_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec, trace_path, summary_row in resolved:
        trace = pd.read_csv(trace_path)
        figure_path = args.figure_dir / spec.filename
        plot_publication_trace(
            trace=trace,
            spec=spec,
            output_path=figure_path,
            dpi=int(args.dpi),
        )
        rows.append(index_row(spec=spec, trace_path=trace_path, figure_path=figure_path, summary_row=summary_row))
    write_index(rows=rows, path=args.index_md)
    print(f"Wrote {len(rows)} publication trace figures to {relative_to_repo(args.figure_dir)}")
    print(f"Wrote index: {relative_to_repo(args.index_md)}")
    return 0


def load_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Stage18 summary CSV not found: {path}")
    return pd.read_csv(path)


def validate_specs(
    *,
    data_dir: Path,
    summary: pd.DataFrame,
) -> list[tuple[TraceSpec, Path, pd.Series]]:
    if "case_id" not in summary:
        raise KeyError("summary.csv must contain case_id")
    resolved = []
    summary_by_case = summary.set_index("case_id", drop=False)
    for spec in TRACE_SPECS:
        trace_path = data_dir / f"{spec.case_id}.csv"
        if not trace_path.exists():
            raise FileNotFoundError(f"Missing target trace CSV for {spec.label}: {trace_path}")
        columns = pd.read_csv(trace_path, nrows=1).columns
        missing = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing:
            raise KeyError(f"{trace_path.name} is missing required columns: {missing}")
        if spec.case_id not in summary_by_case.index:
            raise KeyError(f"Missing case_id in summary.csv: {spec.case_id}")
        summary_row = summary_by_case.loc[spec.case_id]
        if isinstance(summary_row, pd.DataFrame):
            summary_row = summary_row.iloc[0]
        if str(summary_row.get("method", "")) != "thermal_voltage_observer":
            raise ValueError(f"Unexpected method for {spec.case_id}: {summary_row.get('method')}")
        resolved.append((spec, trace_path, summary_row))
    return resolved


def plot_publication_trace(
    *,
    trace: pd.DataFrame,
    spec: TraceSpec,
    output_path: Path,
    dpi: int,
) -> None:
    time_min = trace["time_s"].to_numpy(dtype=float) / 60.0
    current = trace["observer_c_rate"].to_numpy(dtype=float)
    measured_voltage = trace["measured_voltage_v"].to_numpy(dtype=float)
    predicted_voltage = trace[f"{METHOD_PREFIX}_voltage_pred_v"].to_numpy(dtype=float)
    true_soc = trace["true_soc"].to_numpy(dtype=float) * 100.0
    estimated_soc = trace[f"{METHOD_PREFIX}_soc_hat"].to_numpy(dtype=float) * 100.0
    soc_error = estimated_soc - true_soc
    voltage_residual_mv = trace[f"{METHOD_PREFIX}_voltage_residual_v"].to_numpy(dtype=float) * 1000.0

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(8.2, 7.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [0.85, 1.15, 1.15, 1.1]},
    )
    fig.suptitle(spec.title, fontsize=15, fontweight="bold")

    axes[0].plot(time_min, current, color="#2f5597", linewidth=1.8)
    axes[0].axhline(0.0, color="#666666", linewidth=0.8)
    axes[0].set_title(METHOD_DISPLAY_NAME, fontsize=10, pad=4)
    axes[0].set_ylabel("C-rate")

    axes[1].plot(time_min, measured_voltage, label="真值/测量电压", color="#1f4e79", linewidth=1.8)
    axes[1].plot(time_min, predicted_voltage, label="主线预测电压", color="#c55a11", linestyle="--", linewidth=1.7)
    axes[1].set_ylabel("端电压 (V)")
    axes[1].legend(loc="best", fontsize=9, frameon=True)

    axes[2].plot(time_min, true_soc, label="真实 SOC", color="#2e7d32", linewidth=1.8)
    axes[2].plot(time_min, estimated_soc, label="估计 SOC", color="#7030a0", linestyle="--", linewidth=1.7)
    axes[2].set_ylabel("SOC (%)")
    axes[2].legend(loc="best", fontsize=9, frameon=True)

    axes[3].plot(time_min, soc_error, label="SOC误差", color="#7f6000", linewidth=1.7)
    axes[3].axhline(0.0, color="#666666", linewidth=0.8)
    axes[3].set_ylabel("SOC误差 (%SOC)")
    twin = axes[3].twinx()
    twin.plot(time_min, voltage_residual_mv, label="电压残差", color="#b03a2e", linewidth=1.4, alpha=0.85)
    twin.set_ylabel("电压残差 (mV)")
    lines, labels = axes[3].get_legend_handles_labels()
    twin_lines, twin_labels = twin.get_legend_handles_labels()
    axes[3].legend(lines + twin_lines, labels + twin_labels, loc="best", fontsize=9, frameon=True)
    axes[3].set_xlabel("时间 (min)")

    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(x=0.01)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def index_row(
    *,
    spec: TraceSpec,
    trace_path: Path,
    figure_path: Path,
    summary_row: pd.Series,
) -> dict[str, Any]:
    return {
        "工况": spec.label,
        "case_id": spec.case_id,
        "SOC RMSE (%SOC)": float(summary_row["soc_rmse"]) * 100.0,
        "电压 RMSE (mV)": float(summary_row["voltage_rmse_v"]) * 1000.0,
        "最终SOC误差 (%SOC)": float(summary_row["final_soc_error"]) * 100.0,
        "图": relative_to_repo(figure_path),
        "数据": relative_to_repo(trace_path),
    }


def write_index(*, rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage18 论文版时域仿真曲线索引",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"方法：{METHOD_DISPLAY_NAME}",
        "",
        markdown_table(
            rows,
            ["工况", "case_id", "SOC RMSE (%SOC)", "电压 RMSE (mV)", "最终SOC误差 (%SOC)", "图", "数据"],
        ),
        "",
        "说明：这些图只读取 Stage18 full 已生成的 trace CSV，不重新仿真，不包含 ECM、EKF、Stage14 或 Stage15 分支。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def markdown_table(records: list[dict[str, Any]], columns: list[str]) -> str:
    if not records:
        return "_No rows._"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for record in records:
        lines.append("| " + " | ".join(format_cell(record.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\|")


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


def relative_to_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":
    sys.exit(main())
