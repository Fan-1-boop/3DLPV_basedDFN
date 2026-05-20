from __future__ import annotations

import ast
import csv
import html
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "project_knowledge_graph.html"

EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", "tmp"}
EXCLUDED_FILES = {
    "project_knowledge_graph.html",
    "project_knowledge_graph_server.log",
    "project_knowledge_graph_server.err.log",
}
TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".csv",
    ".toml",
    ".cfg",
    ".ini",
    ".c",
    ".h",
    ".sh",
    ".ps1",
    ".gitignore",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
ROOT_TEXT_FILES = {
    "README.md",
    "TODO.md",
    "TODO_NEXT.md",
    "requirements.txt",
    "requirements-lock.txt",
    ".gitignore",
    "提示词.txt",
    "方案更改20260509.txt",
}


MODULE_DESCRIPTIONS = {
    "src/p2d_soc/baseline.py": "高保真 PyBaMM DFN/P2D 基线模型：负责参数集、模型、求解器、实验步骤和基础时序数据导出。",
    "src/p2d_soc/frequency_response.py": "Stage 3 频域响应提取：在 SOC/C-rate 工作点附近施加多正弦扰动，计算端电压和内部变量的传递函数。",
    "src/p2d_soc/loewner.py": "Stage 4 Loewner 降阶：把频响数据拟合成低阶状态空间 ROM，并输出稳定化后的局部模型。",
    "src/p2d_soc/lpv.py": "Stage 5 二维 LPV 输出融合：按 SOC 和慢偏置 C-rate 调度多个 Loewner ROM，预测端电压动态。",
    "src/p2d_soc/time_domain_validation.py": "Stage 6 时域验证：用非网格工况对比 LPV ROM 与高保真 DFN 的端电压响应。",
    "src/p2d_soc/soc_estimator.py": "Stage 7/SOC 观测器核心：库仑积分预测 SOC，再用端电压残差闭环修正 SOC。",
    "src/p2d_soc/thermal.py": "Stage 10 热模型真值：生成带 lumped thermal 的 Chen2020 DFN 时域工况。",
    "src/p2d_soc/thermal_lpv.py": "Stage 11 三维 thermal LPV：在 SOC、C-rate、temperature 三维网格上融合局部 ROM。",
    "src/p2d_soc/thermal_aging_validation.py": "Stage 13 synthetic aging mismatch：构造容量、LLI、阻抗/极化失配并评估 observer 鲁棒性。",
    "src/p2d_soc/thermal_lpv_ekf.py": "Stage 16 thermal LPV EKF：在 thermal LPV 电压方程上扩展 SOC、偏置、动态增益等 EKF 候选。",
    "src/p2d_soc/stage12c_wide_soc_benchmark.py": "Stage 12C 宽工况基准：统一比较开环库仑积分、ECM+EKF、二维 LPV、三维 thermal LPV 等方法。",
    "src/p2d_soc/stage12d_observer_parameter_optimization.py": "Stage 12D 参数优化：复用 Stage 12C trace，搜索 SOC observer 在线参数。",
    "src/p2d_soc/stage17_spme_dynamic_surrogate_ekf.py": "Stage 17 SPMe 动态代理 EKF：新增低阶 SPMe+EKF 作为学术对比模型。",
    "src/p2d_soc/mainline_capability_validation.py": "Stage 18 主线能力验证：围绕当前主线 observer 生成论文/报告用的能力地图和代表性曲线。",
    "src/p2d_soc/stage18_three_model_comparison.py": "Stage 18 多模型对比：比较 SPMe+EKF、原始 3DLPV、dynamic EKF、guarded dynamic EKF。",
    "src/p2d_soc/stage19_public_drive_cycle_validation.py": "Stage 19 公开数据结构验证：导入 TU Berlin drive-cycle 数据，统一 trace schema 并回放多种方法。",
    "src/p2d_soc/stage20_public_calibration_validation.py": "Stage 20 轻量标定-验证：在公开数据上做三参数 scalar calibration，再验证迁移效果。",
    "src/p2d_soc/global_lpv_residual.py": "Stage 14A 全局 LPV-ARX 残差分支：拟合 thermal LPV 端电压剩余误差。",
    "src/p2d_soc/global_lpv_sid.py": "Stage 14B 全局 LPV-SID 残差分支：用低阶 LPV 状态空间模型拟合电压残差。",
    "src/p2d_soc/global_lpv_residual.py": "Stage 14A 全局 LPV-ARX 残差分支：拟合 thermal LPV 端电压剩余误差。",
    "src/p2d_soc/global_time_domain_lpv.py": "Stage 15 全局 LPV 时域验证：把全局残差/SID 模型接回时域 observer 做回放。",
    "src/p2d_soc/stage12c_wide_soc_benchmark.py": "Stage 12C 宽工况基准：统一比较开环库仑积分、ECM+EKF、二维 LPV、三维 thermal LPV 等方法。",
}

STAGES = [
    {
        "id": "stage1",
        "title": "Stage 1 高保真基线",
        "cn": "建立 PyBaMM DFN/P2D 基线仿真，确认电压、SOC、温度等基础输出可用。",
        "files": ["src/p2d_soc/baseline.py", "scripts/run_stage1_baseline.py", "configs/stage1_baseline.yaml"],
    },
    {
        "id": "stage3",
        "title": "Stage 3 频域响应",
        "cn": "在多个 SOC/C-rate 工作点提取端电压与内部变量频响，为 Loewner 降阶提供数据。",
        "files": ["src/p2d_soc/frequency_response.py", "scripts/run_stage3_frequency_response.py", "configs/stage3_frequency_response.yaml"],
    },
    {
        "id": "stage4",
        "title": "Stage 4 Loewner ROM",
        "cn": "把频响曲线拟合为局部低阶 ROM，当前端电压主线使用 4 阶局部模型。",
        "files": ["src/p2d_soc/loewner.py", "scripts/run_stage4_loewner.py", "configs/stage4_loewner.yaml"],
    },
    {
        "id": "stage5",
        "title": "Stage 5 LPV 输出融合",
        "cn": "用 SOC 与慢偏置 C-rate 调度多个局部 ROM，形成在线端电压预测模型。",
        "files": ["src/p2d_soc/lpv.py", "scripts/run_stage5_lpv_validation.py", "configs/stage5_lpv_output_blending.yaml"],
    },
    {
        "id": "stage6",
        "title": "Stage 6 时域验证",
        "cn": "用非网格动态工况检查 LPV 端电压模型能否复现 DFN 真值。",
        "files": ["src/p2d_soc/time_domain_validation.py", "scripts/run_stage6_time_domain_validation.py", "configs/stage6_time_domain_validation.yaml"],
    },
    {
        "id": "stage7",
        "title": "Stage 7 SOC 观测器",
        "cn": "在线 SOC 估计：库仑积分预测，端电压残差修正，并输出诊断量。",
        "files": ["src/p2d_soc/soc_estimator.py", "scripts/run_stage7_soc_estimator_validation.py", "configs/stage7_soc_estimator.yaml"],
    },
    {
        "id": "stage10",
        "title": "Stage 10 Thermal Truth",
        "cn": "生成 lumped-thermal DFN 真值，用于后续温度调度 LPV 与 observer 验证。",
        "files": ["src/p2d_soc/thermal.py", "scripts/run_stage10_thermal_truth.py", "configs/stage10_thermal_truth.yaml"],
    },
    {
        "id": "stage11",
        "title": "Stage 11 Thermal LPV",
        "cn": "扩展到 SOC/C-rate/temperature 三维调度，形成 no-warmup thermal LPV 主线模型。",
        "files": ["src/p2d_soc/thermal_lpv.py", "scripts/run_stage11_thermal_lpv.py", "configs/stage11_thermal_lpv.yaml"],
    },
    {
        "id": "stage12c",
        "title": "Stage 12C 宽工况基准",
        "cn": "最完整的多方法宽工况 benchmark，比较 3DLPV、2D LPV、ECM+EKF、库仑积分等。",
        "files": ["src/p2d_soc/stage12c_wide_soc_benchmark.py", "scripts/run_stage12c_wide_soc_benchmark.py", "configs/stage12c_wide_soc_benchmark.yaml"],
    },
    {
        "id": "stage12d",
        "title": "Stage 12D 参数优化",
        "cn": "基于 Stage 12C trace 做 observer 参数搜索，不重跑 DFN 真值。",
        "files": ["src/p2d_soc/stage12d_observer_parameter_optimization.py", "scripts/run_stage12d_observer_parameter_optimization.py", "configs/stage12d_observer_parameter_optimization.yaml"],
    },
    {
        "id": "stage13",
        "title": "Stage 13 Aging Mismatch",
        "cn": "用容量、LLI、阻抗/极化缩放构造 synthetic aging mismatch，验证 thermal observer 鲁棒性。",
        "files": ["src/p2d_soc/thermal_aging_validation.py", "scripts/run_stage13_thermal_aging_mismatch.py", "configs/stage13_thermal_aging_mismatch.yaml"],
    },
    {
        "id": "stage14",
        "title": "Stage 14 全局残差/SID 分支",
        "cn": "尝试用全局 LPV-ARX 或 LPV-SID 模型补偿 thermal LPV 的电压残差，当前属于研究分支。",
        "files": ["src/p2d_soc/global_lpv_residual.py", "src/p2d_soc/global_lpv_sid.py", "configs/stage14a_global_lpv_residual.yaml", "configs/stage14b_global_lpv_sid.yaml"],
    },
    {
        "id": "stage16",
        "title": "Stage 16 Thermal LPV EKF",
        "cn": "在 thermal LPV 观测方程上做 EKF 扩展，重点比较 dynamic gain 与 guarded dynamic EKF。",
        "files": ["src/p2d_soc/thermal_lpv_ekf.py", "scripts/run_stage16_thermal_lpv_ekf.py", "configs/stage16_thermal_lpv_ekf.yaml"],
    },
    {
        "id": "stage17",
        "title": "Stage 17 SPMe+EKF",
        "cn": "新增低阶 SPMe 动态代理 EKF，对比 3DLPV 在 SOC 精度、端电压和运行时上的取舍。",
        "files": ["src/p2d_soc/stage17_spme_dynamic_surrogate_ekf.py", "scripts/run_stage17_spme_dynamic_surrogate_ekf.py", "configs/stage17_spme_dynamic_surrogate_ekf.yaml"],
    },
    {
        "id": "stage18",
        "title": "Stage 18 主线验证/三模型对比",
        "cn": "当前论文/报告主证据：原始 3DLPV、SPMe+EKF、dynamic EKF、guarded dynamic EKF 的综合对比。",
        "files": ["src/p2d_soc/mainline_capability_validation.py", "src/p2d_soc/stage18_three_model_comparison.py", "scripts/run_stage18_three_model_comparison.py"],
    },
    {
        "id": "stage19",
        "title": "Stage 19 公开数据结构验证",
        "cn": "导入 TU Berlin drive-cycle 数据，验证 schema、符号、单位和多方法 replay 结构。",
        "files": ["src/p2d_soc/stage19_public_drive_cycle_validation.py", "scripts/run_stage19_public_drive_cycle_validation.py", "configs/stage19_public_drive_cycle_validation.yaml"],
    },
    {
        "id": "stage20",
        "title": "Stage 20 公开数据轻量标定",
        "cn": "在公开数据上做 capacity/voltage bias/dynamic gain 三参数 scalar calibration，并做 validation split 检查。",
        "files": ["src/p2d_soc/stage20_public_calibration_validation.py", "scripts/run_stage20_public_calibration_validation.py", "configs/stage20_public_calibration_validation.yaml"],
    },
]

KEY_CONCLUSIONS = [
    "主线不是在线求解完整 DFN，而是用高保真 DFN 生成频域/时域证据，再降阶成可在线运行的 LPV/observer。",
    "原始轻量主线是 thermal_voltage_observer：三维 thermal LPV 端电压模型 + 电压残差 SOC 校正。",
    "Stage 16/18 后推荐的稳健主线候选是 thermal_voltage_ekf_dynamic_guarded_observer：精度接近 dynamic EKF，但避免 state clip。",
    "SPMe+EKF 在部分 SOC RMSE 和 warning count 上有优势；3D thermal LPV 在端电压、运行时间、aging-stress 行为上更强。",
    "SOC residual/internal 分支已经做过消融，收益太小，当前保留为研究接口，不进入主线。",
    "Stage 19/20 的公开数据结果主要证明结构和跨电芯 mismatch 诊断；因为 TU Berlin 电芯与 Chen2020/LPV 标定不一致，不能直接当作无标定精度证明。",
]

TERM_MAP = {
    "build": "构建",
    "load": "加载",
    "run": "运行",
    "write": "写出",
    "read": "读取",
    "compute": "计算",
    "validate": "验证",
    "fit": "拟合",
    "plot": "绘图",
    "collect": "收集",
    "select": "选择",
    "split": "划分",
    "simulate": "仿真",
    "synthesize": "合成",
    "apply": "应用",
    "reset": "重置",
    "step": "单步更新",
    "baseline": "基线",
    "frequency": "频率",
    "response": "响应",
    "workpoint": "工作点",
    "thermal": "热/温度",
    "temperature": "温度",
    "lpv": "线性参数变化模型",
    "soc": "荷电状态",
    "observer": "观测器",
    "ekf": "扩展卡尔曼滤波",
    "loewner": "Loewner 降阶",
    "residual": "残差",
    "voltage": "电压",
    "truth": "真值",
    "model": "模型",
    "metadata": "元数据",
    "summary": "汇总",
    "report": "报告",
    "trace": "时序轨迹",
    "case": "测试用例",
    "config": "配置",
    "parameter": "参数",
    "optimization": "优化",
    "dynamic": "动态",
    "gain": "增益",
    "guarded": "保护版",
    "public": "公开数据",
    "calibration": "标定",
    "validation": "验证",
    "aging": "老化",
    "mismatch": "失配",
    "spme": "单粒子模型带电解液近似",
    "global": "全局",
    "time": "时间",
    "domain": "域",
    "capacity": "容量",
    "current": "电流",
    "bias": "偏置",
    "figure": "图",
    "figures": "图集",
    "paths": "路径",
    "output": "输出",
    "metrics": "指标",
}


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def should_skip(path: Path) -> bool:
    rel = relpath(path)
    if path.name in EXCLUDED_FILES:
        return True
    return any(part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts)


def file_category(path: Path) -> str:
    rel = relpath(path)
    if rel.startswith("src/"):
        return "源码模块"
    if rel.startswith("scripts/"):
        return "运行脚本"
    if rel.startswith("configs/"):
        return "参数配置"
    if rel.startswith("docs/") or rel.startswith("logs/") or path.name in ROOT_TEXT_FILES:
        return "中文文档/记录"
    if rel.startswith("reports/"):
        return "实验报告"
    if rel.startswith("figures/") or rel.startswith("output/"):
        return "可视化图片"
    if rel.startswith("models/"):
        return "模型产物"
    if rel.startswith("data/"):
        return "数据文件"
    if path.suffix.lower() in {".pdf", ".docx"}:
        return "文献/Word"
    return "其他文件"


def stage_from_path(rel: str) -> str | None:
    match = re.search(r"stage(\d+[a-z]?)", rel.lower())
    return f"stage{match.group(1)}" if match else None


def human_size(n: int) -> str:
    value = float(n)
    for unit in ["B", "KB", "MB", "GB"]:
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{n} B"


def read_text(path: Path, limit: int) -> tuple[str | None, bool, str | None]:
    try:
        size = path.stat().st_size
        if size > limit:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                return handle.read(limit), True, None
        return path.read_text(encoding="utf-8", errors="replace"), False, None
    except Exception as exc:  # pragma: no cover - diagnostic for generated page
        return None, False, str(exc)


def source_embed_limit(path: Path, category: str) -> int:
    rel = relpath(path)
    if rel.startswith(("src/", "scripts/", "configs/", "docs/", "logs/")) or path.name in ROOT_TEXT_FILES:
        return 400_000
    if rel.startswith("reports/") and path.suffix.lower() in {".md", ".json", ".csv"}:
        return 120_000
    if rel.startswith("models/") and path.name in {"metadata.json", "model.py"} and path.stat().st_size <= 40_000:
        return 40_000
    return 0


def tokenize_symbol(name: str) -> list[str]:
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [part.lower() for part in re.split(r"[_\W]+", name) if part]


def chinese_hint(name: str, doc: str = "", file_rel: str = "") -> str:
    tokens = tokenize_symbol(name)
    translated = []
    for token in tokens:
        translated.append(TERM_MAP.get(token, token))
    phrase = " / ".join(translated[:10])
    if name.startswith("_"):
        prefix = "内部辅助函数"
    elif tokens and tokens[0] in {"run", "build", "load", "write", "compute", "fit", "plot", "validate"}:
        prefix = "主要动作"
    else:
        prefix = "功能块"
    if doc:
        return f"{prefix}：{phrase}。英文 docstring：{doc}"
    if file_rel.startswith("scripts/"):
        return f"{prefix}：{phrase}。这是命令行入口脚本中的逻辑。"
    return f"{prefix}：{phrase}。"


def file_meaning(path: Path) -> str:
    rel = relpath(path)
    if rel in MODULE_DESCRIPTIONS:
        return MODULE_DESCRIPTIONS[rel]
    category = file_category(path)
    stage = stage_from_path(rel)
    stage_text = f"{stage.upper()} " if stage else ""
    name = path.stem.replace("_", " ")
    if category == "运行脚本":
        return f"{stage_text}命令行运行入口：调用对应模块和 YAML 配置，生成数据、报告或图。"
    if category == "参数配置":
        return f"{stage_text}YAML 参数配置：定义模型、工况、阈值、输出目录和运行集。"
    if category == "实验报告":
        if path.suffix.lower() == ".md":
            return f"{stage_text}Markdown 报告：记录实验结论、指标表和解释口径。"
        if path.suffix.lower() == ".csv":
            return f"{stage_text}CSV 指标表：可用于筛选 case、方法、RMSE、warning 等数值。"
        if path.suffix.lower() == ".json":
            return f"{stage_text}JSON 汇总/元数据：机器可读的实验参数和指标。"
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            return f"{stage_text}报告图片：直接展示实验曲线或统计图。"
    if category == "可视化图片":
        return f"{stage_text}可视化结果：{name}。"
    if category == "模型产物":
        return f"{stage_text}模型产物：频响、ROM、LPV 参数或导出的模型元数据。"
    if category == "数据文件":
        return f"{stage_text}实验或公开数据：通常很大，网页只索引路径和大小。"
    if category == "中文文档/记录":
        return "项目说明、TODO、日志或设计笔记，可在网页内查看原文。"
    if category == "文献/Word":
        return "外部论文或 Word 文档，网页提供路径索引，不嵌入正文。"
    return f"{category}：{name}。"


def ast_index(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {
            "module_doc": "",
            "syntax_error": str(exc),
            "functions": [],
            "classes": [],
        }
    functions = []
    classes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            functions.append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "endLine": getattr(node, "end_lineno", node.lineno),
                    "doc": doc,
                    "cn": chinese_hint(node.name, doc, relpath(path)),
                    "file": relpath(path),
                    "kind": "函数",
                }
            )
        elif isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            methods = []
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sub_doc = ast.get_docstring(sub) or ""
                    methods.append(
                        {
                            "name": sub.name,
                            "line": sub.lineno,
                            "endLine": getattr(sub, "end_lineno", sub.lineno),
                            "doc": sub_doc,
                            "cn": chinese_hint(sub.name, sub_doc, relpath(path)),
                            "file": relpath(path),
                            "kind": "方法",
                        }
                    )
            classes.append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "endLine": getattr(node, "end_lineno", node.lineno),
                    "doc": doc,
                    "cn": chinese_hint(node.name, doc, relpath(path)),
                    "file": relpath(path),
                    "kind": "类",
                    "methods": methods,
                }
            )
    return {
        "module_doc": ast.get_docstring(tree) or "",
        "functions": functions,
        "classes": classes,
    }


def collect_files() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    files = []
    functions = []
    classes = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or should_skip(path):
            continue
        rel = relpath(path)
        category = file_category(path)
        stat = path.stat()
        source = None
        truncated = False
        source_error = None
        limit = source_embed_limit(path, category)
        if limit and (path.suffix.lower() in TEXT_EXTENSIONS or path.name in ROOT_TEXT_FILES):
            source, truncated, source_error = read_text(path, limit)
        ast_data = {}
        if rel.startswith(("src/p2d_soc/", "scripts/")) and path.suffix == ".py":
            ast_data = ast_index(path)
            functions.extend(ast_data.get("functions", []))
            classes.extend(ast_data.get("classes", []))
            for item in ast_data.get("classes", []):
                functions.extend(item.get("methods", []))
        files.append(
            {
                "path": rel,
                "absPath": str(path),
                "category": category,
                "stage": stage_from_path(rel),
                "name": path.name,
                "ext": path.suffix.lower() or path.name,
                "size": stat.st_size,
                "sizeText": human_size(stat.st_size),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "meaning": file_meaning(path),
                "isImage": path.suffix.lower() in IMAGE_EXTENSIONS,
                "isTextEmbedded": source is not None,
                "source": source,
                "truncated": truncated,
                "sourceError": source_error,
                "lineCount": source.count("\n") + 1 if source is not None else None,
                "moduleDoc": ast_data.get("module_doc", ""),
                "functionCount": len(ast_data.get("functions", [])),
                "classCount": len(ast_data.get("classes", [])),
            }
        )
    return files, functions, classes


def parse_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def load_benchmarks() -> list[dict[str, Any]]:
    candidates = [
        ("Stage 18 多模型对比", ROOT / "reports/stage18_three_model_comparison/full/method_summary.csv"),
        ("Stage 19 公开数据 full", ROOT / "reports/stage19_public_drive_cycle_validation/full/method_summary.csv"),
        ("Stage 20 公开数据标定 full", ROOT / "reports/stage20_public_calibration_validation/full/method_summary.csv"),
    ]
    output = []
    for title, path in candidates:
        rows = parse_csv(path)
        if rows:
            output.append({"title": title, "path": relpath(path), "rows": rows})
    return output


def git_status() -> list[str]:
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return [line for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def build_graph(files: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    nodes: list[dict[str, Any]] = [
        {"id": "project", "label": "项目总览", "type": "root", "ref": "project"},
        {"id": "code", "label": "源码模块", "type": "group", "ref": "category:源码模块"},
        {"id": "scripts", "label": "运行脚本", "type": "group", "ref": "category:运行脚本"},
        {"id": "configs", "label": "参数配置", "type": "group", "ref": "category:参数配置"},
        {"id": "reports", "label": "报告与指标", "type": "group", "ref": "category:实验报告"},
        {"id": "figures", "label": "可视化图片", "type": "group", "ref": "category:可视化图片"},
        {"id": "models", "label": "模型产物", "type": "group", "ref": "category:模型产物"},
        {"id": "data", "label": "数据文件", "type": "group", "ref": "category:数据文件"},
        {"id": "docs", "label": "文档与日志", "type": "group", "ref": "category:中文文档/记录"},
    ]
    links = []
    for target in ["code", "scripts", "configs", "reports", "figures", "models", "data", "docs"]:
        links.append({"source": "project", "target": target})
    for stage in STAGES:
        nodes.append({"id": stage["id"], "label": stage["title"], "type": "stage", "ref": f"stage:{stage['id']}"})
        links.append({"source": "project", "target": stage["id"]})
    by_path = {item["path"]: item for item in files}
    primary_paths = set()
    for stage in STAGES:
        primary_paths.update(stage["files"])
    primary_paths.update(
        item["path"]
        for item in files
        if item["path"].startswith(("docs/", "logs/"))
        or item["path"] in {"README.md", "TODO.md", "TODO_NEXT.md"}
        or (item["category"] == "实验报告" and item["path"].endswith((".md", "method_summary.csv", "summary.csv")))
    )
    for rel in sorted(primary_paths):
        item = by_path.get(rel)
        if not item:
            continue
        node_id = f"file:{rel}"
        label = item["name"]
        nodes.append({"id": node_id, "label": label, "type": "file", "ref": f"file:{rel}"})
        group = {
            "源码模块": "code",
            "运行脚本": "scripts",
            "参数配置": "configs",
            "实验报告": "reports",
            "可视化图片": "figures",
            "模型产物": "models",
            "数据文件": "data",
            "中文文档/记录": "docs",
        }.get(item["category"], "project")
        links.append({"source": group, "target": node_id})
        if item["stage"]:
            links.append({"source": item["stage"], "target": node_id})
    return {"nodes": nodes, "links": links}


def summarize_by_directory(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "size": 0, "categories": Counter()})
    for item in files:
        parts = item["path"].split("/")
        if len(parts) == 1:
            key = "."
        elif parts[0] in {"src", "scripts", "configs", "docs", "logs", "reports", "figures", "models", "data", "output"}:
            key = "/".join(parts[:2]) if parts[0] in {"reports", "figures", "models", "data"} and len(parts) > 2 else parts[0]
        else:
            key = parts[0]
        stats[key]["count"] += 1
        stats[key]["size"] += int(item["size"])
        stats[key]["categories"][item["category"]] += 1
    rows = []
    for key, value in sorted(stats.items()):
        rows.append(
            {
                "dir": key,
                "count": value["count"],
                "size": value["size"],
                "sizeText": human_size(value["size"]),
                "mainCategory": value["categories"].most_common(1)[0][0],
            }
        )
    return rows


def build_payload() -> dict[str, Any]:
    files, functions, classes = collect_files()
    category_counts = Counter(item["category"] for item in files)
    total_size = sum(item["size"] for item in files)
    figures = [item for item in files if item["isImage"] and item["category"] in {"可视化图片", "实验报告"}]
    payload = {
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(ROOT),
        "summary": {
            "fileCount": len(files),
            "totalSizeText": human_size(total_size),
            "categoryCounts": dict(category_counts),
            "sourceModuleCount": category_counts.get("源码模块", 0),
            "scriptCount": category_counts.get("运行脚本", 0),
            "configCount": category_counts.get("参数配置", 0),
            "reportCount": category_counts.get("实验报告", 0),
            "figureCount": len(figures),
            "functionCount": len(functions),
            "classCount": len(classes),
        },
        "stages": STAGES,
        "keyConclusions": KEY_CONCLUSIONS,
        "files": files,
        "functions": functions,
        "classes": classes,
        "benchmarks": load_benchmarks(),
        "graph": build_graph(files),
        "directories": summarize_by_directory(files),
        "figures": figures,
        "gitStatus": git_status(),
    }
    return payload


def script_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/")


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>frequency_based_rom 项目知识图谱</title>
  <style>
    :root {
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #18212f;
      --muted: #667085;
      --line: #d9dee7;
      --code-bg: #0f172a;
      --code-text: #d8e2f1;
      --blue: #2563eb;
      --teal: #0f766e;
      --amber: #b45309;
      --red: #b42318;
      --green: #15803d;
      --violet: #6d28d9;
      --radius: 8px;
      --shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", Arial, sans-serif;
      line-height: 1.55;
    }
    header {
      background: #ffffff;
      border-bottom: 1px solid var(--line);
      padding: 22px 28px 18px;
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .title-row { display: flex; align-items: flex-start; justify-content: space-between; gap: 18px; }
    h1 { font-size: 24px; margin: 0 0 6px; letter-spacing: 0; }
    .subtitle { color: var(--muted); margin: 0; max-width: 980px; }
    .root-path { font-size: 12px; color: var(--muted); margin-top: 8px; word-break: break-all; }
    .nav {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 14px;
    }
    .nav a, button, .pill {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--text);
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 13px;
      text-decoration: none;
      cursor: pointer;
    }
    button.primary, .nav a.primary { background: var(--blue); color: white; border-color: var(--blue); }
    button:hover, .nav a:hover { border-color: #98a2b3; }
    main { padding: 18px 28px 40px; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(8, minmax(110px, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .metric {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 12px;
      min-height: 78px;
    }
    .metric strong { display: block; font-size: 22px; line-height: 1.1; }
    .metric span { color: var(--muted); font-size: 12px; }
    .layout {
      display: grid;
      grid-template-columns: minmax(560px, 1.35fr) minmax(360px, 0.65fr);
      gap: 14px;
      align-items: start;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .panel h2 {
      font-size: 16px;
      margin: 0;
      padding: 13px 14px;
      border-bottom: 1px solid var(--line);
      background: #fbfcfe;
    }
    .panel-body { padding: 14px; }
    #graph {
      width: 100%;
      min-height: 760px;
      background: #fbfcfe;
      border-bottom: 1px solid var(--line);
      touch-action: none;
      cursor: grab;
      user-select: none;
    }
    #graph.panning { cursor: grabbing; }
    .graph-tools {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      background: #fff;
    }
    input, select {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      font: inherit;
      background: #fff;
      min-width: 180px;
    }
    input:focus, select:focus { outline: 2px solid rgba(37, 99, 235, 0.18); border-color: var(--blue); }
    .detail-title { font-size: 19px; margin: 0 0 8px; }
    .detail-meta { color: var(--muted); font-size: 13px; margin-bottom: 10px; word-break: break-all; }
    .tag-list { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }
    .tag {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 3px 8px;
      font-size: 12px;
      color: #344054;
      background: #f9fafb;
    }
    .section-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-top: 14px;
    }
    .wide { grid-column: 1 / -1; }
    .timeline {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 10px;
    }
    .stage-card, .file-card, .figure-card, .conclusion-card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 12px;
    }
    .stage-card h3, .file-card h3, .figure-card h3 { margin: 0 0 6px; font-size: 15px; }
    .stage-card p, .file-card p, .figure-card p { color: var(--muted); margin: 0 0 10px; font-size: 13px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      vertical-align: top;
      border-bottom: 1px solid var(--line);
      padding: 8px 9px;
    }
    th {
      position: sticky;
      top: 0;
      background: #f8fafc;
      z-index: 2;
      color: #475467;
    }
    tr:hover td { background: #f9fbff; }
    .table-wrap { max-height: 560px; overflow: auto; border: 1px solid var(--line); border-radius: var(--radius); }
    .path { font-family: Consolas, "Cascadia Mono", monospace; word-break: break-all; }
    .source-viewer {
      background: var(--code-bg);
      color: var(--code-text);
      border-radius: var(--radius);
      overflow: auto;
      max-height: 660px;
      border: 1px solid #1e293b;
      font-family: Consolas, "Cascadia Mono", monospace;
      font-size: 12px;
    }
    .source-line {
      display: grid;
      grid-template-columns: 58px minmax(0, 1fr);
      min-height: 20px;
    }
    .source-line .ln {
      color: #94a3b8;
      text-align: right;
      padding: 0 10px;
      border-right: 1px solid #263449;
      user-select: none;
    }
    .source-line .code {
      white-space: pre;
      padding-left: 10px;
    }
    .source-line.hit { background: rgba(245, 158, 11, 0.22); }
    .gallery {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }
    .figure-card img {
      width: 100%;
      height: 220px;
      object-fit: contain;
      background: #f3f4f6;
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .bar {
      height: 8px;
      background: #e5e7eb;
      border-radius: 999px;
      overflow: hidden;
      min-width: 90px;
    }
    .bar > i { display: block; height: 100%; background: var(--teal); }
    .note {
      border-left: 4px solid var(--amber);
      background: #fffbeb;
      padding: 10px 12px;
      border-radius: 6px;
      color: #713f12;
      margin: 10px 0;
    }
    .muted { color: var(--muted); }
    .small { font-size: 12px; }
    .zoom-status {
      align-self: center;
      color: var(--muted);
      font-size: 12px;
      min-width: 66px;
    }
    .graph-help {
      align-self: center;
      color: var(--muted);
      font-size: 12px;
    }
    .hidden { display: none !important; }
    .node text { pointer-events: none; font-size: 12px; fill: #111827; paint-order: stroke; stroke: #fbfcfe; stroke-width: 3px; stroke-linejoin: round; }
    .node circle { cursor: pointer; stroke: #fff; stroke-width: 1.5; }
    .node.selected circle { stroke: #111827; stroke-width: 3; }
    .edge { stroke: #b9c2cf; stroke-opacity: 0.65; }
    @media (max-width: 1180px) {
      .layout { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: repeat(4, minmax(120px, 1fr)); }
    }
    @media (max-width: 720px) {
      header, main { padding-left: 14px; padding-right: 14px; }
      .metrics { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
      .section-grid { grid-template-columns: 1fr; }
      #graph { min-height: 520px; }
    }
  </style>
</head>
<body>
<header>
  <div class="title-row">
    <div>
      <h1>frequency_based_rom 项目知识图谱</h1>
      <p class="subtitle">用中文把项目主线、阶段、源码、配置、报告、图片和大数据路径整理成一个可搜索的项目字典。小型源码/文档可直接查看原文；大型数据、PDF、DOCX 和 NPZ 保留路径索引。</p>
      <div class="root-path" id="rootPath"></div>
    </div>
    <div class="small muted" id="generatedAt"></div>
  </div>
  <nav class="nav">
    <a class="primary" href="#graph-section">知识图谱</a>
    <a href="#timeline-section">阶段路线</a>
    <a href="#benchmarks-section">指标结果</a>
    <a href="#files-section">文件字典</a>
    <a href="#functions-section">函数字典</a>
    <a href="#source-section">原文查看</a>
    <a href="#figures-section">图片结果</a>
  </nav>
</header>
<main>
  <section class="metrics" id="metrics"></section>

  <section id="graph-section" class="layout">
    <div class="panel">
      <h2>交互式知识图谱</h2>
      <div class="graph-tools">
        <input id="graphSearch" placeholder="搜索节点、文件、阶段">
        <select id="graphType">
          <option value="">全部节点</option>
          <option value="stage">阶段</option>
          <option value="file">文件</option>
          <option value="group">分类</option>
        </select>
        <button id="zoomInGraph">放大</button>
        <button id="zoomOutGraph">缩小</button>
        <button id="fitGraph">适配全图</button>
        <button id="resetGraph">重置视图</button>
        <span class="zoom-status" id="zoomStatus">100%</span>
        <span class="graph-help">滚轮缩放，按住空白处拖动画布；点节点看详情。</span>
      </div>
      <svg id="graph" role="img" aria-label="项目知识图谱"></svg>
    </div>
    <aside class="panel">
      <h2>节点详情</h2>
      <div class="panel-body" id="detailPanel"></div>
    </aside>
  </section>

  <section class="section-grid">
    <div class="panel wide" id="overview-section">
      <h2>项目主线结论</h2>
      <div class="panel-body" id="conclusions"></div>
    </div>

    <div class="panel wide" id="timeline-section">
      <h2>阶段路线图</h2>
      <div class="panel-body">
        <div class="timeline" id="timeline"></div>
      </div>
    </div>

    <div class="panel wide" id="benchmarks-section">
      <h2>关键实验指标</h2>
      <div class="panel-body" id="benchmarks"></div>
    </div>

    <div class="panel wide">
      <h2>目录体量</h2>
      <div class="panel-body">
        <div class="table-wrap"><table id="directoryTable"></table></div>
      </div>
    </div>

    <div class="panel wide" id="files-section">
      <h2>全部文件字典</h2>
      <div class="panel-body">
        <div class="graph-tools">
          <input id="fileSearch" placeholder="搜索路径、中文注释、类别">
          <select id="fileCategory"></select>
          <button id="clearFileFilters">清空筛选</button>
        </div>
        <div class="note">这里覆盖仓库中除 `.git`、`.venv`、`tmp` 等环境目录之外的项目内容。超大 CSV/TXT/NPZ/PDF/DOCX 不嵌入原文，避免 HTML 变成几十 GB。</div>
        <div class="table-wrap"><table id="fileTable"></table></div>
      </div>
    </div>

    <div class="panel wide" id="functions-section">
      <h2>源码函数/类字典</h2>
      <div class="panel-body">
        <div class="graph-tools">
          <input id="functionSearch" placeholder="搜索函数、类、中文注释、文件">
          <button id="clearFunctionFilters">清空筛选</button>
        </div>
        <div class="table-wrap"><table id="functionTable"></table></div>
      </div>
    </div>

    <div class="panel wide" id="source-section">
      <h2>原文查看器</h2>
      <div class="panel-body">
        <div id="sourceHeader" class="detail-meta">从文件字典或函数字典中点击“查看原文”。</div>
        <div id="sourceViewer" class="source-viewer"></div>
      </div>
    </div>

    <div class="panel wide" id="figures-section">
      <h2>可视化结果图库</h2>
      <div class="panel-body">
        <div class="graph-tools">
          <input id="figureSearch" placeholder="搜索图片路径、阶段、文件名">
          <button id="clearFigureFilters">清空筛选</button>
        </div>
        <div class="gallery" id="figureGallery"></div>
      </div>
    </div>
  </section>
</main>
<script id="project-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('project-data').textContent);
const fileByPath = new Map(DATA.files.map(f => [f.path, f]));
const stageById = new Map(DATA.stages.map(s => [s.id, s]));
let selectedNodeId = null;
const graphWorld = { width: 2400, height: 1700 };
const graphTransform = { x: 0, y: 0, scale: 0.75, initialized: false };
const graphDrag = { active: false, moved: false, startX: 0, startY: 0, originX: 0, originY: 0 };

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
function fmt(value, digits = 4) {
  if (value === undefined || value === null || value === '') return 'N/A';
  const num = Number(value);
  if (!Number.isFinite(num)) return esc(value);
  if (Math.abs(num) >= 100) return num.toFixed(1);
  if (Math.abs(num) >= 1) return num.toFixed(digits);
  return num.toPrecision(4);
}
function relUrl(path) {
  return encodeURI(path.replace(/\\\\/g, '/'));
}
function copyText(text) {
  navigator.clipboard?.writeText(text).catch(() => {});
}

function renderMetrics() {
  const s = DATA.summary;
  const items = [
    ['文件数', s.fileCount],
    ['源码模块', s.sourceModuleCount],
    ['脚本入口', s.scriptCount],
    ['配置文件', s.configCount],
    ['报告文件', s.reportCount],
    ['图片结果', s.figureCount],
    ['函数/方法', s.functionCount],
    ['总体量', s.totalSizeText],
  ];
  document.getElementById('metrics').innerHTML = items.map(([label, value]) =>
    `<div class="metric"><strong>${esc(value)}</strong><span>${esc(label)}</span></div>`
  ).join('');
  document.getElementById('rootPath').textContent = `项目路径：${DATA.root}`;
  document.getElementById('generatedAt').textContent = `生成时间：${DATA.generatedAt}`;
}

function renderConclusions() {
  const status = DATA.gitStatus.length ? `<div class="note"><strong>当前 Git 工作区有未提交改动：</strong><br>${DATA.gitStatus.map(esc).join('<br>')}</div>` : '';
  const cards = DATA.keyConclusions.map((text, index) =>
    `<div class="conclusion-card"><strong>${index + 1}.</strong> ${esc(text)}</div>`
  ).join('');
  document.getElementById('conclusions').innerHTML = `${status}<div class="timeline">${cards}</div>`;
}

function renderTimeline() {
  document.getElementById('timeline').innerHTML = DATA.stages.map(stage => {
    const links = stage.files.map(path => {
      const f = fileByPath.get(path);
      if (!f) return `<span class="tag">${esc(path)} 缺失</span>`;
      return `<button onclick="openFile('${esc(path)}')">${esc(f.name)}</button>`;
    }).join(' ');
    return `<article class="stage-card">
      <h3>${esc(stage.title)}</h3>
      <p>${esc(stage.cn)}</p>
      <div class="tag-list">${links}</div>
    </article>`;
  }).join('');
}

function renderBenchmarks() {
  const html = DATA.benchmarks.map(block => {
    const rows = block.rows;
    const socValues = rows.map(r => Number(r.median_soc_rmse)).filter(Number.isFinite);
    const maxSoc = Math.max(...socValues, 0.0001);
    const body = rows.map(r => {
      const label = r.display_name || r.method_label || r.method;
      const soc = Number(r.median_soc_rmse);
      const width = Number.isFinite(soc) ? Math.max(2, (soc / maxSoc) * 100) : 0;
      return `<tr>
        <td class="path">${esc(r.method)}</td>
        <td>${esc(label)}</td>
        <td>${esc(r.case_count)}</td>
        <td>${esc(r.warning_count)}</td>
        <td>${fmt(r.median_soc_rmse)}</td>
        <td><div class="bar"><i style="width:${width}%"></i></div></td>
        <td>${fmt(r.median_voltage_rmse_v)}</td>
        <td>${fmt(r.median_runtime_us || r.median_runtime_mean_us, 2)}</td>
        <td>${esc(r.max_ekf_state_limit_count || '0')}</td>
      </tr>`;
    }).join('');
    return `<h3>${esc(block.title)}</h3>
      <p class="detail-meta path">来源：${esc(block.path)}</p>
      <div class="table-wrap"><table>
        <thead><tr><th>英文方法名</th><th>中文/显示名</th><th>case</th><th>warning</th><th>SOC RMSE 中位数</th><th>相对条</th><th>电压 RMSE(V)</th><th>运行时(us)</th><th>state clip</th></tr></thead>
        <tbody>${body}</tbody>
      </table></div>`;
  }).join('');
  document.getElementById('benchmarks').innerHTML = html || '<p class="muted">未找到 method_summary.csv。</p>';
}

function renderDirectoryTable() {
  const rows = DATA.directories.map(r => `<tr>
    <td class="path">${esc(r.dir)}</td><td>${esc(r.mainCategory)}</td><td>${r.count}</td><td>${esc(r.sizeText)}</td>
  </tr>`).join('');
  document.getElementById('directoryTable').innerHTML = `<thead><tr><th>目录</th><th>主要类别</th><th>文件数</th><th>体量</th></tr></thead><tbody>${rows}</tbody>`;
}

function categories() {
  return Array.from(new Set(DATA.files.map(f => f.category))).sort();
}

function renderFileFilters() {
  document.getElementById('fileCategory').innerHTML = '<option value="">全部类别</option>' + categories().map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
}

function renderFileTable() {
  const q = document.getElementById('fileSearch').value.trim().toLowerCase();
  const cat = document.getElementById('fileCategory').value;
  const rows = DATA.files.filter(f => {
    if (cat && f.category !== cat) return false;
    const hay = `${f.path} ${f.category} ${f.meaning} ${f.stage || ''}`.toLowerCase();
    return !q || hay.includes(q);
  }).slice(0, 1600).map(f => {
    const sourceButton = f.isTextEmbedded
      ? `<button onclick="openFile('${esc(f.path)}')">查看原文</button>`
      : `<button onclick="showFileDetail('${esc(f.path)}')">看路径</button>`;
    const imageButton = f.isImage ? `<button onclick="openFigure('${esc(f.path)}')">看图</button>` : '';
    return `<tr>
      <td>${esc(f.category)}</td>
      <td class="path">${esc(f.path)}</td>
      <td>${esc(f.meaning)}</td>
      <td>${esc(f.sizeText)}</td>
      <td>${esc(f.modified)}</td>
      <td>${sourceButton} ${imageButton}</td>
    </tr>`;
  }).join('');
  document.getElementById('fileTable').innerHTML = `<thead><tr><th>类别</th><th>路径</th><th>中文功能注释</th><th>大小</th><th>修改时间</th><th>操作</th></tr></thead><tbody>${rows}</tbody>`;
}

function renderFunctionTable() {
  const q = document.getElementById('functionSearch').value.trim().toLowerCase();
  const items = DATA.functions.concat(DATA.classes);
  const rows = items.filter(fn => {
    const hay = `${fn.name} ${fn.kind} ${fn.file} ${fn.cn} ${fn.doc}`.toLowerCase();
    return !q || hay.includes(q);
  }).slice(0, 1200).map(fn => `<tr>
    <td>${esc(fn.kind)}</td>
    <td class="path">${esc(fn.name)}</td>
    <td>${esc(fn.cn)}</td>
    <td class="path">${esc(fn.file)}:${fn.line}</td>
    <td><button onclick="openFile('${esc(fn.file)}', ${fn.line})">跳到源码</button></td>
  </tr>`).join('');
  document.getElementById('functionTable').innerHTML = `<thead><tr><th>类型</th><th>英文符号</th><th>中文功能注释</th><th>位置</th><th>操作</th></tr></thead><tbody>${rows}</tbody>`;
}

function renderFigures() {
  const q = document.getElementById('figureSearch').value.trim().toLowerCase();
  const rows = DATA.figures.filter(f => {
    const hay = `${f.path} ${f.category} ${f.meaning} ${f.stage || ''}`.toLowerCase();
    return !q || hay.includes(q);
  }).slice(0, 120).map(f => `<article class="figure-card">
      <img loading="lazy" src="${relUrl(f.path)}" alt="${esc(f.name)}">
      <h3>${esc(f.name)}</h3>
      <p class="path">${esc(f.path)}</p>
      <p>${esc(f.meaning)}</p>
      <button onclick="showFileDetail('${esc(f.path)}')">查看路径</button>
    </article>`).join('');
  document.getElementById('figureGallery').innerHTML = rows || '<p class="muted">没有匹配的图片。</p>';
}

function graphViewport() {
  const svg = document.getElementById('graph');
  return { svg, width: svg.clientWidth || 1100, height: svg.clientHeight || 760 };
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function updateGraphTransform() {
  const content = document.getElementById('graphContent');
  if (content) {
    content.setAttribute('transform', `translate(${graphTransform.x.toFixed(2)},${graphTransform.y.toFixed(2)}) scale(${graphTransform.scale.toFixed(4)})`);
  }
  const status = document.getElementById('zoomStatus');
  if (status) status.textContent = `${Math.round(graphTransform.scale * 100)}%`;
}

function focusGraphOverview(redraw = true) {
  const { width, height } = graphViewport();
  graphTransform.scale = clamp(Math.min(width / 1450, height / 980), 0.52, 0.92);
  graphTransform.x = width / 2 - (graphWorld.width / 2) * graphTransform.scale;
  graphTransform.y = height / 2 - (graphWorld.height / 2) * graphTransform.scale;
  graphTransform.initialized = true;
  if (redraw) renderGraph();
  else updateGraphTransform();
}

function fitGraphToView(redraw = true) {
  const { width, height } = graphViewport();
  graphTransform.scale = Math.min(width / graphWorld.width, height / graphWorld.height) * 0.94;
  graphTransform.x = (width - graphWorld.width * graphTransform.scale) / 2;
  graphTransform.y = (height - graphWorld.height * graphTransform.scale) / 2;
  graphTransform.initialized = true;
  if (redraw) renderGraph();
  else updateGraphTransform();
}

function zoomGraph(factor, centerX, centerY) {
  const oldScale = graphTransform.scale;
  const nextScale = clamp(oldScale * factor, 0.24, 2.8);
  const worldX = (centerX - graphTransform.x) / oldScale;
  const worldY = (centerY - graphTransform.y) / oldScale;
  graphTransform.scale = nextScale;
  graphTransform.x = centerX - worldX * nextScale;
  graphTransform.y = centerY - worldY * nextScale;
  updateGraphTransform();
}

function graphNodePositions(nodes, links, radii) {
  const cx = graphWorld.width / 2;
  const cy = graphWorld.height / 2;
  const files = nodes.filter(n => n.type === 'file');
  const stages = nodes.filter(n => n.type === 'stage');
  const groups = nodes.filter(n => n.type === 'group');
  nodes.forEach(n => {
    if (n.type === 'root') {
      n.x = cx;
      n.y = cy;
    } else if (n.type === 'group') {
      const i = groups.findIndex(g => g.id === n.id);
      const angle = -Math.PI / 2 + (i / Math.max(groups.length, 1)) * Math.PI * 2;
      n.x = cx + Math.cos(angle) * 185;
      n.y = cy + Math.sin(angle) * 145;
    } else if (n.type === 'stage') {
      const i = stages.findIndex(s => s.id === n.id);
      const angle = -Math.PI / 2 + (i / Math.max(stages.length, 1)) * Math.PI * 2;
      n.x = cx + Math.cos(angle) * 430;
      n.y = cy + Math.sin(angle) * 320;
    } else {
      const i = files.findIndex(f => f.id === n.id);
      const ring = 640 + (i % 4) * 135;
      const angle = -Math.PI / 2 + (i / Math.max(files.length, 1)) * Math.PI * 2 * 4.0;
      n.x = cx + Math.cos(angle) * ring;
      n.y = cy + Math.sin(angle) * (ring * 0.68);
    }
  });
  const nodeMap = new Map(nodes.map(n => [n.id, n]));
  for (let iter = 0; iter < 360; iter++) {
    for (const l of links) {
      const a = nodeMap.get(l.source), b = nodeMap.get(l.target);
      if (!a || !b) continue;
      const dx = b.x - a.x, dy = b.y - a.y;
      const dist = Math.sqrt(dx*dx + dy*dy) || 1;
      const target = (a.type === 'root' || b.type === 'root') ? 210 : (a.type === 'stage' || b.type === 'stage') ? 170 : 135;
      const force = (dist - target) * 0.009;
      const fx = dx / dist * force, fy = dy / dist * force;
      if (a.type !== 'root') { a.x += fx; a.y += fy; }
      if (b.type !== 'root') { b.x -= fx; b.y -= fy; }
    }
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i], b = nodes[j];
        const dx = b.x - a.x, dy = b.y - a.y;
        const d2 = dx*dx + dy*dy || 1;
        const min = (radii[a.type] || 8) + (radii[b.type] || 8) + (a.type === 'file' || b.type === 'file' ? 48 : 36);
        if (d2 < min * min) {
          const d = Math.sqrt(d2);
          const push = (min - d) * 0.04;
          const fx = dx / d * push, fy = dy / d * push;
          if (a.type !== 'root') { a.x -= fx; a.y -= fy; }
          if (b.type !== 'root') { b.x += fx; b.y += fy; }
        }
      }
    }
    for (const n of nodes) {
      if (n.type === 'root') continue;
      n.x += (cx - n.x) * 0.00035;
      n.y += (cy - n.y) * 0.00035;
      n.x = clamp(n.x, 70, graphWorld.width - 70);
      n.y = clamp(n.y, 60, graphWorld.height - 60);
    }
  }
  return nodeMap;
}

function renderGraph() {
  const { svg, width, height } = graphViewport();
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const typeFilter = document.getElementById('graphType').value;
  const q = document.getElementById('graphSearch').value.trim().toLowerCase();
  const nodes = DATA.graph.nodes.map((n, i) => ({...n, index: i}));
  const links = DATA.graph.links.map(l => ({...l}));
  const colors = {root:'#111827', group:'#2563eb', stage:'#0f766e', file:'#b45309'};
  const radii = {root:26, group:19, stage:17, file:11};
  const nodeMap = graphNodePositions(nodes, links, radii);
  if (!graphTransform.initialized) focusGraphOverview(false);
  function visible(n) {
    if (typeFilter && n.type !== typeFilter) return false;
    if (!q) return true;
    const hay = `${n.label} ${n.id} ${n.type}`.toLowerCase();
    return hay.includes(q);
  }
  const edgeHtml = links.map(l => {
    const a = nodeMap.get(l.source), b = nodeMap.get(l.target);
    if (!a || !b) return '';
    const dim = (typeFilter || q) && (!visible(a) && !visible(b));
    return `<line class="edge" x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" style="opacity:${dim ? 0.06 : 0.62}"></line>`;
  }).join('');
  const nodeHtml = nodes.map(n => {
    const isVisible = visible(n);
    const opacity = isVisible ? 1 : 0.10;
    const selected = selectedNodeId === n.id ? ' selected' : '';
    const labelLimit = n.type === 'file' ? 30 : 36;
    const label = n.label.length > labelLimit ? n.label.slice(0, labelLimit - 1) + '…' : n.label;
    return `<g class="node${selected}" data-id="${esc(n.id)}" transform="translate(${n.x.toFixed(1)},${n.y.toFixed(1)})" style="opacity:${opacity}">
      <circle r="${radii[n.type] || 10}" fill="${colors[n.type] || '#64748b'}"></circle>
      <text x="${(radii[n.type] || 10) + 7}" y="4">${esc(label)}</text>
    </g>`;
  }).join('');
  svg.innerHTML = `<g id="graphContent">${edgeHtml}${nodeHtml}</g>`;
  updateGraphTransform();
  svg.querySelectorAll('.node').forEach(el => el.addEventListener('click', event => {
    if (graphDrag.moved) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    selectGraphNode(el.dataset.id);
  }));
}

function bindGraphInteractions() {
  const { svg } = graphViewport();
  if (svg.dataset.bound === 'true') return;
  svg.dataset.bound = 'true';
  svg.addEventListener('wheel', event => {
    event.preventDefault();
    const rect = svg.getBoundingClientRect();
    const factor = event.deltaY < 0 ? 1.16 : 0.86;
    zoomGraph(factor, event.clientX - rect.left, event.clientY - rect.top);
  }, { passive: false });
  svg.addEventListener('pointerdown', event => {
    graphDrag.active = true;
    graphDrag.moved = false;
    graphDrag.startX = event.clientX;
    graphDrag.startY = event.clientY;
    graphDrag.originX = graphTransform.x;
    graphDrag.originY = graphTransform.y;
    svg.classList.add('panning');
    svg.setPointerCapture?.(event.pointerId);
  });
  svg.addEventListener('pointermove', event => {
    if (!graphDrag.active) return;
    const dx = event.clientX - graphDrag.startX;
    const dy = event.clientY - graphDrag.startY;
    if (Math.abs(dx) + Math.abs(dy) > 4) graphDrag.moved = true;
    graphTransform.x = graphDrag.originX + dx;
    graphTransform.y = graphDrag.originY + dy;
    updateGraphTransform();
  });
  function stopPan(event) {
    if (!graphDrag.active) return;
    graphDrag.active = false;
    svg.classList.remove('panning');
    svg.releasePointerCapture?.(event.pointerId);
    setTimeout(() => { graphDrag.moved = false; }, 80);
  }
  svg.addEventListener('pointerup', stopPan);
  svg.addEventListener('pointercancel', stopPan);
  svg.addEventListener('pointerleave', stopPan);
}

function selectGraphNode(id) {
  selectedNodeId = id;
  const node = DATA.graph.nodes.find(n => n.id === id);
  renderGraph();
  if (!node) return;
  if (node.ref === 'project') showProjectDetail();
  else if (node.ref.startsWith('stage:')) showStageDetail(node.ref.slice(6));
  else if (node.ref.startsWith('file:')) showFileDetail(node.ref.slice(5));
  else if (node.ref.startsWith('category:')) showCategoryDetail(node.ref.slice(9));
}

function showProjectDetail() {
  document.getElementById('detailPanel').innerHTML = `<h3 class="detail-title">项目总览</h3>
    <p>这是一个围绕锂离子电池 P2D/DFN 高保真模型、频域降阶 ROM、LPV 输出融合、SOC 观测器、EKF 扩展和公开数据验证的研究型工程仓库。</p>
    <div class="tag-list">${Object.entries(DATA.summary.categoryCounts).map(([k,v]) => `<span class="tag">${esc(k)} ${v}</span>`).join('')}</div>
    <button onclick="document.getElementById('files-section').scrollIntoView()">查看全部文件字典</button>`;
}
function showCategoryDetail(category) {
  const files = DATA.files.filter(f => f.category === category);
  document.getElementById('detailPanel').innerHTML = `<h3 class="detail-title">${esc(category)}</h3>
    <p>${files.length} 个文件。点击下方按钮会筛选文件字典。</p>
    <button onclick="filterCategory('${esc(category)}')">筛选此类别</button>`;
}
function showStageDetail(stageId) {
  const stage = stageById.get(stageId);
  if (!stage) return;
  const fileLinks = stage.files.map(path => {
    const f = fileByPath.get(path);
    return f ? `<li><button onclick="openFile('${esc(path)}')">${esc(path)}</button><br><span class="muted">${esc(f.meaning)}</span></li>` : `<li class="path">${esc(path)} 缺失</li>`;
  }).join('');
  document.getElementById('detailPanel').innerHTML = `<h3 class="detail-title">${esc(stage.title)}</h3>
    <p>${esc(stage.cn)}</p>
    <h4>关键文件</h4><ul>${fileLinks}</ul>`;
}
function showFileDetail(path) {
  const f = fileByPath.get(path);
  if (!f) return;
  const sourceButton = f.isTextEmbedded ? `<button class="primary" onclick="openFile('${esc(path)}')">查看原文</button>` : '';
  const img = f.isImage ? `<img src="${relUrl(f.path)}" style="width:100%;max-height:320px;object-fit:contain;border:1px solid var(--line);border-radius:6px;background:#f3f4f6">` : '';
  document.getElementById('detailPanel').innerHTML = `<h3 class="detail-title">${esc(f.name)}</h3>
    <div class="detail-meta path">${esc(f.path)}<br>${esc(f.absPath)}</div>
    <div class="tag-list"><span class="tag">${esc(f.category)}</span><span class="tag">${esc(f.sizeText)}</span><span class="tag">${esc(f.modified)}</span>${f.stage ? `<span class="tag">${esc(f.stage)}</span>` : ''}</div>
    <p>${esc(f.meaning)}</p>
    ${img}
    <div class="tag-list">${sourceButton}<button onclick="copyText('${esc(f.absPath).replace(/\\\\/g, '\\\\\\\\')}')">复制绝对路径</button></div>
    ${!f.isTextEmbedded ? '<div class="note">该文件未嵌入原文，通常是二进制、大型数据或超大报告。请使用上面的路径打开。</div>' : ''}`;
}
function filterCategory(category) {
  document.getElementById('fileCategory').value = category;
  document.getElementById('files-section').scrollIntoView();
  renderFileTable();
}

function openFile(path, line) {
  showFileDetail(path);
  renderSource(path, line || 1);
  document.getElementById('source-section').scrollIntoView();
}
function openFigure(path) {
  showFileDetail(path);
  document.getElementById('figures-section').scrollIntoView();
}
function renderSource(path, line) {
  const f = fileByPath.get(path);
  const header = document.getElementById('sourceHeader');
  const viewer = document.getElementById('sourceViewer');
  if (!f) return;
  header.innerHTML = `<strong>${esc(f.path)}</strong> <span class="muted">${esc(f.meaning)}</span>`;
  if (!f.isTextEmbedded) {
    viewer.innerHTML = `<div style="padding:16px;color:#e5e7eb">未嵌入原文。文件路径：${esc(f.absPath)}</div>`;
    return;
  }
  const lines = String(f.source || '').split('\\n');
  viewer.innerHTML = lines.map((text, i) => {
    const n = i + 1;
    return `<div class="source-line ${n === line ? 'hit' : ''}" id="src-line-${n}"><span class="ln">${n}</span><span class="code">${esc(text)}</span></div>`;
  }).join('');
  if (f.truncated) {
    viewer.innerHTML += `<div class="source-line"><span class="ln">...</span><span class="code">文件过大，网页只嵌入前 ${lines.length} 行预览。完整路径：${esc(f.absPath)}</span></div>`;
  }
  setTimeout(() => {
    const el = document.getElementById(`src-line-${line}`);
    if (el) el.scrollIntoView({block: 'center'});
  }, 20);
}

document.getElementById('graphSearch').addEventListener('input', renderGraph);
document.getElementById('graphType').addEventListener('change', renderGraph);
document.getElementById('zoomInGraph').addEventListener('click', () => {
  const { width, height } = graphViewport();
  zoomGraph(1.2, width / 2, height / 2);
});
document.getElementById('zoomOutGraph').addEventListener('click', () => {
  const { width, height } = graphViewport();
  zoomGraph(0.84, width / 2, height / 2);
});
document.getElementById('fitGraph').addEventListener('click', () => fitGraphToView(false));
document.getElementById('resetGraph').addEventListener('click', () => {
  document.getElementById('graphSearch').value = '';
  document.getElementById('graphType').value = '';
  selectedNodeId = null;
  focusGraphOverview(false);
  renderGraph();
  showProjectDetail();
});
document.getElementById('fileSearch').addEventListener('input', renderFileTable);
document.getElementById('fileCategory').addEventListener('change', renderFileTable);
document.getElementById('clearFileFilters').addEventListener('click', () => {
  document.getElementById('fileSearch').value = '';
  document.getElementById('fileCategory').value = '';
  renderFileTable();
});
document.getElementById('functionSearch').addEventListener('input', renderFunctionTable);
document.getElementById('clearFunctionFilters').addEventListener('click', () => {
  document.getElementById('functionSearch').value = '';
  renderFunctionTable();
});
document.getElementById('figureSearch').addEventListener('input', renderFigures);
document.getElementById('clearFigureFilters').addEventListener('click', () => {
  document.getElementById('figureSearch').value = '';
  renderFigures();
});
window.addEventListener('resize', () => renderGraph());

renderMetrics();
renderConclusions();
renderTimeline();
renderBenchmarks();
renderDirectoryTable();
renderFileFilters();
renderFileTable();
renderFunctionTable();
renderFigures();
bindGraphInteractions();
renderGraph();
showProjectDetail();
</script>
</body>
</html>
"""


def build_html() -> str:
    payload = build_payload()
    return HTML_TEMPLATE.replace("__DATA__", script_json(payload))


def main() -> None:
    html_text = build_html()
    OUTPUT.write_text(html_text, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({human_size(OUTPUT.stat().st_size)})")


if __name__ == "__main__":
    main()
