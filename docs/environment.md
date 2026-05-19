# 阶段 0：环境说明

## Python 环境

本项目使用仓库内本地虚拟环境 `.venv`。当前已验证的解释器版本为 Python 3.12.7。

创建环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

生成完整依赖锁定文件：

```powershell
.\.venv\Scripts\python -m pip freeze > requirements-lock.txt
```

## 环境验收

运行：

```powershell
.\.venv\Scripts\python scripts\check_environment.py
```

验收项：

- 可以导入 PyBaMM、NumPy、SciPy、control、matplotlib、pandas、PyYAML。
- 可以构造 `pybamm.ParameterValues("Chen2020")`。
- 可以构造等温 DFN/P2D 模型 `pybamm.lithium_ion.DFN(options={"thermal": "isothermal"})`。

## 阶段 1 基准模型入口

运行全部基准工况：

```powershell
.\.venv\Scripts\python scripts\run_stage1_baseline.py --protocol all --fidelity medium_high
```

输出位置：

- 时序数据：`data/stage1/`
- 图像：`figures/stage1/`

这些输出由脚本复现生成，默认不纳入 Git 跟踪。
