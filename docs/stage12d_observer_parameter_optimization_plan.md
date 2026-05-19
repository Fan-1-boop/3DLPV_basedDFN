# Stage 12D SOC Observer Parameter Optimization Plan

Date: 2026-05-15

Implementation note:

- V1 implementation uses deterministic Sobol quasi-random search plus local refinement.
- Optuna is not used because it is not part of the current project dependencies.
- Implemented entrypoint: `scripts/run_stage12d_observer_parameter_optimization.py`.

## Summary

Stage 12D 的目标是系统优化当前主线 SOC 估计器参数。优化对象是 `ThermalLPVSOCObserver`，即：

```text
标称容量 SOC 库仑积分
+ thermal LPV 端电压预测
+ 端电压残差 SOC 校正
```

本阶段不重新生成 DFN truth，不重新生成 Stage 11 LPV 频响和 ROM。第一版只基于已有 Stage 12C full trace 做 observer replay，因此优化速度应远快于重新跑 PyBaMM DFN。

当前主线参数为：

```text
gain = 0.10
residual_filter_tau_s = 2.0
max_abs_soc_correction_per_step = 1.0e-3
current_bias_filter_tau_s = 10.0
temperature_filter_tau_s = 30.0
min_abs_slope_v_per_soc = 0.2
```

已有手工扫描显示：

- `max_abs_soc_correction_per_step = 1e-3` 有效但偏保守。
- `5e-3, gain=0.05` 给出最低 overall median SOC RMSE。
- `5e-3, gain=0.075` 更均衡，warning 更少，voltage RMSE 更好。
- `5e-3, gain=0.10` 电压 RMSE 最好，但 fresh 和 temperature-bias SOC RMSE 更容易劣化。

因此 Stage 12D 不应只最大化电压拟合，也不能只最小化 overall SOC RMSE。目标函数必须同时约束 fresh、temperature-bias、sensor-bias 和 aging-stress。

## Optimization Scope

### In Scope

- 优化 thermal SOC observer 在线参数。
- 使用 Stage 12C full trace replay 作为快速评估。
- 输出 trial-level、suite-level 和 final candidate 报告。
- 从优化结果中选出 2 到 3 组候选参数。
- 最终候选需要在 full Stage 12C replay 和 Stage 13 aging replay 上复验。

### Out of Scope

- 不重跑 Stage 10 DFN truth。
- 不重跑 Stage 11 frequency response / Loewner / LPV。
- 不修改 thermal LPV 模型结构。
- 不引入 SOC residual compensation。
- 不做 SOH 联合估计。
- 不把 `capacity_scale` 当作普通在线参数优化项。

## Parameters

第一版优化 5 个参数：

| Parameter | Suggested range | Scale | Reason |
| --- | ---: | --- | --- |
| `gain` | `0.02` to `0.20` | linear | 控制电压残差转 SOC correction 的强度 |
| `residual_filter_tau_s` | `0.5` to `10.0` | log or linear | 控制电压残差低通滤波速度 |
| `max_abs_soc_correction_per_step` | `5e-4` to `1e-2` first round | log | 控制单步 SOC correction 限幅 |
| `current_bias_filter_tau_s` | `3.0` to `30.0` | log | 控制 C-rate 调度慢偏置 |
| `temperature_filter_tau_s` | `5.0` to `90.0` | log | 控制温度调度慢滤波 |

第二版可选加入：

| Parameter | Suggested range | Reason |
| --- | ---: | --- |
| `min_abs_slope_v_per_soc` | `0.1` to `0.5` | 平台区保护阈值，第一版先固定 |
| `slope_step_soc` | `0.002` to `0.01` | 斜率有限差分步长，通常不优先优化 |

### Correction Limit Range Rationale

`max_abs_soc_correction_per_step` 第一轮建议设为：

```text
5e-4 to 1e-2
```

原因：

- 当前值 `1e-3` 已经有效。
- 手工测试中 `5e-3` 是有竞争力的候选。
- `1e-2` 与 `1e-1` 的结果几乎一致，说明当前数据下 correction 很少需要超过 `1e-2`。
- 采样周期 `dt = 1s`，`1e-2` 已经表示每秒最多修正 `1% SOC`，继续扩大容易让估计器过度追电压残差。

扩展规则：

- 如果第一轮最优参数贴着 `1e-2` 上界，再扩大到 `5e-2`。
- 只有当 `5e-2` 仍贴边，才考虑 `1e-1`。
- 扩大范围时必须加入 stronger penalty，防止温度偏差和噪声下过校正。

## Data Split

优化必须区分 tuning、validation 和 final holdout，避免用同一批工况调参再宣称提升。

### Tuning Set

用于优化算法计算目标函数。

```text
fresh_main:
  hppc_validation
  dst_like_dynamic
  low_soc_high_current

aging_stress:
  hppc_validation
  dst_like_dynamic

sensor_bias:
  hppc_validation

temperature_bias:
  dst_like_dynamic
```

### Validation Set

用于筛选 top trials，优化器不能直接看到。

```text
fresh_main:
  fuds_like_dynamic
  udds_like_mild
  mixed_charge_discharge
  high_soc_charge
  constant_1c_discharge

aging_stress:
  constant_1c_discharge

sensor_bias:
  fuds_like_dynamic

temperature_bias:
  low_soc_high_current
```

### Final Full Replay

最终候选必须在完整 Stage 12C full trace 上重放：

```text
228 cases
912 method rows if all four methods are included
thermal observer replay at minimum
```

## Objective Function

第一版建议使用单目标加权分数。分数越低越好：

```text
J =
  1.0 * median_SOC_RMSE_all
  + 0.5 * p90_SOC_RMSE_all
  + 0.1 * median_voltage_RMSE_all
  + 0.0002 * warning_count
  + 0.02 * median_saturation_fraction
  + fresh_degradation_penalty
  + temperature_bias_degradation_penalty
  + clip_penalty
```

其中：

```text
fresh_degradation_penalty =
  0.02 * max(0, fresh_SOC_RMSE - baseline_fresh_SOC_RMSE)

temperature_bias_degradation_penalty =
  0.03 * max(0, temperature_bias_SOC_RMSE - baseline_temperature_bias_SOC_RMSE)

clip_penalty =
  0.01 * max(0, max_lpv_clip_count - baseline_max_lpv_clip_count)
  + 0.01 * max(0, max_temperature_clip_count - baseline_max_temperature_clip_count)
```

Baseline values come from current Stage 12C full run:

```text
overall median SOC RMSE = 0.0143019
overall p90 SOC RMSE = 0.051011
overall median voltage RMSE = 0.00888771 V
warning count = 38
fresh_main median SOC RMSE = 0.025516
temperature_bias median SOC RMSE = 0.030190
```

The objective intentionally penalizes degrading fresh and temperature-bias SOC RMSE, because early manual tests showed aggressive correction improves aging/sensor and voltage RMSE but can worsen temperature-bias SOC.

## Optimization Algorithm

Recommended first algorithm:

```text
Optuna TPE Bayesian optimization
```

Reason:

- This is a low-dimensional black-box optimization problem.
- Each trial is moderately cheap because it replays observer traces instead of solving DFN.
- Parameters have mixed scales and nonlinear interactions.
- TPE gives useful trial history and parameter importance.

Suggested first run:

```text
trials = 150 to 300
sampler = TPESampler(seed=120260)
pruner = MedianPruner
```

Alternative algorithms:

| Algorithm | Use case | Tradeoff |
| --- | --- | --- |
| Random search | Baseline sanity check | Simple but less sample efficient |
| Grid search | Small 2D/3D local refinement | Explodes with more parameters |
| CMA-ES | Continuous local refinement | Less natural for constraints/discrete choices |
| NSGA-II | Pareto tradeoff between SOC and voltage | More complex result selection |

Recommended sequence:

1. TPE optimization for broad search.
2. Local grid around top 5 to 10 candidates.
3. Optional Pareto report for SOC RMSE vs voltage RMSE vs warning count.

## Trial Evaluation Flow

For each trial:

1. Sample observer parameters.
2. Load existing Stage 12C trace CSV files.
3. Replay only `thermal_voltage_observer`.
4. Compute metrics per case:
   - `final_abs_soc_error`
   - `soc_rmse`
   - `voltage_rmse_v`
   - `max_abs_voltage_residual_v`
   - `warning`
   - `lpv_clip_count`
   - `temperature_clip_count`
   - `soc_correction` saturation fraction
   - correction disabled fraction
5. Aggregate metrics by suite and overall.
6. Return objective score.
7. Save trial row to CSV/JSON.

No trial should overwrite Stage 12C official reports. Stage 12D output should be isolated:

```text
data/stage12d_observer_parameter_optimization
reports/stage12d_observer_parameter_optimization
figures/stage12d_observer_parameter_optimization
```

## Candidate Selection

After TPE completes:

1. Sort by tuning score.
2. Keep top 20 trials.
3. Remove candidates that violate hard constraints:
   - warning count greater than baseline by more than `2`
   - fresh SOC RMSE worse than baseline by more than `5%`
   - temperature-bias SOC RMSE worse than baseline by more than `8%`
   - any new in-grid temperature clip in fresh cases
   - correction saturation median greater than `0.10`
4. Replay remaining candidates on validation set.
5. Select 2 to 3 final candidates for full replay.

Recommended labels:

```text
baseline
best_soc
best_voltage
balanced
```

## Acceptance Criteria

A candidate can replace the mainline only if:

- Full Stage 12C replay has failed rows `0`.
- Fresh in-grid temperature clip count remains `0`.
- Fresh in-grid LPV clip count remains `0`.
- Overall median SOC RMSE is not worse than baseline.
- Overall p90 SOC RMSE is not worse than baseline by more than `2%`.
- Warning count is not higher than baseline.
- Median voltage RMSE improves by at least `5%`, or SOC RMSE improves by at least `5%`.
- Temperature-bias SOC RMSE does not degrade by more than `8%`.
- Stage 13 aging-stress replay remains better than current mainline or improves it.

If no candidate satisfies these, keep the current mainline and record the optimization result as negative evidence.

## Expected Output Files

```text
configs/stage12d_observer_parameter_optimization.yaml
scripts/run_stage12d_observer_parameter_optimization.py
reports/stage12d_observer_parameter_optimization/trials.csv
reports/stage12d_observer_parameter_optimization/trials.json
reports/stage12d_observer_parameter_optimization/top_candidates.csv
reports/stage12d_observer_parameter_optimization/validation_summary.csv
reports/stage12d_observer_parameter_optimization/full_replay_summary.csv
reports/stage12d_observer_parameter_optimization/optimization_report.md
figures/stage12d_observer_parameter_optimization/pareto_soc_voltage.png
figures/stage12d_observer_parameter_optimization/parameter_importance.png
figures/stage12d_observer_parameter_optimization/suite_tradeoff_heatmap.png
```

## Reporting Requirements

The report should include:

- Baseline parameter table.
- Search space.
- Objective function.
- Tuning/validation split.
- Top 10 trials.
- Parameter importance.
- Suite-level comparison:
  - fresh_main
  - aging_stress
  - sensor_bias
  - temperature_bias
- Pareto plot:
  - x-axis: SOC RMSE
  - y-axis: voltage RMSE
  - color: warning count or saturation fraction
- Final recommendation:
  - keep baseline
  - replace with candidate
  - or run a second-round optimization

## Current Manual-Scan Baseline

Manual replay results before Stage 12D:

| Parameters | warning | median SOC RMSE | p90 SOC RMSE | median voltage RMSE | saturation median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `limit=1e-3, gain=0.10` | 38 | `0.0143019` | `0.051011` | `0.0088877 V` | `0.1669` |
| `limit=5e-3, gain=0.05` | 38 | `0.0134188` | `0.050191` | `0.0088493 V` | `0.0000` |
| `limit=5e-3, gain=0.075` | 35 | `0.0140167` | `0.050782` | `0.0078033 V` | `0.0000` |
| `limit=5e-3, gain=0.10` | 35 | `0.0144416` | `0.051036` | `0.0068461 V` | `0.0000` |

Interpretation:

- `5e-3, gain=0.05` is the best SOC-first manual candidate.
- `5e-3, gain=0.075` is the best balanced manual candidate.
- `5e-3, gain=0.10` is voltage-first but more likely to over-correct in temperature-bias cases.

Stage 12D should use these as sanity-check anchors. If the optimizer cannot beat them, the objective or search space is likely wrong.

## Implementation Notes

- Use cached Stage 12C trace CSVs as input.
- Do not copy large trace data into Stage 12D output.
- Store only metrics and top-candidate trace figures.
- Keep random seeds fixed for reproducibility.
- Make the script resumable by saving trial results after each completed trial.
- Add a `--study-name` and `--storage` option if using Optuna SQLite storage.
- Add `--n-trials`, `--suite`, `--profile`, and `--run-set` filters for fast debugging.

## Recommended Next Step

Implement Stage 12D with Optuna TPE and run:

```powershell
.\.venv\Scripts\python scripts\run_stage12d_observer_parameter_optimization.py --n-trials 200 --fail-fast
```

Then inspect:

```text
reports/stage12d_observer_parameter_optimization/optimization_report.md
```

Only after the report identifies a robust candidate should `configs/stage7_soc_estimator.yaml` be updated.
