# P2D-SOC 后续实验 TODO：Stage 16/18 后续同步版

更新时间：2026-05-20

## 目标

在已有端电压 LPV 与 SOC 估计器基础上，维护当前三维 thermal LPV 主线、Stage 16 EKF 扩展候选、SPMe+EKF 对比基线和后续公开数据验证 / C replay 工作。早期“负极平均固相锂浓度 SOC 残差补偿”链路已完成消融，当前不进入主线。

```text
SOC 库仑积分预测 + 三维 thermal LPV 端电压预测 + 端电压残差校正
```

当前文档的作用是记录后续实验优先级。旧的 SOC internal 任务保留为历史记录；当前最新结论以本文件顶部、`README.md` 和 Stage 12C/16/17/18/19 报告为准。

旧的 `TODO.md` 保留为历史记录；本文件作为后续实验主 TODO。

## 当前代码与结果状态

### 已完成

- 阶段 1-9：二维等温 LPV、SOC observer、鲁棒性验证和 C 参数导出框架已完成。
- 阶段 10-11：no-warmup thermal LPV 主线已完成，`models/thermal_lpv_output_blending` 通过 Stage 11 validation，网格为 `5 × 7 × 5 = 175` 个 workpoints。
- 阶段 12C：宽工况多方法 benchmark 已完成，`thermal_voltage_observer` 在 228 cases 上取得 median SOC RMSE `0.0143019`、median voltage RMSE `0.00888771 V`。
- 阶段 13B：SOC residual/internal 消融已完成，`soc_residual_plus_thermal_voltage_observer` 相对主线 SOC RMSE 改善只有约 `1.98421e-05`，不进入当前主线。
- 阶段 17：SPMe dynamic surrogate EKF 对比已完成。SPMe+EKF 的 median SOC RMSE `0.0133524`，3DLPV 的 median voltage RMSE `0.00888771 V` 更优。
- 阶段 18：主线能力验证与多模型对比已完成。current dynamic EKF 是 SOC/电压精度最优；guarded dynamic EKF 保持接近精度且 max state clip 为 `0`，现作为后续推荐主线候选；原始 3DLPV 主线 runtime 最优，SPMe+EKF warning count 最低。
- 阶段 16：thermal LPV EKF 扩展和 dynamic-gain clip 复查已完成。新 Stage16 基准不再包含 ECM；`thermal_voltage_ekf_dynamic_observer` 在 228 cases 上取得 median SOC RMSE `0.00818928`、median voltage RMSE `0.00699280 V`、warning count `19`、fallback count `0`，作为精度上界/消融对照；`thermal_voltage_ekf_dynamic_guarded_observer` 的 max state clip 为 `0`，是稳健主线候选。
- 阶段 19：公开 drive-cycle 结构验证入口已实现，包含 TU Berlin 数据 loader、统一 trace schema、pilot/full 配置、五种方法 replay、summary/method summary/schema discovery/Markdown report 和代表性图生成。当前本机数据路径为 `data/public/Lithium-Ion Battery Drive Cycle Dataset/2_preprocessed`；pilot 已发现 `60` 个预处理 CSV 并完成 3 个 25C case 回放，full 已覆盖全部 `60` 个预处理 CSV。
- 阶段 20：公开数据轻量标定-验证已完成。使用 25C `BCDC/LA92/HWFET` 标定 `capacity_scale_cal=1.0`、`voltage_bias_cal_v=-0.004 V`、`dynamic_gain_cal=1.19`，并在其余 `57` 条 CSV 上验证。scalar 标定小幅改善原始 thermal observer，但没有降低 guarded EKF 的 state clip。

### 部分完成

- C replay：
  - C 参数包和 C99 参考实现框架已生成。
  - 本机 PATH 中仍未发现 `gcc`、`clang` 或 `cl`，因此桌面 C/Python 逐样本一致性还未完成。
- SOC internal 链路已有代码和全网格/消融产物：
  - `src/p2d_soc/soc_internal.py`
  - `scripts/run_stage4_soc_internal.py`
  - `scripts/run_stage5_soc_internal_lpv.py`
  - `scripts/run_stage7_soc_method_comparison.py`
  - `models/lpv_soc_internal`
  - `reports/stage13b_soc_internal_ablation/full/ablation_report.md`
  - 当前结论是“保留为研究接口，不进入主线”。

### 当前阻塞点

- `reports/stage13_thermal_aging_mismatch/summary.csv` 当前只有 `6` 行，已不是 288-case full aging 结果。如需作为当前证据引用，需要重跑 Stage 13 full。
- 阶段 9 C replay 未通过的原因是本机 PATH 中未找到 `gcc`、`clang` 或 `cl`，不是 C 代码数值失败。
- 当前缺少自测真实实验数据；Stage 19 已先建立并跑通 TU Berlin drive-cycle dataset 的公开数据结构验证入口。由于电芯与 Chen2020/当前 LPV 标定不完全一致，公开数据结果只作为结构验证和跨电芯 mismatch 诊断。
- Stage 16 dynamic-gain 边界复查和 Stage18 current/guarded 复查都已完成：current 版精度最优但 max state clip `462`，guarded 版 max state clip `0` 且仍显著优于 SPMe+EKF 和原始 3DLPV 主线；后续推荐主线采用 guarded，current 保留为精度上界和消融对照。

## 2026-05-19 当前优先级

### P0：修正报告口径

状态：已同步到 `README.md`。

任务：

- [x] 把“thermal observer 所有指标最强”改为更准确的 Stage 18 口径：
  - SPMe+EKF：SOC 中位误差和 warning count 略优。
  - 3DLPV+电压残差校正：端电压预测、运行时间和 aging-stress 结论检查更优。
- [x] 明确 SOC residual/internal 不进入当前主线。
- [x] 明确 Stage 13 当前磁盘 summary 已被小规模复查覆盖。

### P1：公开数据验证第一版

状态：Stage 19 入口已实现；TU Berlin pilot/full 已在本机真实 CSV 上跑通。

任务：

- [x] 建立统一公开数据 trace schema：
  - `time_s`
  - `current_a`
  - `voltage_v`
  - `temperature_k`
  - `reference_soc`
  - `cycle_id`
- [x] 扩展 schema 元数据：`cell_id`、`ambient_temperature_c`、`source_file`、`temperature_source` 和电流符号修正记录。
- [x] 第一版导入 TU Berlin drive-cycle dataset CSV；若电芯与 Chen2020 不一致，报告中只声明为结构验证，不声称无标定跨电芯精确预测。
- [x] 给公开数据验证增加独立报告，比较 `thermal_voltage_observer`、`thermal_voltage_ekf_dynamic_guarded_observer`、`thermal_voltage_ekf_dynamic_observer`、`spme_dynamic_surrogate_ekf` 和 `coulomb_integral_baseline`。
- [x] 无数据路径验证通过：默认数据目录不存在时仍输出 `schema_discovery.csv`、空 `summary.csv/json` 和 Markdown 报告。
- [x] 临时 TU-like CSV smoke 通过：1 个 case、5 个方法均可生成 method summary。
- [x] 下载/解压 TU Berlin 数据，并把配置路径更新为 `data/public/Lithium-Ion Battery Drive Cycle Dataset/2_preprocessed`。
- [x] 跑真实 pilot：
```powershell
.\.venv\Scripts\python scripts\run_stage19_public_drive_cycle_validation.py --run-set pilot --no-figures --fail-fast
```
- [x] 跑 full：
```powershell
.\.venv\Scripts\python scripts\run_stage19_public_drive_cycle_validation.py --run-set full --no-figures --fail-fast
```
- [x] full 结果记录：`60` cases、`300` method rows、无 hard failure；guarded dynamic EKF median SOC RMSE `0.0188992`、median voltage RMSE `0.0238720 V`、warning count `14`、fallback `0`，但 max state clip `8292`。
- [x] 结果口径记录：公开数据上 dynamic EKF 大量贴边说明 Chen2020/当前 LPV 与 LG M50LT 存在动态极化尺度 mismatch，Stage 19 仍只作为结构验证和跨电芯 mismatch 诊断。

### P1B：公开数据轻量标定-验证

状态：Stage 20 已实现并完成 pilot/full。

任务：

- [x] 新增 `configs/stage20_public_calibration_validation.yaml`、`scripts/run_stage20_public_calibration_validation.py` 和 `src/p2d_soc/stage20_public_calibration_validation.py`。
- [x] 复用 Stage19 loader，不重复实现公开数据 schema。
- [x] 使用 calibration split：25C `BCDC/LA92/HWFET`。
- [x] 使用 validation split：未参与标定的 `57` 条 CSV。
- [x] 输出 `calibration_parameters.json`、`summary.csv/json`、`method_summary.csv`、`split_summary.csv` 和 `calibration_validation_report.md`。
- [x] Full 标定参数：`capacity_scale_cal=1.0`、`voltage_bias_cal_v=-0.004 V`、`dynamic_gain_cal=1.19`。
- [x] Validation 结论：`thermal_voltage_observer_calibrated` 相比未标定原始 observer 的 median voltage RMSE 从 `0.0459876 V` 降到 `0.0437508 V`，median SOC RMSE 从 `0.0360151` 降到 `0.0328247`。
- [x] Validation 结论：`thermal_voltage_ekf_dynamic_guarded_calibrated_observer` 相比未标定 guarded EKF 基本无电压收益，state clip 仍高，说明 scalar 标定不足以解释公开数据上的动态 mismatch。
- [ ] 下一轮若要继续增强公开数据证据，优先考虑 OCV/SOC correction table 或 temperature-specific dynamic gain，而不是继续调全局 scalar。

### P2：Stage 16 dynamic-gain 主线化复查

状态：clip 诊断、三组边界/噪声复查、guarded 保护候选和 Stage18 主线推荐口径均已完成；guarded 是后续推荐主线，current 是精度上界/消融候选。

任务：

- [x] 输出 `dynamic_gain_clip_diagnostics.csv`、`dynamic_gain_clip_group_summary.csv` 和 `dynamic_gain_clip_report.md`。
- [x] 复查当前版 `bounds=[0.7, 1.5], q=1e-4`、保守版 `bounds=[0.8, 1.3], q=3e-5`、宽边界诊断版 `bounds=[0.5, 1.5], q=1e-4`。
- [x] 确认当前版和保守版都满足 full median SOC/voltage 门槛，宽边界版仅作为诊断，不作为主线候选。
- [x] 新增 `thermal_voltage_ekf_dynamic_guarded_observer`，只在电流阶跃段更新 `dynamic_gain`；full 结果 max state clip 为 `0`，median SOC RMSE `0.00828827`，median voltage RMSE `0.00755154 V`，warning count `19`，fallback count `0`。
- [x] Stage18 multi-model comparison 同时复查 `thermal_voltage_ekf_dynamic_observer` 与 `thermal_voltage_ekf_dynamic_guarded_observer`，分别覆盖“最优精度”和“推荐主线稳健”口径。
- [x] 输出 `guarded_dynamic_robustness_summary.csv` 和 `guarded_dynamic_robustness_report.md`，确认 guarded 在 228 cases / 110 个分组中 max state clip 和 fallback 均为 `0`。
- [x] 报告中继续把 `dynamic_gain` 定义为经验动态极化 mismatch gain，不声明为完整电阻/SOH 辨识。

### P3：自适应权重方案

状态：待实现；本轮没有接入，避免 EKF 慢状态和权重变化同时影响结论。

任务：

- [ ] 先做 offline shadow replay，不改变在线 observer 输出。
- [ ] 用 residual magnitude、LPV clip、innovation/covariance 诊断形成候选权重。
- [ ] 确认权重方案独立于 Stage16 EKF 慢状态收益后，再决定是否进入在线闭环。

### P4：整理 Stage 17/18/16 论文图表口径

状态：结果已生成，待整理。

任务：

- [x] 使用 `reports/stage18_three_model_comparison/full/stage18_three_model_comparison_report.md` 作为 SPMe+EKF、原始 3DLPV、current dynamic EKF、guarded dynamic EKF 的主对比入口。
- [x] 图表表述统一为：
  - SOC：current dynamic EKF 最优，guarded dynamic EKF 接近。
  - 电压：current dynamic EKF 最优，guarded dynamic EKF 次之，原始 3DLPV 明显优于 SPMe+EKF。
  - 运行时间：原始 3DLPV 最快，SPMe+EKF 和 dynamic EKF 同量级但更慢。
  - 稳健性：guarded dynamic EKF max state clip 为 `0`，current dynamic EKF 有 clip 风险；后续推荐主线采用 guarded。
- [x] 避免把 ECM+EKF 作为唯一强基线；ECM+EKF 只作为简化学术基线。
- [x] 加入 Stage16 full 结果时，明确 dynamic-gain 的经验性质和边界 clip 风险。

### P5：C replay 阻塞解除

状态：待本机安装或配置 C 编译器。

任务：

- [ ] 安装或配置 `gcc`、`clang` 或 `cl`。
- [ ] 重跑：

```powershell
.\.venv\Scripts\python scripts\run_stage9_c_replay.py
```

- [ ] 若 C/Python clean replay 通过，再扩展到 Stage 8/12C representative traces。

### P6：后续模型路线选择

状态：待决策。

候选：

- 强化 SPMe+EKF：围绕 Stage 17 的 SOC 优势做解释、鲁棒性和资源评估。
- 强化 3DLPV/EKF：围绕 guarded dynamic EKF 的 SOC+电压收益、runtime、无 state clip 稳健性做论文主线；current dynamic EKF 作为精度上界/消融对照。
- 强化 ECM：单独重做 HPPC calibration、charge/discharge pulse separation 和 EKF tuning；不要混入当前 3DLPV 主线。

## 阶段 A：补齐 SOC internal 全网格频响与 ROM

状态：未完成

目标：生成 35 个工作点的负极平均固相锂浓度频响、SOC 残差频响和 SOC 残差 ROM。

任务：

- [ ] 复验单点链路：

```powershell
.\.venv\Scripts\python scripts\run_stage3_frequency_response.py --soc 0.50 --crate 1.0 --fidelity medium_high --frequency-profile default --skip-lockin --fail-fast
.\.venv\Scripts\python scripts\run_stage4_soc_internal.py --soc 0.50 --crate 1.0 --fail-fast
```

- [ ] 补跑缺失 `cs_avg_n` 的阶段 3 工作点。建议先跑全网格，保证所有 `response.npz` 输出结构一致：

```powershell
.\.venv\Scripts\python scripts\run_stage3_frequency_response.py --fidelity medium_high --frequency-profile default --skip-lockin --fail-fast
```

- [ ] 检查 35 个工作点均包含：
  - `H__cs_avg_n`
  - `baseline__cs_avg_n`
  - `H__voltage_terminal`
  - `baseline__voltage_terminal`

- [ ] 批量构造 SOC internal 响应并拟合 Loewner ROM：

```powershell
.\.venv\Scripts\python scripts\run_stage4_soc_internal.py --fail-fast
```

验收标准：

- [ ] `models/soc_internal_response_grid/` 下存在 35 个 `response.npz`。
- [ ] `models/soc_internal_residual_rom_grid/` 下存在 35 个 `rom.npz`、`metadata.json`、`model.py`。
- [ ] `reports/stage4_soc_internal/summary.json` 中 `row_count = 35`。
- [ ] 所有 `H_SOC^meas`、`H_SOC^inv`、`H_SOC^res` 有限，无 NaN/Inf。
- [ ] Loewner 报告明确记录每个工作点的阶数、误差、极点稳定化情况。

风险记录：

- SOC 残差项幅值可能很小，低频处相对误差可能被数值噪声放大。判断时应同时看绝对误差和时域贡献，不只看相对误差。
- 若 4 阶不足，可先对失败点尝试 2/3/5/6 阶扫描，再决定是否统一阶数。

## 阶段 B：构建全网格 SOC internal LPV

状态：未完成

目标：基于 35 点 SOC 残差 ROM 构建 `SOC × 慢偏置 C-rate` 调度的 SOC internal LPV 输出融合模型。

任务：

- [ ] 使用全网格 SOC 残差 ROM 生成 LPV 模型：

```powershell
.\.venv\Scripts\python scripts\run_stage5_soc_internal_lpv.py
```

- [ ] 确认输出目录：
  - `models/lpv_soc_internal/`
  - `reports/stage5_soc_internal_lpv/`

- [ ] 验证 LPV 模型接口：
  - `step(current_a, scheduling_soc, dt_s=None)`
  - `frequency_response_at(soc, c_rate, omega_rad_s)`
  - `residual_frequency_response_at(soc, c_rate, omega_rad_s)`

验收标准：

- [ ] `reports/stage5_soc_internal_lpv/summary.json` 中 `passed = true`。
- [ ] 网格点频响回归误差满足配置阈值。
- [ ] 离散极点最大模值小于 1。
- [ ] 所有矩阵和输出有限，无 NaN/Inf。
- [ ] 调度边界 clip 逻辑与端电压 LPV 一致。

## 阶段 C：SOC 方法全工况对比

状态：未完成

目标：比较“原 SOC 估计器”和“带 SOC 残差动态补偿的 SOC internal 估计器”在同一批 DFN 工况下的效果。

对比方法：

- baseline：SOC 库存积分主趋势 + 端电压残差校正。
- candidate：SOC 库存积分主趋势 + SOC 残差动态补偿 + 端电压残差校正。

任务：

- [ ] 先跑 smoke：

```powershell
.\.venv\Scripts\python scripts\run_stage7_soc_method_comparison.py --profile mid_soc_pulse --fidelity smoke --initial-error 0.05 --fail-fast
```

- [ ] 再跑 medium_high 全工况：

```powershell
.\.venv\Scripts\python scripts\run_stage7_soc_method_comparison.py --profile all --fidelity medium_high --initial-error all --fail-fast
```

输出：

- `data/stage7_soc_method_comparison/`
- `reports/stage7_soc_method_comparison/summary.csv`
- `reports/stage7_soc_method_comparison/summary.json`

验收标准：

- [ ] 4 个 profile × 2 个初始误差全部成功。
- [ ] 两种方法均无 NaN/Inf，SOC 不越界。
- [ ] 报告包含：
  - final SOC error
  - SOC RMSE
  - mean absolute SOC error
  - voltage RMSE
  - voltage residual warning
  - LPV clip count
- [ ] 给出明确结论：
  - 若 candidate 明显优于 baseline，则将 SOC 残差补偿固化为主线；
  - 若 candidate 与 baseline 接近，则保留为专利优选实施例和后续老化扩展接口；
  - 若 candidate 劣化，则暂不进入 C 化，只保留实验记录。

## 阶段 D：C 化前补齐

状态：部分完成，受 C 编译器缺失阻塞

目标：完成 PC 端 C/Python 逐点回放一致性验证；若 SOC internal 方法胜出，再扩展 C 参数包。

任务：

- [ ] 安装或配置本机 C 编译器，使以下任一命令可用：
  - `gcc`
  - `clang`
  - `cl`

- [ ] 重跑当前阶段 9 C replay：

```powershell
.\.venv\Scripts\python scripts\run_stage9_c_replay.py
```

- [ ] 若阶段 C 中 candidate 胜出，则扩展 C 导出：
  - 加入 SOC internal LPV 参数；
  - 加入 SOC 残差 ROM 状态；
  - 加入 `soc_residual_dynamic` 输出；
  - 更新 C replay 对比字段。

验收标准：

- [ ] C 程序成功编译。
- [ ] 8 个 clean case 全部通过 C/Python 逐点一致性检查。
- [ ] `soc_hat`、`voltage_pred_v`、端电压残差、滤波残差、调度 C-rate、clip count 满足配置容差。
- [ ] 若扩展 SOC internal C 版本，则新旧 Python/C 结果均有报告对照。

## 阶段 E：报告、日志与专利同步

状态：未完成

目标：把实验结果同步到项目报告和专利文字，避免专利主线与工程验证脱节。

任务：

- [ ] 更新 `reports/stage8_soc_estimator_robustness/robustness_sensitivity_report.md`，追加 SOC internal 对比结论。
- [ ] 更新日志 `logs/YYYY-MM-DD.md`，记录阶段 A-D 每次实验结果。
- [ ] 根据阶段 C 结论修订专利：
  - candidate 胜出：写为主实施方式；
  - candidate 接近 baseline：写为优选实施方式；
  - candidate 劣化：写为可选扩展或删除过强表述。
- [ ] 若更新专利图，保持现有两张图的一致表述：
  - `output/patent_flowchart_A1_A6_white.png`
  - `output/patent_two_stage_architecture_v2.png`

验收标准：

- [ ] TODO、log、报告、专利文本中的技术路线一致。
- [ ] 不再出现“专利写了但代码完全没有验证”的核心链路。
- [ ] 对 SOC 残差补偿的工程收益有明确实验结论。

## 推荐执行顺序

1. 单点复验：`SOC=0.50, C-rate=+1C` 的 `cs_avg_n -> H_SOC^res -> ROM -> LPV -> 方法对比`。
2. 补跑阶段 3 全网格，确保 35 点都有 `cs_avg_n`。
3. 批量生成 35 点 SOC 残差响应和 Loewner ROM。
4. 构建全网格 SOC internal LPV。
5. 跑 medium_high SOC 方法对比。
6. 根据结果决定是否扩展 C 化。
7. 同步报告、日志和专利文本。

## 默认参数与约定

- 参数集：`Chen2020`。
- 温度：当前仍按等温模型处理。
- 频响网格：`SOC = [0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90]`，`C-rate = [-2, -1, 0, 1, 2]`。
- 电流符号：PyBaMM 约定，正电流为放电。
- SOC 估计推荐参数：
  - `gain = 0.10`
  - `residual_filter_tau_s = 2.0 s`
  - `max_abs_soc_correction_per_step = 1.0e-3`
  - `current_bias_filter_tau_s = 10.0 s`
- C 化阶段先使用 `double`，暂不做 `float`、定点化和板端通信。

## 2026-05-11 update: temperature-first / aging-later route

Status: implementation scaffold complete; full medium-high grids still need to be run.

- [x] Fixed SOC internal capacity basis. `Q_eff_Ah` is now derived from electrode geometry, active-material volume fraction, and endpoint concentration span. SOC internal inventory integration and `H_soc_inventory` use `Q_eff_Ah`; terminal-voltage LPV, C-rate definitions, and baseline observer still use Chen2020 nominal `5 Ah`.
- [x] Single-point `SOC=0.50, C-rate=+1C` check now reports `Q_eff_Ah = 5.153198326137169` and low-frequency `|H_soc_measured/H_soc_inventory| = 0.9999852894211719`; the old false `0.97027` capacity-ratio residual is gone.
- [x] Full 35-point Stage 4 SOC internal rerun completed. Low-frequency measured/inventory ratio range is `0.9995041737367746` to `1.000626153589943`; maximum SOC residual response magnitude is `1.8690789485307016e-06`.
- [x] Added Stage 10 thermal truth model: `configs/stage10_thermal_truth.yaml`, `scripts/run_stage10_thermal_truth.py`, `src/p2d_soc/thermal.py`.
- [x] Added Stage 11 thermal voltage LPV pipeline: `configs/stage11_thermal_frequency_response.yaml`, `configs/stage11_thermal_loewner.yaml`, `configs/stage11_thermal_lpv.yaml`, `scripts/run_stage11_thermal_frequency_response.py`, `scripts/run_stage11_thermal_loewner.py`, `scripts/run_stage11_thermal_lpv.py`, `src/p2d_soc/thermal_lpv.py`.
- [x] Added Stage 12 thermal SOC observer comparison: `configs/stage12_thermal_soc_observer.yaml`, `scripts/run_stage12_thermal_soc_observer.py`, `src/p2d_soc/thermal_soc_validation.py`, and `ThermalLPVSOCObserver`.
- [x] Added Stage 13 aging mismatch harness: `configs/stage13_aging_mismatch.yaml`, `scripts/run_stage13_aging_mismatch.py`, `src/p2d_soc/aging_validation.py`.

Next execution order:

1. Run Stage 10 all profiles and all temperature layers.
2. Run Stage 11 full thermal frequency grid, full thermal Loewner grid, then thermal LPV assembly.
3. Run Stage 12 full thermal observer comparison.
4. Run Stage 13 aging mismatch grid; only promote SOC internal to the main C route if it shows a measurable aging-mismatch benefit.

## 2026-05-11 update: Stage 11 full-grid smoke closed loop

Status: Stage 11 full-grid smoke and Stage 12 smoke comparison completed.

- [x] Stage 11 thermal frequency grid completed with `fidelity=smoke`, `frequency-profile=default`, no lock-in:
  - workpoints: `140/140`
  - by temperature: `288.15K=35`, `298.15K=35`, `308.15K=35`, `318.15K=35`
  - failed metadata count: `0`
- [x] Stage 11 thermal Loewner completed with `order=4`:
  - ROM count: `140/140`
  - threshold failures: `0`
  - max fit max relative error by layer: `0.0161`, `0.0177`, `0.0197`, `0.0212`
- [x] Stage 11 thermal LPV assembly completed:
  - model: `models/thermal_lpv_output_blending/thermal_voltage_lpv_model.npz`
  - validation passed: `true`
  - grid regression max abs/rel error: `0.0 / 0.0`
  - max discrete pole magnitude: `0.9987625886273725`
- [x] Stage 12 smoke comparison completed:
  - rows: `48`
  - failed rows: `0`
  - median voltage RMSE: isothermal observer `0.02542 V`, thermal observer `0.01842 V`
  - warning count: open-loop `12`, isothermal observer `6`, thermal observer `5`
  - thermal observer temperature clip appears only in 45C cases, max `241`, as expected from the grid upper bound.

Next execution order:

1. Inspect Stage 12 warning rows, especially `offgrid_dynamic` and 45C clipped cases.
2. Decide whether to add a higher temperature layer, e.g. 50C, before running `medium_high`.
3. If the current 15/25/35/45C grid is accepted, run Stage 11 and Stage 12 with `medium_high`.
4. Then run the Stage 13 aging mismatch grid.

## 2026-05-11 update: added 50C scheduling layer and reran Stage 12 smoke

Status: 50C scheduling upper layer added; Stage 12 smoke is now free of temperature clipping.

- [x] Updated Stage 11 temperature scheduling configs:
  - `configs/stage11_thermal_frequency_response.yaml`: added `50.0C`.
  - `configs/stage11_thermal_loewner.yaml`: added `50.0C`.
  - `configs/stage11_thermal_lpv.yaml`: added `323.15K`.
  - `configs/stage12_thermal_soc_observer.yaml` remains on truth temperatures `15/25/35/45C`.
- [x] Supplemented only the 50C Stage 11 frequency grid:
  - command: `.\.venv\Scripts\python scripts\run_stage11_thermal_frequency_response.py --temperature-c 50 --fidelity smoke --frequency-profile default --skip-lockin --fail-fast`
  - workpoints: `35/35`
  - failed metadata count: `0`
- [x] Supplemented only the 50C Stage 11 Loewner ROM layer:
  - command: `.\.venv\Scripts\python scripts\run_stage11_thermal_loewner.py --temperature-c 50 --fidelity smoke --frequency-profile default --order 4 --fail-fast`
  - ROM count: `35/35`
  - threshold failures: `0`
- [x] Rebuilt the 5-layer Stage 11 thermal LPV:
  - temperature grid: `288.15/298.15/308.15/318.15/323.15K`
  - workpoints: `175`
  - validation passed: `true`
  - grid regression max abs/rel error: `0.0 / 0.0`
  - max discrete pole magnitude: `0.9987625886273725`
- [x] Reran Stage 12 smoke:
  - rows: `48`
  - failed rows: `0`
  - max temperature clip count: `0`
  - max LPV clip count: `0`
  - warning count: open-loop `12`, isothermal observer `6`, thermal observer `4`
  - median voltage RMSE: isothermal observer `0.025418 V`, thermal observer `0.017071 V`
  - median SOC RMSE: isothermal observer `0.024479`, thermal observer `0.022222`

Next execution order:

1. Run the 5-layer Stage 11/12 thermal chain at `medium_high`.
2. Inspect remaining thermal observer warning rows; current smoke warnings are mainly low-SOC/off-grid residual cases, not temperature clipping.
3. If `medium_high` remains stable, run the Stage 13 aging mismatch grid.
4. Decide whether SOC internal should stay as an aging extension interface or return to the main estimator path based on Stage 13 benefit.

## 2026-05-12 update: Stage 10 medium_high passed; Stage 11 medium_high frequency is runtime-blocked

Status: conservative `medium_high` run started, but stopped before Loewner/LPV/Stage 12 because Stage 11 frequency extraction is not yet computationally feasible with the current default setup.

- [x] Archived the 5-layer smoke summaries before overwrite:
  - `reports/archive/2026-05-12_5layer_smoke_before_medium_high/stage11_thermal_lpv_summary.json`
  - `reports/archive/2026-05-12_5layer_smoke_before_medium_high/stage12_thermal_soc_observer_summary.json`
- [x] Stage 10 thermal truth `medium_high` completed:
  - command: `.\.venv\Scripts\python scripts\run_stage10_thermal_truth.py --profile all --temperature-c all --fidelity medium_high --fail-fast`
  - cases: `16/16`
  - failed rows: `0`
  - voltage cutoff count: `0`
  - nonfinite output count: `0`
  - max temperature rise: `3.2439386537145083 K`
  - max cell temperature: `320.40551258045303 K`, still below the 50C scheduling upper layer `323.15 K`
- [ ] Stage 11 thermal frequency `medium_high/default` is blocked by runtime:
  - default `casadi safe` 15C single-layer run hit a 1-hour timeout after only `2/35` completed workpoints.
  - completed points were both ordinary non-lock-in points: `SOC=0.10, C-rate=-2C/-1C`.
  - `C-rate=0` is the immediate bottleneck because the default profile uses the longest response window.
  - `idaklu` is available but failed on `SOC=0.10, C-rate=0C` with `IDA_ERR_FAIL`.
  - `casadi fast` did not solve the same `C-rate=0` point within a 20-minute probe.

Next execution order:

1. Do not run Stage 11 Loewner/LPV or Stage 12 `medium_high` until the Stage 11 frequency blocker is resolved.
2. Choose a computational strategy for Stage 11 `medium_high`, for example:
   - introduce a dedicated `medium_high_lite` frequency profile with a shorter `0C` response window,
   - split `C-rate=0` into a lower-frequency offline batch and run nonzero C-rates first,
   - or keep full `default` but run it as a long detached batch with explicit resume/checkpoint semantics.
3. After a full accepted 175-point frequency grid exists, rerun Loewner, rebuild LPV, and then rerun Stage 12 `medium_high`.
4. Only after Stage 12 `medium_high` passes should Stage 13 aging mismatch be expanded.

## 2026-05-12 update: direct EIS 0C pilot passed; nonzero frozen-time needs fallback

Status: direct-frequency PyBaMM EIS solves the 0C bottleneck, but cannot yet replace all Stage 11 C-rate workpoints through the public API.

- [x] Added experimental direct EIS Stage 11 route:
  - `src/p2d_soc/eis_frequency_response.py`
  - `scripts/run_stage11_thermal_eis_frequency_response.py`
  - `configs/stage11_thermal_eis_frequency_response.yaml`
  - `configs/stage11_thermal_loewner_eis.yaml`
  - `configs/stage11_thermal_lpv_eis_0c.yaml`
- [x] Generated 0C equilibrium EIS grid:
  - command: `.\.venv\Scripts\python scripts\run_stage11_thermal_eis_frequency_response.py --temperature-c all --fidelity medium_high --frequency-profile default --mode equilibrium --fail-fast`
  - workpoints: `35/35`
  - median EIS workpoint elapsed time: about `0.89 s`
  - max EIS workpoint elapsed time: about `1.06 s`
  - all `H__voltage_terminal` values finite
  - sign mapping confirmed: `H__voltage_terminal = -EIS impedance`
  - compared with smoke/default 0C points: real and imaginary signs match for all compared points; median mean relative difference is about `5.6%`
- [x] Tried nonzero C-rate frozen-time feasibility:
  - command: `.\.venv\Scripts\python scripts\run_stage11_thermal_eis_frequency_response.py --temperature-c 25 --soc 0.50 --crate 1.0 --fidelity medium_high --frequency-profile default --mode frozen-time`
  - result: failed as expected because the PyBaMM `EISSimulation` transformed model does not expose a validated prebias-state injection path
  - failure metadata: `models/thermal_frequency_response_eis/temp_298p15/soc_0p50/crate_p1p0/metadata.json`
- [x] Verified 0C EIS output can enter Loewner/LPV:
  - 0C EIS Loewner ROM count: `35/35`
  - old threshold pass count: `18/35`; failures are mostly low-temperature 4th-order fit relative-error limits
  - 0C EIS LPV validation passed with `35` checked workpoints
  - grid regression max abs/rel error: `0.0 / 0.0`
  - max discrete pole magnitude: `0.9758429511630762`
- [x] Updated Stage 11 thermal Loewner filtering so failed unselected metadata does not block `--soc/--crate` filtered runs.

Next execution order:

1. Do not run Stage 12 with the 0C-only EIS LPV; it would clip every nonzero C-rate to `0C` and produce misleading conclusions.
2. Build a hybrid Stage 11 frequency grid:
   - use direct EIS for all `C-rate=0` workpoints,
   - use a `medium_high_lite` or smoke/default-equivalent time-domain route for nonzero C-rates.
3. Make the hybrid output explicit in metadata and model naming, e.g. `thermal_frequency_response_hybrid` and `thermal_lpv_output_blending_hybrid`, so it is not confused with full direct EIS.
4. Only after the hybrid 175-point grid passes Loewner/LPV validation should Stage 12 be rerun.

## 2026-05-12 update: hybrid Stage 11 0C order selection passed; nonzero full-default lock-in is blocked

Status: hybrid tooling is implemented, 0C EIS ROM order selection is solved, but nonzero `medium_high/default` multisine has a lowest-frequency lock-in problem and is too slow to continue blindly.

- [x] Added hybrid configs and scripts:
  - `configs/stage11_thermal_frequency_response_hybrid.yaml`
  - `configs/stage11_thermal_loewner_hybrid.yaml`
  - `configs/stage11_thermal_lpv_hybrid.yaml`
  - `configs/stage12_thermal_soc_observer_hybrid.yaml`
  - `scripts/run_stage11_hybrid_prepare_frequency.py`
  - `scripts/run_stage11_eis_order_selection.py`
  - `scripts/summarize_stage11_hybrid_frequency.py`
- [x] Added variable-order ROM padding support in `src/p2d_soc/thermal_lpv.py`; online LPV interface remains unchanged.
- [x] Copied `35/35` 0C EIS responses into `models/thermal_frequency_response_hybrid`.
- [x] Ran 0C EIS order scan `[4, 6, 8, 10]`:
  - selected uniform order: `6`
  - variable order needed: `false`
  - missing passing-order count: `0`
  - report: `reports/stage11_eis_order_selection/summary.json`
- [x] Ran a nonzero full-default pilot at `25C, SOC=0.50, +1C`:
  - main frequency response succeeded.
  - runtime was about 37 minutes.
  - lock-in failed at the lowest frequency with amplitude error `0.0613`, threshold `0.02`.
  - lock-in passed at `1.0 Hz`.
- [x] Ran a partial 25C nonzero batch:
  - current usable hybrid frequency workpoints: `42/175`
  - usable 0C workpoints: `35`
  - usable nonzero workpoints: `7`
  - selected lock-in failures: `2/2`
  - report: `reports/stage11_hybrid_frequency_response/summary.json`

Next execution order:

1. Do not run hybrid Loewner/LPV/Stage 12 yet; the full hybrid frequency grid is incomplete.
2. Decide how to handle nonzero full-default lowest-frequency lock-in failures:
   - continue full-default and explicitly report low-frequency lock-in failures, relying on Loewner dropping the lowest frequency from fitting,
   - add settling/warmup or a longer low-frequency window and rerun the failed pilots,
   - or use a reduced nonzero profile and label the model accordingly.
3. After an accepted nonzero strategy is chosen, finish the remaining nonzero grid, run hybrid Loewner, rebuild hybrid LPV, then rerun Stage 12 hybrid.

## 2026-05-13 update: hybrid-warmup chain completed, Stage 12 performance gate failed

Status: the hybrid-warmup production chain is technically complete, but it should not be used to enter Stage 13 yet because the thermal observer underperforms the isothermal observer on the Stage 12 medium-high comparison.

- [x] Implemented cycle-based nonzero warmup:
  - config key: `response_warmup_cycles_at_f_min: 1.0`
  - `+/-1C`: warmup `36s`, analysis `72s`
  - `+/-2C`: warmup `18s`, analysis `36s`
  - metadata records `warmup_duration_s`, `analysis_start_s`, `analysis_duration_s`, and `lowest_frequency_validated`
- [x] Pressure lock-in checks passed:
  - `15C, SOC=0.50, +1C`
  - `45C, SOC=0.50, +1C`
  - `25C, SOC=0.50, +2C`
  - lowest-frequency and high-frequency amplitude errors were below `0.02`
- [x] Hybrid frequency grid completed:
  - report: `reports/stage11_hybrid_frequency_response/summary.json`
  - expected workpoints: `175`
  - usable workpoints: `175`
  - 0C EIS workpoints: `35/35`
  - nonzero warmup-multisine workpoints: `140/140`
  - selected lock-in failures: `0/3`
- [x] Hybrid Loewner completed:
  - 0C EIS order selection chose uniform order `6`
  - nonzero time-domain workpoints used order `4`
  - total ROM count: `175/175`
  - all selected ROMs passed the old fit thresholds
- [x] Hybrid-warmup LPV completed:
  - report: `reports/stage11_thermal_lpv_hybrid_warmup/summary.json`
  - validation passed: `true`
  - checked workpoints: `175`
  - grid regression max abs/rel error: `0.0 / 0.0`
  - max discrete pole magnitude: `0.9999462788100577`
  - variable-order padding active: 0C native order `6`, nonzero native order `4`
- [x] Stage 12 medium-high hybrid-warmup completed:
  - report: `reports/stage12_thermal_soc_observer_hybrid_warmup/summary.json`
  - row count: `48`
  - failed rows: `0`
  - thermal observer max temperature clip count: `0`
  - thermal observer max LPV clip count: `0`

Performance result:

- `isothermal_voltage_observer`: warning count `5`, median SOC RMSE `0.0239783`, median voltage RMSE `0.0215235 V`
- `thermal_voltage_observer`: warning count `8`, median SOC RMSE `0.0329843`, median voltage RMSE `0.0254092 V`
- Therefore the hybrid-warmup thermal observer fails the current Stage 12 performance gate: it has more warnings and worse median voltage/SOC RMSE than the isothermal observer.

Next execution order:

1. Do not enter Stage 13 aging mismatch from this result.
2. Diagnose whether the Stage 12 degradation comes from:
   - hybrid 0C EIS vs nonzero time-domain frequency-response mismatch,
   - variable-order padding / output-blending dynamics,
   - observer gain/filter tuning when temperature scheduling is active,
   - or specific profiles (`offgrid_dynamic`, `low_soc_discharge`) dominating the warning count.
3. Run targeted Stage 12 trace diagnostics before spending more all-grid compute.

## 2026-05-13 update: SOC-centered warmup fix implemented; full grid is still blocked

Status: the SOC alignment bug is fixed in code and the new pressure checks pass, but low-SOC diagnostics show that warmup also changes the DC polarization baseline. Do not start the 140-point nonzero full grid yet.

- [x] Added SOC-centered warmup support in `src/p2d_soc/frequency_response.py`:
  - new config key: `workpoint.soc_alignment_anchor: analysis_center`
  - initial SOC now targets the FFT analysis-window center, not the response start
  - `baseline__*` values are sampled at the analysis-window center
  - metadata now records response-start, analysis-start, analysis-center, and analysis-end SOC estimates
- [x] Added isolated soc-centered configs:
  - `configs/stage11_thermal_frequency_response_hybrid_warmup_soc_centered.yaml`
  - `configs/stage11_thermal_loewner_hybrid_warmup_soc_centered.yaml`
  - `configs/stage11_thermal_lpv_hybrid_warmup_soc_centered.yaml`
  - `configs/stage12_thermal_soc_observer_hybrid_warmup_soc_centered.yaml`
- [x] Lightweight checks passed:
  - `py_compile` passed for the modified frequency-response code and Stage 11/12 scripts
  - dry-run SOC formula check passed for `+/-1C` and `+/-2C`
  - all configured initial SOC values remain inside `[0, 1]`
- [x] Pressure lock-in checks passed in the new soc-centered root:
  - `15C, SOC=0.50, +1C`: lowest-frequency amplitude error `0.0135865`, `1Hz` error `0.0006912`
  - `45C, SOC=0.50, +1C`: lowest-frequency amplitude error `0.0176737`, `1Hz` error `0.0009900`
  - `25C, SOC=0.50, +2C`: lowest-frequency amplitude error `0.0168082`, `1Hz` error `0.0014644`
  - all three have `analysis_center_soc_estimate` equal to the target SOC within numerical precision
- [x] Low-SOC diagnostic frequency points and Loewner 4th-order fits completed:
  - `15C, SOC=0.20, +1C`: Loewner passed; fit max relative error `0.0106965`
  - `15C, SOC=0.30, +1C`: Loewner passed; fit max relative error `0.0103833`
  - `15C, SOC=0.20, +2C`: Loewner passed; fit max relative error `0.0182443`

New blocker:

- SOC centering improves the low-SOC frequency response relative to the contaminated warmup data, but the DC baseline does not fully return to the old target-SOC baseline:
  - `15C, SOC=0.20, +1C`: baseline moved by `+5.88 mV` vs contaminated, but remains `-24.63 mV` from old smoke grid
  - `15C, SOC=0.30, +1C`: baseline moved by `+6.78 mV`, but remains `-25.21 mV`
  - `15C, SOC=0.20, +2C`: baseline moved by `+3.40 mV`, but remains `-50.99 mV`
- Interpretation: the earlier Stage 12 degradation was not only SOC label drift. The added warmup also lets the DC polarization state continue evolving, and that baseline is then baked into the LPV table.

Next execution order:

1. Do not run the 140-point soc-centered full grid yet.
2. Decide how to handle the warmup baseline/polarization mismatch:
   - separate dynamic frequency response extraction from the LPV baseline table,
   - compute baseline from a controlled target-SOC DC reference instead of the warmup analysis window,
   - or abandon all-point warmup and only use warmup for lock-in-selected validation points.
3. After choosing a baseline strategy, rerun the same three low-SOC diagnostics before any all-grid compute.

## 2026-05-14 update: no-warmup thermal Stage 13 aging smoke completed

Decision: freeze the current no-warmup thermal LPV as the mainline for aging validation. The hybrid-warmup and soc-centered warmup outputs remain diagnostic only.

- [x] Confirmed no-warmup thermal LPV is ready:
  - model: `models/thermal_lpv_output_blending`
  - report: `reports/stage11_thermal_lpv/summary.json`
  - workpoint count: `175`
  - LPV validation passed: `true`
  - grid regression max abs/rel error: `0.0 / 0.0`
  - max discrete pole magnitude: `0.9987625886273725`
- [x] Added thermal-aware Stage 13 aging mismatch harness:
  - config: `configs/stage13_thermal_aging_mismatch.yaml`
  - script: `scripts/run_stage13_thermal_aging_mismatch.py`
  - module: `src/p2d_soc/thermal_aging_validation.py`
  - output report: `reports/stage13_thermal_aging_mismatch/summary.json`
- [x] Stage 13 full synthetic thermal aging grid completed with no hard failures:
  - profiles: `4`
  - temperatures: `15C / 25C / 35C / 45C`
  - capacity scales: `0.90 / 0.95 / 1.00`
  - LLI initial SOC offsets: `-0.03 / 0.00 / +0.03`
  - resistance scales: `1.00 / 1.20`
  - cases: `288`
  - rows: `864`

Method summary:

- `coulomb_integral_baseline`: case count `288`, warning count `0`, median SOC RMSE `0.0297121`
- `isothermal_voltage_observer`: case count `288`, warning count `21`, median SOC RMSE `0.0133225`, median voltage RMSE `0.0105084 V`
- `thermal_voltage_observer`: case count `288`, warning count `0`, median SOC RMSE `0.0065107`, median voltage RMSE `0.0067902 V`
- max LPV clip count: `0`
- max temperature clip count: `0`

Interpretation:

- Under synthetic aging mismatch, voltage residual correction now has clear value: thermal observer reduces median SOC RMSE by about `78%` versus open-loop coulomb counting and about `51%` versus the isothermal observer.
- Temperature scheduling is doing useful work in the aging test: isothermal observer warnings concentrate at temperature extremes (`15C` and `45C`), while thermal observer has `0` warnings.
- Capacity-scale-only drift remains weak in the current short Stage 6 profiles; LLI offset and resistance/polarization scaling dominate this smoke test. A later aging stress test should add longer profiles if capacity-fade drift is the target.

Next execution order:

1. Review the Stage 13 thermal aging summary by profile/temperature/scenario.
2. Add a longer aging stress profile or repeated-cycle replay to make capacity-scale drift observable.
3. Only after that, consider whether SOC-internal should re-enter the aging branch.

## 2026-05-14 update: OKane2022 full aging route documented but deferred

- [x] Saved the deferred OKane2022 physical aging roadmap:
  - `docs/stage14_okane2022_physical_aging_plan.md`
- Decision:
  - Do not execute the OKane2022 full aging route now.
  - Continue the current mainline with `Stage 13 synthetic thermal aging mismatch`.
  - Keep OKane2022 as a future isolated Stage 14/15/16 research branch.

## 2026-05-14 update: Stage 12B thermal SOC benchmark completed

Status: implemented and completed for the current no-warmup thermal LPV mainline.

- [x] Added Stage 12B benchmark harness:
  - config: `configs/stage12b_thermal_soc_benchmark.yaml`
  - script: `scripts/run_stage12b_thermal_soc_benchmark.py`
  - module: `src/p2d_soc/thermal_soc_benchmark.py`
- [x] Output roots are isolated from Stage 10-13:
  - data: `data/stage12b_thermal_soc_benchmark`
  - reports: `reports/stage12b_thermal_soc_benchmark`
  - figures: `figures/stage12b_thermal_soc_benchmark`
- [x] Pilot smoke run passed:
  - command: `.\.venv\Scripts\python scripts\run_stage12b_thermal_soc_benchmark.py --run-set pilot --fail-fast`
  - cases: `48`
  - rows: `144`
  - failed cases: `0`
  - trace figures: `48`
  - summary figures: `7`
- [x] Full medium_high benchmark passed using existing Stage 10 high-fidelity DFN cache:
  - command: `.\.venv\Scripts\python scripts\run_stage12b_thermal_soc_benchmark.py --run-set full --fail-fast`
  - cases: `164`
  - rows: `492`
  - failed cases: `0`
  - trace figures: `16`
  - summary figures: `7`
  - full report: `reports/stage12b_thermal_soc_benchmark/full/benchmark_report.md`
- [x] Verification:
  - `py_compile` passed for the new module and script.
  - all `164` full trace CSV files are finite; no NaN/Inf.
  - fresh in-grid thermal observer max temperature clip count: `0`
  - fresh in-grid thermal observer max LPV clip count: `0`

Full method summary:

- `coulomb_integral_baseline`: case count `164`, warning count `36`, median SOC RMSE `0.0300000`
- `isothermal_voltage_observer`: case count `164`, warning count `32`, median SOC RMSE `0.0187613`, median voltage RMSE `0.0150237 V`
- `thermal_voltage_observer`: case count `164`, warning count `13`, median SOC RMSE `0.00690193`, median voltage RMSE `0.00712797 V`

Suite-level interpretation:

- Fresh high-fidelity DFN:
  - thermal observer warning count `4` vs isothermal `8`
  - thermal observer median voltage RMSE `0.0152700 V` vs isothermal `0.0193458 V`
  - thermal observer median SOC RMSE `0.0245473` is slightly worse than isothermal `0.0237116`
  - interpretation: temperature scheduling improves voltage consistency and warnings, but clean fresh SOC correction is not uniformly better than the isothermal observer.
- Temperature-bias suite:
  - thermal observer voltage RMSE remains better than isothermal (`0.0242121 V` vs `0.0319001 V`)
  - temperature clip appears only in deliberate out-of-grid observer-bias cases, especially `15C` with `-2K` bias; this is expected robustness stress, not an in-grid fresh failure.
- Sensor-bias suite:
  - thermal observer warning count `5` vs isothermal `8`
  - thermal observer median SOC RMSE `0.0221841` vs isothermal `0.0233496`
  - thermal observer median voltage RMSE `0.0207838 V` vs isothermal `0.0266318 V`
- Synthetic aging-stress suite:
  - thermal observer warning count `0` vs isothermal `12`
  - thermal observer median SOC RMSE `0.00589472` vs isothermal `0.0165552` and open-loop `0.0297907`
  - thermal observer median voltage RMSE `0.00622398 V` vs isothermal `0.0111798 V`

Next execution order:

1. Use `reports/stage12b_thermal_soc_benchmark/full/benchmark_report.md` and figures as the current visualization package for model behavior.
2. For a stricter fresh-model SOC conclusion, inspect the fresh warning rows by profile and initial-error sign; current evidence says thermal scheduling mainly improves voltage residual and warning behavior, not every clean SOC RMSE case.
3. For aging work, continue with Stage 13 synthetic aging first; add longer profiles if capacity-scale drift needs to dominate over LLI/resistance mismatch.

## 2026-05-14 update: Stage 13B SOC residual ablation completed

Status: implemented and completed on the current no-warmup thermal aging mismatch mainline.

- [x] Built the SOC-internal LPV prerequisite:
  - command: `.\.venv\Scripts\python scripts\run_stage5_soc_internal_lpv.py`
  - model: `models/lpv_soc_internal/soc_internal_lpv_model.npz`
  - finite arrays: `true`
  - max discrete pole magnitude: `0.9995003408`
  - max absolute frequency-regression error: `4.98041e-06`
  - strict Stage 5 tolerance: `2e-06`
  - strict validation passed: `false`
- [x] Added Stage 13B ablation harness:
  - config: `configs/stage13b_soc_internal_ablation.yaml`
  - script: `scripts/run_stage13b_soc_internal_ablation.py`
  - module: `src/p2d_soc/soc_internal_ablation.py`
- [x] Full Stage 13B medium_high run passed:
  - command: `.\.venv\Scripts\python scripts\run_stage13b_soc_internal_ablation.py --run-set full --fail-fast`
  - report: `reports/stage13b_soc_internal_ablation/full/ablation_report.md`
  - cases: `288`
  - rows: `1440`
  - failed rows: `0`
  - trace CSV files: `288`
  - trace numeric finite check: `288/288`
  - summary figures: `3`
  - representative trace figures: `16`

Method summary:

- `nominal_coulomb_baseline`: median SOC RMSE `0.0297121`
- `q_eff_inventory_baseline`: median SOC RMSE `0.0294978`
- `soc_residual_feedforward`: median SOC RMSE `0.0294978`, warning count `47`, median SOC residual dynamic RMS `1.16717e-07`
- `thermal_voltage_observer`: median SOC RMSE `0.00651072`, median voltage RMSE `0.00679019 V`, warning count `0`
- `soc_residual_plus_thermal_voltage_observer`: median SOC RMSE `0.00649228`, median voltage RMSE `0.00677944 V`, warning count `0`, median SOC residual dynamic RMS `1.13489e-07`

Decision:

- Recommendation: keep SOC residual compensation as an optional research interface, not as part of the current mainline observer.
- Reason:
  - SOC-internal LPV is finite and stable, but strict Stage 5 frequency-regression tolerance is not passed.
  - `soc_residual_plus_thermal_voltage_observer` improves median SOC RMSE over `thermal_voltage_observer` by only `1.98421e-05` fraction, far below the `5%` retain threshold.
  - warning count does not increase, and voltage RMSE improves only marginally by about `0.16%`.
  - SOC residual dynamic magnitude is about `1e-7`, roughly three orders of magnitude smaller than the voltage-feedback SOC correction RMS near `3.8e-4`.
  - `soc_residual_feedforward` is effectively identical to `q_eff_inventory_baseline`; the observed benefit comes from capacity/inventory normalization, not from the residual ROM.

Next execution order:

1. Do not promote SOC residual compensation into the mainline C/observer path for the current synthetic aging branch.
2. Keep `models/lpv_soc_internal` and Stage 13B reports as a research artifact for future SOH/aging work.
3. Continue aging validation with longer profiles or stronger physical aging truth if capacity fade needs to become directly observable.

## 2026-05-14 update: Stage 12C wide SOC benchmark completed

Status: implemented and completed for the current no-warmup thermal LPV mainline, with SOC residual compensation excluded.

- [x] Added Stage 12C wide-condition SOC benchmark:
  - config: `configs/stage12c_wide_soc_benchmark.yaml`
  - script: `scripts/run_stage12c_wide_soc_benchmark.py`
  - module: `src/p2d_soc/stage12c_wide_soc_benchmark.py`
- [x] Added the academic simplified comparison model:
  - `2RC Thevenin ECM + EKF`
  - states: `SOC`, `V_rc1`, `V_rc2`
  - output equation: `V = OCV(SOC,T) - I*R0(SOC,T) - V_rc1 - V_rc2`
  - parameter surfaces: `OCV/R0/R1/C1/R2/C2` over `SOC x temperature`
  - calibration source: in-repo Chen2020 lumped-thermal DFN HPPC-style traces, not external battery labels
- [x] Output roots are isolated:
  - data: `data/stage12c_wide_soc_benchmark`
  - reports: `reports/stage12c_wide_soc_benchmark`
  - figures: `figures/stage12c_wide_soc_benchmark`
- [x] Pilot smoke run passed:
  - command: `.\.venv\Scripts\python scripts\run_stage12c_wide_soc_benchmark.py --run-set pilot --fail-fast`
  - cases: `12`
  - rows: `48`
  - failed rows: `0`
  - trace figures: `12`
  - summary / ECM figures: `10`
- [x] Full `medium_high` benchmark passed:
  - command: `.\.venv\Scripts\python scripts\run_stage12c_wide_soc_benchmark.py --run-set full --fail-fast`
  - cases: `228`
  - rows: `912`
  - failed rows: `0`
  - report: `reports/stage12c_wide_soc_benchmark/full/wide_soc_benchmark_report.md`
  - summary: `reports/stage12c_wide_soc_benchmark/full/summary.csv`
  - figures: `figures/stage12c_wide_soc_benchmark/full`
- [x] Verification:
  - `py_compile` passed for the new module and script.
  - all `228/228` full trace CSV files are finite; no NaN/Inf in numeric trace fields.
  - fresh primary thermal observer max temperature clip count: `0`
  - fresh primary thermal observer max LPV clip count: `0`
- [x] Fixed and reran the HPPC truth profile:
  - root cause: with the original `60s` initial rest and short isolated `20s/20s/16s` pulses, PyBaMM Casadi `safe` mode reported the current variable correctly but did not advance DFN state, producing constant voltage and temperature.
  - mitigation: changed the HPPC initial rest to `30s`, which produces a normal medium-high DFN pulse response under the same solver in about `39s` for the 25C single-point probe.
  - added Stage 12C truth-cache validation to reject dynamic-current traces whose DFN voltage response is effectively constant.
  - refreshed the full `medium_high` Stage 12C report after the HPPC fix.
  - corrected HPPC 25C truth now has voltage range about `0.296 V` and temperature rise about `0.724 K`.

Full method summary:

- `coulomb_integral_baseline`: case count `228`, warning count `68`, median SOC RMSE `0.0300000`
- `ecm_2rc_ekf`: case count `228`, warning count `222`, median SOC RMSE `0.0716803`, median voltage RMSE `0.0400935 V`
- `isothermal_voltage_observer`: case count `228`, warning count `74`, median SOC RMSE `0.0190827`, median voltage RMSE `0.0181717 V`
- `thermal_voltage_observer`: case count `228`, warning count `38`, median SOC RMSE `0.0143019`, median voltage RMSE `0.00888771 V`

Thermal observer vs ECM+EKF:

- paired cases: `228`
- thermal observer better SOC RMSE cases: `227`
- ECM+EKF better SOC RMSE cases: `1`
- median SOC RMSE reduction of thermal observer versus ECM+EKF: `0.0594957`
- median voltage RMSE reduction of thermal observer versus ECM+EKF: `0.027534 V`

Suite-level interpretation:

- Fresh high-fidelity DFN:
  - thermal observer median voltage RMSE is better than isothermal (`0.0139127 V` vs `0.0217587 V`).
  - thermal observer median SOC RMSE is slightly worse than isothermal (`0.025516` vs `0.0223096`).
  - interpretation: in clean fresh short profiles, temperature scheduling improves voltage consistency but does not guarantee better SOC RMSE in every suite.
- Aging-stress:
  - thermal observer warning count `0` vs isothermal `27` and ECM+EKF `108`.
  - thermal observer median SOC RMSE `0.0045153` vs isothermal `0.0115929`, ECM+EKF `0.0686795`, and open-loop `0.0294258`.
- Sensor and temperature-bias stress:
  - thermal observer generally keeps better voltage RMSE than isothermal, but deliberate observer-temperature-bias cases can produce temperature/LPV clipping; this is a robustness stress result, not a fresh in-grid failure.
- ECM+EKF:
  - useful as an academic simplified baseline, but this first calibration is not competitive across the full stress suite.
  - warning count and parameter clipping show that a serious ECM baseline would need more dedicated HPPC calibration, charge/discharge pulse separation, and EKF noise tuning.

Decision:

- Keep the current mainline as `thermal_voltage_observer` with nominal SOC inventory integration and terminal-voltage residual correction.
- Do not reintroduce SOC residual compensation for Stage 12C.
- Use Stage 12C as the main wide-condition comparison package against a simplified academic ECM+EKF baseline.

Next execution order:

1. Use `reports/stage12c_wide_soc_benchmark/full/wide_soc_benchmark_report.md` and `figures/stage12c_wide_soc_benchmark/full` for current wide-condition SOC-estimator evidence.
2. If a stronger simplified baseline is needed, improve only the ECM calibration/tuning branch first; do not change the mainline observer.
3. For external driving cycles, import only the current/C-rate profile shape and regenerate truth with Chen2020 lumped-thermal DFN.
4. Continue aging work with longer synthetic aging profiles or the deferred OKane2022 physical-aging branch when needed.
