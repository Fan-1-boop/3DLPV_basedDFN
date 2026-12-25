# 基于 P2D/DFN 的热调度 LPV SOC 估计项目状态报告

更新时间：2026-05-20

> **仓库内容说明（2026-12-25 校订）**：本仓库只提交源码、配置、日志、文档与专利附图；`data/`、`models/`、`reports/` 下由实验脚本生成的频响数据、ROM/LPV 模型产物和阶段报告**未随仓库提交**（仅保留 `.gitkeep`，见 `.gitignore` 与 `docs/environment.md`）。因此下文以反引号引用的 `reports/...`、`models/...` 路径是实验在本地产出时的路径，克隆仓库后需要先按对应脚本重跑，文件才会出现；论文/专利中引用的数值来自作者本地完整产物目录。

## 1. 项目定位

本项目围绕锂离子电池 P2D/DFN 物理模型，构建可在线运行的 SOC 估计与端电压预测方法。当前主线不是直接在线求解完整 DFN，而是：

```text
PyBaMM Chen2020 lumped-thermal DFN 真值
-> 多工作点频响提取
-> Loewner 局部 ROM
-> SOC / C-rate / temperature 三维 LPV output blending
-> 库仑积分 SOC 预测
-> 端电压残差闭环修正 SOC
```

从 `文献研究.docx` 的定位看，这条路线属于 LPV/gain-scheduled 电化学观测器、多模型融合和端电压残差闭环修正的交叉。公开文献中直接使用“三维局部电化学 ROM + 多线性输出融合 + SOC 残差修正”的完整组合并不常见，因此当前工程结果的重点是证明该组合在宽工况和老化失配下是否有稳定收益。

当前原始轻量基线为 `thermal_voltage_observer`，即 no-warmup 三维 thermal LPV voltage observer。Stage 16/18 后的推荐主线候选为 `thermal_voltage_ekf_dynamic_guarded_observer`；SOC residual/internal 分支已经完成消融，但没有进入主线。

## 2. 当前方法与对比基线

当前保留的主要方法如下。

| 方法 | 角色 | 说明 |
| --- | --- | --- |
| `thermal_voltage_observer` | 当前主线 | 三维 thermal LPV 动态电压模型 + 温度调度基线电压 + 电压残差 SOC 校正 |
| `thermal_voltage_ekf_observer` | Stage 16 EKF 对比 | 在 thermal LPV 端电压观测方程上估计 `[SOC, voltage_bias]` |
| `thermal_voltage_ekf_dynamic_guarded_observer` | 后续推荐主线候选 | 只在电流阶跃段更新经验 `dynamic_gain`，用于消除静态/低动态贴边 |
| `thermal_voltage_ekf_dynamic_observer` | Stage 16 精度上界 / 消融候选 | 在基础 EKF 上增加经验 `dynamic_gain`，修正动态极化幅值；精度最优但存在 state clip 风险 |
| `thermal_voltage_ekf_capacity_observer` | Stage 16 诊断候选 | 在基础 EKF 上增加 `capacity_scale_hat`，进入库仑积分容量分母 |
| `thermal_voltage_ekf_temperature_observer` | Stage 16 诊断候选 | 在基础 EKF 上增加 `temperature_bias_k`，只修正 LPV 调度温度 |
| `isothermal_voltage_observer` | 二维 LPV 基线 | SOC 和 C-rate 调度，不使用温度调度 |
| `coulomb_integral_baseline` | 开环基线 | nominal-capacity coulomb counting |
| `ecm_2rc_ekf` | 历史学术基线 | 2RC Thevenin ECM + EKF，保留历史代码和旧报告；不再进入新的 Stage 16 基准 |
| `spme_dynamic_surrogate_ekf` | Stage 17/18 新对比 | 低阶 SPMe 动态代理模型 + EKF |

SOC observer 的在线更新逻辑位于 `src/p2d_soc/soc_estimator.py`：

1. 用当前 SOC 估计和电流积分得到 `soc_pred`。
2. 用 LPV 电压模型预测端电压。
3. 计算 measured voltage 与 predicted voltage 的残差。
4. 根据基线电压对 SOC 的局部斜率，把电压残差转换为有限幅值 SOC 修正。
5. 输出 `soc_hat`、电压残差、调度点、clip 计数和诊断字段。

## 3. 已完成链路

### 3.1 二维等温 LPV

- 频响网格：`7` 个 SOC 层 x `5` 个 C-rate 层，共 `35` 个 workpoints。
- 局部 ROM：Loewner 4 阶端电压 ROM。
- 模型目录：`models/lpv_output_blending`。
- Stage 5 验证：通过。
- 二维 LPV 网格回归误差：max abs `0.0`，max rel `0.0`。
- 最大离散极点模：`0.9764226319`。

### 3.2 三维 thermal LPV 主线

- 真值模型：PyBaMM Chen2020 lumped-thermal DFN。
- 模型目录：`models/thermal_lpv_output_blending`。
- 温度网格：`288.15 / 298.15 / 308.15 / 318.15 / 323.15 K`。
- 三维网格：`5` 个温度层 x `7` 个 SOC 层 x `5` 个 C-rate 层，共 `175` 个 workpoints。
- Stage 11 thermal LPV validation：通过。
- Thermal LPV 网格回归误差：max abs `0.0`，max rel `0.0`。
- 最大离散极点模：`0.9987625886`。

### 3.3 SOC residual/internal 消融

Stage 13B 已检查 SOC internal/residual compensation 是否值得进入主线。

- `thermal_voltage_observer` median SOC RMSE：`0.00651072`
- `soc_residual_plus_thermal_voltage_observer` median SOC RMSE：`0.00649228`
- 改善量：约 `1.98421e-05`
- 电压 RMSE 改善：约 `0.16%`

结论：SOC residual/internal 分支保留为研究接口和专利可选实施例，不进入当前主线 observer。

## 4. 关键实验结果

### 4.1 Stage 12C 宽工况基准

报告入口：

- `reports/stage12c_wide_soc_benchmark/full/wide_soc_benchmark_report.md`
- `reports/stage12c_wide_soc_benchmark/full/summary.csv`

Stage 12C 是当前最完整的多方法宽工况基准，覆盖 fresh、sensor bias、temperature bias 和 synthetic aging-stress rows，并加入 2RC ECM+EKF。

运行结果：

- case count：`228`
- method row count：`912`
- failed rows：`0`
- fresh in-grid thermal observer temperature clip：`0`
- fresh in-grid thermal observer LPV clip：`0`

全量方法指标：

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE |
| --- | ---: | ---: | ---: | ---: |
| `coulomb_integral_baseline` | 228 | 68 | 0.0300000 | N/A |
| `ecm_2rc_ekf` | 228 | 222 | 0.0716803 | 0.0400935 V |
| `isothermal_voltage_observer` | 228 | 74 | 0.0190827 | 0.0181717 V |
| `thermal_voltage_observer` | 228 | 38 | 0.0143019 | 0.00888771 V |

结论：thermal observer 是 Stage 12C 中综合最强的 LPV 主线方法，电压 RMSE 显著优于二维等温 LPV 和 ECM+EKF；SOC RMSE 也优于二维等温 LPV、开环积分和当前 ECM+EKF。

### 4.2 Stage 13 synthetic thermal aging mismatch

当前磁盘上的 `reports/stage13_thermal_aging_mismatch/summary.csv` 已被 2026-05-15 的小规模复查结果覆盖，当前文件只有 `6` 行，不能再代表此前 288-case full 结果。

历史 full 结果仍记录在 `TODO_NEXT.md` 和 Stage 13B 消融报告中：

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE |
| --- | ---: | ---: | ---: | ---: |
| `coulomb_integral_baseline` | 288 | 0 | 0.0297121 | N/A |
| `isothermal_voltage_observer` | 288 | 21 | 0.0133225 | 0.0105084 V |
| `thermal_voltage_observer` | 288 | 0 | 0.00651072 | 0.00679019 V |

使用这组 aging full 结果前，应重新运行：

```powershell
.\.venv\Scripts\python scripts\run_stage13_thermal_aging_mismatch.py --no-trace --fail-fast
```

### 4.3 Stage 17 SPMe dynamic surrogate EKF

报告入口：

- `reports/stage17_spme_dynamic_surrogate_ekf/full/stage17_spme_dynamic_surrogate_ekf_report.md`
- `reports/stage17_spme_dynamic_surrogate_ekf/full/summary.csv`

Stage 17 新增 SPMe 动态代理模型 + EKF，与当前 LPV 主线在同一批 Stage 12C traces 上回放。

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE |
| --- | ---: | ---: | ---: | ---: |
| `coulomb_integral_baseline` | 228 | 68 | 0.0300000 | N/A |
| `isothermal_voltage_observer` | 228 | 74 | 0.0190827 | 0.018172 V |
| `spme_dynamic_surrogate_ekf` | 228 | 17 | 0.013352 | 0.013876 V |
| `thermal_voltage_observer` | 228 | 38 | 0.014302 | 0.008888 V |

结论：SPMe+EKF 在 median SOC RMSE 和 warning count 上略优；3D thermal LPV 在端电压 RMSE 上明显更优。

### 4.4 Stage 18 主线能力验证

报告入口：

- `reports/stage18_mainline_capability_validation/full/mainline_capability_validation_report.md`
- `reports/stage18_mainline_capability_validation/full/summary.csv`

Stage 18 只验证当前主线 `thermal_voltage_observer`。

- case count：`352`
- failed cases：`0`
- warning count：`56`
- median SOC RMSE：`0.015686`
- median voltage RMSE：`0.008275 V`

### 4.5 Stage 18 multi-model comparison

报告入口：

- `reports/stage18_three_model_comparison/full/stage18_three_model_comparison_report.md`
- `reports/stage18_three_model_comparison/full/method_summary.csv`
- `reports/stage18_three_model_comparison/full/guarded_dynamic_robustness_report.md`
- `reports/stage18_three_model_comparison/full/guarded_dynamic_robustness_summary.csv`

Stage 18 comparison 现在同时合并 Stage 17 的 SPMe replay trace 和 Stage 16 的 current/guarded EKF trace。正式结果：

- case count：`228`
- method row count：`912`

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE | median runtime | max state clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spme_dynamic_surrogate_ekf` | 228 | 17 | 0.0133524 | 0.0135946 V | 239.90 us | 0 |
| `thermal_voltage_observer` | 228 | 38 | 0.0143019 | 0.00888771 V | 101.95 us | 0 |
| `thermal_voltage_ekf_dynamic_observer` | 228 | 19 | 0.00818928 | 0.00699280 V | 257.60 us | 462 |
| `thermal_voltage_ekf_dynamic_guarded_observer` | 228 | 19 | 0.00828827 | 0.00755154 V | 257.95 us | 0 |

Stage 18 comparison conclusion checks：

- SOC 同量级：通过。
- 3DLPV 电压更好：通过。
- 3DLPV runtime 更好：通过。
- 3DLPV aging-stress 更好：通过。
- SOC 最优方法：`thermal_voltage_ekf_dynamic_observer`。
- 电压最优方法：`thermal_voltage_ekf_dynamic_observer`。
- runtime 最优方法：`thermal_voltage_observer`。
- 推荐后续主线：`thermal_voltage_ekf_dynamic_guarded_observer`。
- 精度上界 / 消融对照：`thermal_voltage_ekf_dynamic_observer`。
- 3DLPV median SOC RMSE 比 SPMe+EKF 高 `0.000949441`。
- 3DLPV median voltage RMSE 比 SPMe+EKF 低 `0.00470688 V`。
- 3DLPV median runtime 比 SPMe+EKF 低 `137.95 us`。
- dynamic EKF median SOC RMSE 比 SPMe+EKF 低 `0.00516314`，median voltage RMSE 比 3DLPV 主线低 `0.00189491 V`，但 max state clip 为 `462`。
- guarded EKF median SOC RMSE 比 SPMe+EKF 低 `0.00506415`，median voltage RMSE 比 3DLPV 主线低 `0.00133617 V`，max state clip 为 `0`。
guarded robustness 汇总确认：228 cases、110 个分组中 `max_ekf_state_limit_count = 0`、`max_ekf_fallback_count = 0`，`dynamic_gain` 范围为 `0.738286` 到 `1.14223`。因此论文/报告主线推荐采用 guarded dynamic EKF；current dynamic EKF 保留为精度上界和消融对照。

### 4.6 Stage 16 thermal LPV EKF 扩展

报告入口：

- `reports/stage16_thermal_lpv_ekf/stage12c/full/wide_soc_benchmark_report.md`
- `reports/stage16_thermal_lpv_ekf/stage12c/full/summary.csv`
- `reports/stage16_thermal_lpv_ekf/stage12c/full/dynamic_gain_clip_report.md`
- `reports/stage16_thermal_lpv_ekf/tuning/summary.csv`

Stage 16 复用已有 `ThermalLPVEKFSOCObserver`，不从零重写 observer。新基准不再包含 `ecm_2rc_ekf`；ECM 历史代码和旧报告保留用于复现。正式 full 结果和 dynamic-gain 边界复查：

- case count：`228`
- method row count：`2052`
- failed rows：`0`

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE | max fallback | max state clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `thermal_voltage_observer` | 228 | 35 | 0.0140167 | 0.0078033 V | 0 | 0 |
| `thermal_voltage_ekf_observer` | 228 | 25 | 0.00823504 | 0.0105063 V | 0 | 0 |
| `thermal_voltage_ekf_capacity_observer` | 228 | 25 | 0.00827035 | 0.0104960 V | 0 | 209 |
| `thermal_voltage_ekf_temperature_observer` | 228 | 25 | 0.00894363 | 0.00978871 V | 0 | 147 |
| `thermal_voltage_ekf_dynamic_observer` | 228 | 19 | 0.00818928 | 0.00699280 V | 0 | 462 |
| `thermal_voltage_ekf_dynamic_guarded_observer` | 228 | 19 | 0.00828827 | 0.00755154 V | 0 | 0 |
| `thermal_voltage_ekf_dynamic_conservative_observer` | 228 | 19 | 0.00819513 | 0.00699289 V | 0 | 571 |
| `thermal_voltage_ekf_dynamic_wide_observer` | 228 | 22 | 0.00818928 | 0.00699280 V | 0 | 26 |

结论：当前版 `thermal_voltage_ekf_dynamic_observer` 仍是精度上界，并且 tuning pilot 排名第一；相对 `thermal_voltage_observer`，median SOC RMSE 改善约 `41.6%`，median voltage RMSE 没有劣化而是改善约 `10.4%`，warning count 更低，EKF fallback count 为 `0`，但 max state clip 为 `462`。guarded 版把 max state clip 从 `462` 降到 `0`，且仍通过 full 门槛，median SOC RMSE `0.00828827`、median voltage RMSE `0.00755154 V`，因此作为后续推荐主线候选。保守边界版没有降低 clip，max state clip 反而升至 `571`；宽边界诊断版虽然 clip 大幅下降，但在 `52` 个 case 中继续低于 `0.7`，说明模型确实存在压低动态极化幅值的需求。因此 `dynamic_gain` 继续写作 empirical dynamic mismatch gain，不声明为电阻/SOH 辨识；Stage18 复查后的主线口径为：guarded 用于主线稳健结论，current 用于最优精度和消融对照。

### 4.7 Stage 19 公开 drive-cycle 结构验证

报告入口：

- `reports/stage19_public_drive_cycle_validation/pilot/public_data_validation_report.md`
- `reports/stage19_public_drive_cycle_validation/pilot/summary.csv`
- `reports/stage19_public_drive_cycle_validation/pilot/method_summary.csv`
- `reports/stage19_public_drive_cycle_validation/pilot/schema_discovery.csv`

Stage 19 新增 TU Berlin Lithium-Ion Battery Drive Cycle Dataset 的公开数据结构验证入口。该数据集使用 LG INR21700 M50LT 电芯，标称容量 `4.93 Ah`，与当前 Chen2020/LPV 标定不完全一致；因此本阶段只声明为公开数据 schema、符号、单位、初始化和 observer replay 的结构验证，不声明无标定跨电芯精确预测。

已实现内容：

- 配置：`configs/stage19_public_drive_cycle_validation.yaml`
- 脚本：`scripts/run_stage19_public_drive_cycle_validation.py`
- 模块：`src/p2d_soc/stage19_public_drive_cycle_validation.py`
- 统一 trace schema：`time_s`、`current_a`、`voltage_v`、`temperature_k`、`reference_soc`、`cycle_id`、`cell_id`、`ambient_temperature_c`、`source_file`
- 对比方法：`coulomb_integral_baseline`、`thermal_voltage_observer`、`thermal_voltage_ekf_dynamic_guarded_observer`、`thermal_voltage_ekf_dynamic_observer`、`spme_dynamic_surrogate_ekf`

当前本机数据位于 `data/public/Lithium-Ion Battery Drive Cycle Dataset/2_preprocessed`。Stage 19 pilot 已发现 `60` 个预处理 CSV，并完成 25C 下 `BCDC/LA92/HWFET` 三个 case 的五方法结构验证；full 已覆盖全部 `60` 个预处理 CSV。pilot/full 默认以 `1.0 s` 重采样回放，避免 10 Hz 全量 CSV 在结构验证阶段耗时过长。

Stage 19 full 结构验证结果：

- case count：`60`
- method row count：`300`
- hard failure：`0`

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE | max fallback | max state clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `coulomb_integral_baseline` | 60 | 0 | 0.00022614 | N/A | 0 | 0 |
| `thermal_voltage_observer` | 60 | 42 | 0.0375792 | 0.0433973 V | 0 | 0 |
| `thermal_voltage_ekf_dynamic_guarded_observer` | 60 | 14 | 0.0188992 | 0.0238720 V | 0 | 8292 |
| `thermal_voltage_ekf_dynamic_observer` | 60 | 14 | 0.0187583 | 0.0237907 V | 0 | 8918 |
| `spme_dynamic_surrogate_ekf` | 60 | 22 | 0.127919 | 0.0255196 V | 0 | 0 |

解释口径：公开数据上 coulomb counting 与 reference SOC 很接近，是因为该数据集的 reference SOC 本身由库仑计数给出；它不能作为跨电芯模型预测能力的证明。dynamic EKF 在公开数据上出现大量 `dynamic_gain` 边界贴边，说明 Chen2020/当前 LPV 与 LG M50LT 公开数据存在明显动态极化尺度 mismatch，因此 Stage 19 继续只作为结构验证和跨电芯 mismatch 诊断，不改变 Stage 18 中 guarded dynamic EKF 的仿真主线推荐。

### 4.8 Stage 20 公开数据轻量标定-验证

报告入口：

- `reports/stage20_public_calibration_validation/full/calibration_validation_report.md`
- `reports/stage20_public_calibration_validation/full/calibration_parameters.json`
- `reports/stage20_public_calibration_validation/full/split_summary.csv`

Stage 20 在 Stage19 基础上做少量公开数据标定，不重新辨识完整 DFN。标定 split 使用 25C 下 `BCDC/LA92/HWFET` 三条 cycle；validation split 使用其余 `57` 条 CSV。标定得到：

```text
capacity_scale_cal = 1.0
voltage_bias_cal_v = -0.004 V
dynamic_gain_cal = 1.19
```

Validation split 结果：

| 方法 | validation cases | warning count | median SOC RMSE | median voltage RMSE | max fallback | max state clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `thermal_voltage_observer` | 57 | 40 | 0.0360151 | 0.0459876 V | 0 | 0 |
| `thermal_voltage_observer_calibrated` | 57 | 33 | 0.0328247 | 0.0437508 V | 0 | 0 |
| `thermal_voltage_ekf_dynamic_guarded_observer` | 57 | 14 | 0.0189393 | 0.0240793 V | 0 | 8292 |
| `thermal_voltage_ekf_dynamic_guarded_calibrated_observer` | 57 | 14 | 0.0189194 | 0.0240850 V | 0 | 8298 |
| `thermal_voltage_ekf_dynamic_observer` | 57 | 14 | 0.0187966 | 0.0239402 V | 0 | 8918 |
| `spme_dynamic_surrogate_ekf` | 57 | 21 | 0.127812 | 0.0249793 V | 0 | 0 |

结论：三参数 scalar 标定对原始 `thermal_voltage_observer` 有小幅迁移收益，SOC 和电压 RMSE 都下降，warning 也减少；但对 guarded dynamic EKF 基本没有改善电压 RMSE，也没有降低 state clip。这说明当前 EKF 已经吸收了大部分全局 scalar 修正，剩余误差更可能来自 OCV/SOC 曲线形状、温度相关动态极化或分段动态 mismatch。Stage 20 因此不能写成“标定后问题解决”，更准确的口径是：轻量 scalar transfer 可改善原始 3DLPV，但若要解决 EKF clip，需要下一轮做 OCV correction table 或 temperature-specific dynamic gain。

## 5. 当前结论

1. 三维 thermal LPV 主线已经形成完整、可复查的工程链路：thermal truth、thermal frequency response、Loewner ROM、thermal LPV、SOC observer、Stage 12C、Stage 17 和 Stage 18 验证均有对应产物。
2. 相比二维等温 LPV 和当前 ECM+EKF，`thermal_voltage_observer` 在 Stage 12C 宽工况中具有更好的综合表现，尤其是端电压一致性和 aging-stress 行为。
3. Stage 17/18 引入 SPMe+EKF 后，不能再简单声称原始 thermal LPV 是所有指标最强；更准确的表述是：SPMe+EKF 的 SOC 中位误差曾略优于原始 3DLPV，3D thermal LPV 的电压预测、运行时间和 aging-stress 表现更优。
4. Stage 16/18 复查后，`thermal_voltage_ekf_dynamic_guarded_observer` 是后续推荐主线候选：它无 state clip、fallback 为 `0`，且 SOC/电压中位 RMSE 仍显著优于 SPMe+EKF 和原始 3DLPV 主线；`thermal_voltage_ekf_dynamic_observer` 保留为精度上界和消融对照。
5. 当前 ECM+EKF 仅保留为历史简化学术对比模型；新的 Stage 16 基准不再包含 ECM。
6. SOC residual/internal 分支不进入当前主线。它的 Stage 13B 增益过小，无法抵消模型复杂度。
7. 当前 aging truth 仍是 synthetic mismatch，不是完整物理 aging DFN。若论文或专利需要更强 aging 论证，应重新跑 Stage 13 full，并考虑更长 aging stress profile 或 deferred OKane2022 分支。
8. Stage 19 公开数据验证入口已经建立；在未做 Chen2020 到 LG M50LT 重新参数辨识前，所有公开数据结果都只能作为结构验证和跨电芯 mismatch 诊断。
9. Stage 20 轻量标定-验证已经完成：三参数 scalar 标定能小幅改善原始 thermal observer，但不能解决 guarded dynamic EKF 在公开数据上的大量 state clip。

## 6. 推荐复查入口

常规环境检查：

```powershell
.\.venv\Scripts\python scripts\check_environment.py
```

当前主线宽工况复查：

```powershell
.\.venv\Scripts\python scripts\run_stage12c_wide_soc_benchmark.py --run-set full --fail-fast
```

Stage 17 SPMe+EKF 对比复查：

```powershell
.\.venv\Scripts\python scripts\run_stage17_spme_dynamic_surrogate_ekf.py --run-set full --fail-fast
```

Stage 18 主线能力验证：

```powershell
.\.venv\Scripts\python scripts\run_stage18_mainline_capability_validation.py --run-set full --fail-fast
```

Stage 18 SPMe+EKF vs 3DLPV 对比图表：

```powershell
.\.venv\Scripts\python scripts\run_stage18_three_model_comparison.py --run-set full
```

Stage 16 thermal LPV EKF 候选复查：

```powershell
.\.venv\Scripts\python scripts\run_stage16_thermal_lpv_ekf.py --benchmark stage12c --run-set full --no-trace --no-figures --fail-fast
.\.venv\Scripts\python scripts\run_stage16_thermal_lpv_ekf.py --benchmark tuning --no-trace --no-figures --fail-fast
```

Stage 19 TU Berlin 公开数据结构验证：

```powershell
.\.venv\Scripts\python scripts\run_stage19_public_drive_cycle_validation.py --run-set pilot
.\.venv\Scripts\python scripts\run_stage19_public_drive_cycle_validation.py --run-set full
```

Stage 20 TU Berlin 公开数据轻量标定-验证：

```powershell
.\.venv\Scripts\python scripts\run_stage20_public_calibration_validation.py --run-set pilot --no-figures --fail-fast
.\.venv\Scripts\python scripts\run_stage20_public_calibration_validation.py --run-set full --no-figures --fail-fast
```

Stage 13 aging full 结果如需作为当前结论引用，应先重新生成：

```powershell
.\.venv\Scripts\python scripts\run_stage13_thermal_aging_mismatch.py --no-trace --fail-fast
```

频响数据、模型产物和阶段报告属于本地实验产物，**未纳入本仓库版本控制**（见文首说明与 `.gitignore`/`docs/environment.md`）。克隆仓库后如需复查 Stage 3/11 及后续阶段，要先按对应脚本重新生成这些产物（或向作者索取归档数据与模型）；不能在空仓库上直接跳过 Stage 3/11 做常规复查。
