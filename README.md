# 基于 P2D/DFN 的热调度 LPV SOC 估计实验报告

## 1. 实验目的

本项目围绕锂离子电池 P2D/DFN 物理模型，构建可在线运行的 SOC 估计器。核心问题是：在已有二维等温 LPV 电压模型基础上，引入温度作为第三个调度变量后，是否能在宽温度、宽工况、初始 SOC 偏差和老化失配下稳定提升 SOC 与端电压估计效果。

最终保留的主线方法是 `no-warmup thermal LPV voltage observer`。它用 nominal-capacity coulomb counting 预测 SOC，再用三维热调度 LPV 端电压模型的残差修正 SOC。三维调度变量为 SOC、C-rate 和 cell temperature。

## 2. 对比方法

实验保留三类模型：

- `thermal_voltage_observer`：主线方法。使用三维 thermal LPV 动态电压模型和温度调度的基线电压。
- `isothermal_voltage_observer`：二维等温 LPV 对比模型。只使用 SOC 和 C-rate 调度，不使用温度调度。
- `ecm_2rc_ekf`：Stage 12C 中的 2RC Thevenin ECM + EKF 学术简化对比模型。

同时保留 `coulomb_integral_baseline` 作为开环积分基线。SOC residual/internal 分支经过 Stage 13B 消融后没有进入主线。

## 3. 实验步骤

### 3.1 环境与基准模型

先用 PyBaMM Chen2020 参数集建立 lumped-thermal DFN 作为真值模型，并完成环境检查。当前环境中 PyBaMM、NumPy、SciPy、control、matplotlib、pandas 和 PyYAML 均可用，Chen2020 标称容量为 `5 Ah`，电压范围为 `2.5 V` 到 `4.2 V`。

### 3.2 二维等温 LPV 链路

二维链路先在 SOC 与 C-rate 网格上生成频响数据，再通过 Loewner 方法拟合局部 ROM，最后组装 LPV output-blending 模型。当前保留模型为 `models/lpv_output_blending`。

关键验证结果：

- Stage 4 Loewner summary 行数：`35`
- Stage 5 LPV validation：通过
- 二维 LPV 网格回归误差：max abs `0.0`，max rel `0.0`
- 最大离散极点模：`0.9764226319`

### 3.3 Thermal 三维 LPV 主线

三维链路先生成 Stage 10 thermal truth，再在 temperature / SOC / C-rate 网格上提取 no-warmup thermal frequency response。随后用 Loewner 方法生成 thermal ROM grid，并组装三维 thermal LPV output-blending 模型。当前主线模型为 `models/thermal_lpv_output_blending`。

关键验证结果：

- Stage 10 thermal truth：`16/16` cases 成功
- Thermal LPV 网格：`5` 个温度层 × `7` 个 SOC 层 × `5` 个 C-rate 层，共 `175` 个 workpoints
- Stage 11 thermal LPV validation：通过
- Thermal LPV 网格回归误差：max abs `0.0`，max rel `0.0`
- 最大离散极点模：`0.9987625886`

### 3.4 SOC Observer

SOC observer 的预测项来自 coulomb counting，修正项来自端电压残差：

1. 用当前估计 SOC 和电流积分得到 `soc_pred`。
2. 用 LPV 模型预测端电压。
3. 计算 measured voltage 与 predicted voltage 的残差。
4. 根据基线电压对 SOC 的局部斜率，把电压残差转换成有限幅值 SOC 修正。
5. 输出 `soc_hat`、电压残差、调度点、clip 计数和诊断字段。

二维等温 observer 与三维 thermal observer 共用这一路径；区别是 thermal observer 额外调度温度，并用 filtered cell temperature 进入 LPV 模型。

### 3.5 Stage 12C 宽工况基准

Stage 12C 是当前最完整的主线对比实验。真值由 Chen2020 lumped-thermal DFN 在工程内电流 profile 上生成，不使用外部 SOC/电压标签。实验覆盖 fresh、sensor bias、temperature bias 和 synthetic aging-stress rows，并加入 2RC ECM+EKF 对比。

运行结果：

- case count：`228`
- method row count：`912`
- failed case count：`0`
- fresh in-grid thermal observer temperature clip：`0`
- fresh in-grid thermal observer LPV clip：`0`

全量方法指标：

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE |
| --- | ---: | ---: | ---: | ---: |
| coulomb_integral_baseline | 228 | 68 | 0.0300000 | N/A |
| ecm_2rc_ekf | 228 | 222 | 0.0716803 | 0.0400935 V |
| isothermal_voltage_observer | 228 | 74 | 0.0190827 | 0.0181717 V |
| thermal_voltage_observer | 228 | 38 | 0.0143019 | 0.00888771 V |

Thermal observer 与 ECM+EKF 的成对比较：

- paired cases：`228`
- thermal SOC RMSE 更优：`227`
- ECM+EKF SOC RMSE 更优：`1`
- thermal 相对 ECM+EKF 的 median SOC RMSE 降低量：`0.0594957`
- thermal 相对 ECM+EKF 的 median voltage RMSE 降低量：`0.027534 V`

### 3.6 Stage 13 Synthetic Thermal Aging Mismatch

Stage 13 用 synthetic thermal aging mismatch 验证主线 observer 在容量、LLI 初始 SOC 偏移和电阻/极化缩放失配下的行为。该阶段不声称是完整物理老化模型，而是用于验证电压残差修正能否抵抗 nominal model 与 aged truth 之间的主要偏差。

运行结果：

- case count：`288`
- row count：`864`
- hard failures：`0`

全量方法指标：

| 方法 | case count | warning count | median SOC RMSE | median voltage RMSE |
| --- | ---: | ---: | ---: | ---: |
| coulomb_integral_baseline | 288 | 0 | 0.0297121 | N/A |
| isothermal_voltage_observer | 288 | 21 | 0.0133225 | 0.0105084 V |
| thermal_voltage_observer | 288 | 0 | 0.00651072 | 0.00679019 V |

### 3.7 SOC Residual 消融结论

Stage 13B 检查了 SOC internal/residual compensation 是否值得进入主线。结果显示，`soc_residual_plus_thermal_voltage_observer` 相比 `thermal_voltage_observer` 的 median SOC RMSE 改善只有约 `1.98421e-05`，电压 RMSE 改善也只有约 `0.16%`。该分支没有带来足够的主线收益，因此只保留报告结论，不保留可运行主线。

## 4. 最终结论

1. 三维 thermal LPV 主线已经形成完整链路：thermal truth、thermal frequency response、Loewner ROM、thermal LPV、SOC observer 和 Stage 12C/13 验证均可加载和复查。
2. 在 Stage 12C 宽工况基准中，thermal observer 是整体最强方法：median SOC RMSE 低于二维等温 LPV、coulomb baseline 和 ECM+EKF；median voltage RMSE 也显著低于二维等温 LPV 和 ECM+EKF。
3. 在 synthetic thermal aging mismatch 中，thermal observer 的优势更明确：median SOC RMSE 从 coulomb baseline 的 `0.0297121` 和等温 LPV 的 `0.0133225` 降到 `0.00651072`，且 warning count 为 `0`。
4. 二维等温 LPV 仍有保留价值：它是必要对比基线，并且在部分 clean fresh short profiles 上 SOC RMSE 可能略优；但整体宽工况与 aging-stress 结果支持 thermal scheduling。
5. 当前 ECM+EKF 是有效的简化学术对比模型，但不是充分调参的 production ECM estimator。它的 warning count 和 parameter clipping 显示，如果要做更强 ECM baseline，需要重新设计 HPPC 标定、区分充放电脉冲并调 EKF 噪声。
6. SOC residual/internal 分支当前不进入主线。它在 Stage 13B 中对 thermal observer 的增益过小，无法抵消额外模型复杂度。

## 5. 局限与后续工作

- 当前 aging truth 是 synthetic mismatch，不是完整物理 aging DFN；若要强调 capacity fade 主导误差，需要更长 aging stress profile 或更物理的老化真值模型。
- Stage 12C 的 fresh clean cases 说明 thermal scheduling 并不保证每个短 profile 的 SOC RMSE 都优于等温模型；它更稳定地改善电压一致性、warning 行为和 aging/温度相关 stress。
- ECM+EKF 对比还可以加强，但应作为单独实验推进，避免干扰当前 thermal LPV 主线。

## 6. 推荐复查入口

```powershell
.\.venv\Scripts\python scripts\check_environment.py
.\.venv\Scripts\python scripts\run_stage12c_wide_soc_benchmark.py --run-set full --fail-fast
.\.venv\Scripts\python scripts\run_stage13_thermal_aging_mismatch.py --no-trace --fail-fast
```

长耗时频响数据已经保留在 `data/` 和 `models/` 中；常规复查不需要重新跑 Stage 3 或 Stage 11 frequency response。
