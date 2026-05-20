# P2D-SOC 轻量化模型项目 TODO

更新时间：2026-05-20

> 当前文件保留早期阶段 0-9、SOC internal 和专利修订记录，作为历史 TODO。当前最新工程状态以 `README.md`、`TODO_NEXT.md` 以及 Stage 12C/16/17/18/19 报告为准。

## 项目目标

构建一个基于 PyBaMM DFN/P2D 高保真模型的轻量化 SOC 预测与端电压估计模型。当前路线已经从“手推解析传递函数”调整为“高保真数值频响辨识 + Loewner 降阶 + LPV 输出融合”。

在线阶段目标结构为：

```text
SOC 主状态（库仑积分）
+ LPV ROM 动态电压补偿
+ 端电压残差反馈校正 SOC
```

当前阶段暂不写死板端 RAM、Flash、采样周期、定点/浮点等约束。板端部署约束在 SOC 观测器闭环稳定后再补充。

## 当前状态

- 阶段 0-9：早期二维等温 LPV、SOC observer、鲁棒性验证和 C 导出框架已完成；C replay 仍受本机 C 编译器缺失阻塞。
- 阶段 10-11：三维 no-warmup thermal LPV 主线已完成，模型目录为 `models/thermal_lpv_output_blending`，网格为 `5 × 7 × 5 = 175` 个 workpoints，Stage 11 validation 通过。
- 阶段 12C：宽工况多方法 benchmark 已完成，`thermal_voltage_observer` 在 228 cases 上取得 median SOC RMSE `0.0143019`、median voltage RMSE `0.00888771 V`。
- 阶段 13B：SOC residual/internal 消融已完成，增益过小，不进入当前主线。
- 阶段 17：新增 `spme_dynamic_surrogate_ekf` 对比。SPMe+EKF 的 median SOC RMSE `0.0133524` 略优于 3DLPV，但 voltage RMSE 较差。
- 阶段 18：主线能力验证和多模型对比已完成。current dynamic EKF 在 SOC/电压中位 RMSE 上最优；guarded dynamic EKF 接近且 max state clip 为 `0`；原始 3DLPV 主线 runtime 最优；SPMe+EKF warning count 最低。Stage18 现已显式推荐 `thermal_voltage_ekf_dynamic_guarded_observer` 作为后续主线候选。
- 阶段 16：thermal LPV EKF 扩展和 dynamic-gain clip 复查已完成。`thermal_voltage_ekf_dynamic_observer` 在 228 cases 上达到本轮候选门槛，median SOC RMSE `0.00818928`、median voltage RMSE `0.00699280 V`、fallback count `0`，但 max state clip 为 `462`；宽边界诊断版在 `52` 个 case 中低于 `0.7`，说明该状态确实在压低动态极化幅值。guarded 版 max state clip 为 `0`，median SOC RMSE `0.00828827`、median voltage RMSE `0.00755154 V`，作为稳健主线候选。
- 阶段 19：TU Berlin 公开 drive-cycle 结构验证入口已实现，包含统一 trace schema、pilot/full 配置、五种方法 replay 和独立报告。当前本机数据路径为 `data/public/Lithium-Ion Battery Drive Cycle Dataset/2_preprocessed`，pilot 已发现 `60` 个预处理 CSV 并完成 3 个 25C case 的五方法结构验证，full 已覆盖全部 `60` 个预处理 CSV 且无 hard failure。
- 阶段 20：TU Berlin 公开数据轻量标定-验证已完成。三参数 scalar 标定得到 `capacity_scale_cal=1.0`、`voltage_bias_cal_v=-0.004 V`、`dynamic_gain_cal=1.19`；validation split 上原始 thermal observer 小幅改善，但 guarded EKF 的 state clip 未降低，说明下一轮应考虑 OCV/SOC correction table 或 temperature-specific dynamic gain。
- 当前关键结论：论文/报告主线推荐采用 guarded dynamic EKF；current dynamic EKF 保留为精度上界和消融对照。`dynamic_gain` 继续定义为 empirical dynamic-polarization mismatch gain，不写作电阻/SOH 辨识。SOC residual/internal 不进入主线；ECM+EKF 只保留历史基线，不再进入新的 Stage16 基准。

## 关键结果

### 阶段 4 Loewner ROM

- 输入数据：阶段 3 的 `medium_high/default` 频响数据。
- 目标输出：端电压 `voltage_terminal`。
- 默认阶数：4 阶。
- 输出目录：`models/loewner_rom_grid/`。
- 报告目录：`reports/stage4_loewner/`。
- 质量结果：
  - 35/35 个 ROM 生成成功。
  - 所有导出 ROM 连续极点稳定。
  - 35/35 个点触发过稳定极点反射。
  - 34/35 个点通过默认阈值。
  - 边界弱点：`SOC=0.10, C-rate=+2C`，剔除最低频后的平均相对误差约 `2.06%`，略高于 `2%` 阈值。

### 阶段 5 LPV 输出融合

- 输入模型：35 个端电压 Loewner ROM。
- 融合策略：输出融合，不插值 `A/B/C/D`。
- 在线状态：35 个局部 ROM 全部保留状态并同步推进。
- 总状态数：`35 × 4 = 140`。
- 默认采样时间：`1.0 s`。
- 在线调度语义：基线电压和局部 ROM 权重使用 `I_bias_slow / I_1C`，动态输入使用 `I - I_bias_slow`。
- 默认慢偏置时间常数：`30 s`。
- 输出模型：`models/lpv_output_blending/voltage_lpv_model.npz`。
- 结构验证：
  - 网格点频响回归误差为 `0.0`，说明 LPV 封装在网格点能准确退化为对应局部 ROM。
  - 双线性权重和误差为 `0.0`，说明调度权重计算自洽。
  - 最大离散极点模值约 `0.9764`，离散模型稳定。

### 阶段 5B/5C LPV 备选方向（预研，不阻塞主线）

当前主线继续采用“统一 4 阶 Loewner ROM + Output Blending”。以下两个方向先作为预研/对照实验记录，不作为进入 SOC 估计器 C 化前的必要条件。

#### 阶段 5B：矩阵插值 LPV 对照实验

目标：

- 评估直接插值 `A/B/C/D` 的 LPV 状态空间模型是否能减少状态数，并改善或保持端电压预测效果。
- 与当前 Output Blending 方案做同工况对照，而不是直接替换主线。

关键前提：

- 局部 ROM 必须统一阶数；当前 4 阶 ROM 满足“阶数统一”这个最低前提。
- 还必须处理状态坐标一致性。独立 Loewner ROM 的状态坐标任意，不能直接混合矩阵。
- 需要研究极点匹配、模态排序、实模态规范化、平衡实现对齐或相似变换对齐等方法。

计划产物：

- 独立输出目录，例如 `models/lpv_matrix_interpolation/`。
- 独立报告目录，例如 `reports/stage5b_matrix_lpv/`。
- 报告需对比 Output Blending：网格点回归、网格间频响连续性、插值后稳定性、阶段 6 时域 RMSE、阶段 7/8 SOC warning。

验收判断：

- 插值后所有调度点连续极点/离散极点稳定。
- 网格点能回归对应局部 ROM 或误差可解释。
- 阶段 6/7/8 指标不劣于当前 Output Blending，特别是不能扩大 `offgrid_dynamic +0.05` warning。
- 若无法处理状态坐标一致性或误差明显变差，则保留 Output Blending 主线。

优先级：

- 研究价值高，工程风险也高。
- 当前不作为 C 化前置任务，只有在需要论文/报告对比、统一状态 LPV 观测器或 140 状态资源不可接受时启动。

#### 阶段 5C：可变阶 Output Blending 轻量化实验

目标：

- 在仍采用 Output Blending 的前提下，允许不同工作点使用不同 ROM 阶数，以减少总状态数和计算量。
- 保留“不插值矩阵、不要求状态坐标一致”的优点。

关键前提：

- 当前代码实现强制 `required_order=4`，状态数组为规则张量，暂不支持可变阶。
- 可变阶需要改为每个局部 ROM 独立状态，或使用扁平状态数组 + offset 表。
- 元数据需记录每个工作点阶数、状态偏移、局部矩阵尺寸和总状态数 `sum(order_i)`。

候选策略：

- 简单工作点使用 2/3 阶，普通工作点使用 4 阶，复杂边界点如 `SOC=0.10, C-rate=+2C` 可尝试 5/6 阶。
- 先基于阶段 4 的误差扫描自动选阶，再生成可变阶 Output Blending 模型。

计划产物：

- 独立输出目录，例如 `models/lpv_output_blending_variable_order/`。
- 独立报告目录，例如 `reports/stage5c_variable_order_lpv/`。
- 报告需给出总状态数、乘加次数估算、Flash/RAM 估算，以及阶段 6/7/8 对比结果。

验收判断：

- 总状态数或计算量相对当前 140 状态方案有明确下降。
- 阶段 6 端电压 RMSE、阶段 7/8 SOC 收敛和 warning 不劣于当前统一 4 阶方案。
- C 化数据结构可清晰表达，不引入难以维护的状态切换逻辑。

优先级：

- 更偏工程轻量化优化。
- 当前建议等板端 RAM/Flash/算力约束明确后再启动；若 140 状态方案可接受，则不必优先做。

### 阶段 6 高保真时域对照

- 验证对象：LPV 端电压预测 vs PyBaMM DFN 端电压。
- 验证工况：4 个非网格时域工况。
- 输出目录：`data/stage6_time_domain_validation/`。
- 报告目录：`reports/stage6_time_domain_validation/`。
- 全部工况：
  - DFN `solution.t` 与 `t_eval` 完全一致。
  - 未触发电压截止事件。
  - LPV clip 次数为 `0`。

慢偏置电流调度的 RMSE：

| 工况 | RMSE |
| --- | ---: |
| `mid_soc_pulse` | `10.1 mV` |
| `offgrid_dynamic` | `30.4 mV` |
| `low_soc_discharge` | `25.3 mV` |
| `high_soc_mild_charge` | `14.8 mV` |

即时电流调度 RMSE 约 `45.9 mV` 到 `128.9 mV`，明显偏大。因此后续在线模型应采用：

```text
C-rate_schedule = I_bias_slow / I_1C
delta_I = I - I_bias_slow
V_pred = V_base(SOC, C-rate_schedule) + ROM(delta_I)
```

阶段 5 调度语义修正后，默认 `LPVVoltageModel.step(...)` 已采用上述慢偏置调度；阶段 6 复验中默认慢偏置路径与手工慢偏置诊断路径的一致性误差为 `0.0`。

### 阶段 7 SOC 估计器

- 估计器形式：SOC 主状态库仑积分，LPV 模型预测端电压，电压残差按基线电压斜率转换为小步 SOC 校正。
- 核心接口：`LPVSOCObserver.step(current_a, measured_voltage_v, dt_s=None)`。
- 输出目录：`data/stage7_soc_estimator_validation/` 与 `reports/stage7_soc_estimator/`。
- 默认参数：
  - `gain = 0.05`
  - `residual_filter_tau_s = 5.0`
  - `max_abs_soc_correction_per_step = 5e-4`
  - `min_abs_slope_v_per_soc = 0.2`
- 全工况验证：
  - 4 个阶段 6 默认工况 × 初始 SOC 偏差 `[-0.05, +0.05]`。
  - 8/8 个用例最终 SOC 误差小于开环。
  - 中位 SOC 误差降低比例约 `62.3%`。
  - LPV clip 次数均为 `0`。
  - `offgrid_dynamic +0.05` 与 `low_soc_discharge -0.05` 仍触发电压残差 warning，需要后续调参或扩展验证。

## 下一步优先级

### P0：修正阶段 5 在线调度语义（已完成）

任务：

- 已修改 `LPVVoltageModel.step(...)`。
- 基线电压和局部 ROM 权重已改为使用慢偏置 C-rate。
- 动态输入继续使用 `delta_I = I - I_bias_slow`。
- 元数据中已明确记录：
  - `schedule_c_rate_source = slow_bias_current`
  - `dynamic_input = current_minus_slow_bias_current`
  - `baseline_schedule = SOC_and_slow_bias_c_rate`
  - `current_bias_filter_tau_s`
- 已重新生成阶段 5 LPV 模型。
- 已重新运行阶段 6 全工况验证。

验收标准：

- 阶段 5 验证继续通过。
- 阶段 6 慢偏置调度结果已成为默认 LPV 输出结果。
- `mid_soc_pulse`、`low_soc_discharge`、`high_soc_mild_charge` 不触发误差警告。
- `offgrid_dynamic` RMSE 约 `30.4 mV`，记录为复杂动态边界工况，进入后续优化。

### P1：扩展阶段 6 验证工况

任务：

- 增加随机电流工况。
- 增加更长时长的 SOC 漂移工况。
- 增加低 SOC 高倍率放电边界工况。
- 增加高 SOC 温和充电边界工况。
- 增加不同 `current_bias_filter_tau_s` 的敏感性分析。

验收标准：

- 端电压 RMSE 大部分保持在 `10~30 mV`。
- 最大误差大部分低于 `100 mV`。
- 明确误差高发区域：低 SOC、高倍率、快速阶跃、OCV 平台区。

### P2：设计 SOC 观测器（已完成第一版）

任务：

- 已实现 SOC 主状态库仑积分：

```text
SOC_dot = -I / (3600 Q)
```

- 已使用 LPV ROM 预测端电压：

```text
V_pred = V_base(SOC_hat, C-rate_schedule) + delta_V_rom
```

- 已使用端电压残差修正 SOC：

```text
e_v = V_meas - V_pred
SOC_hat = SOC_pred + correction(e_v)
```

- 第一版采用基线电压斜率近似增益，并加入残差低通、单步校正限幅、SOC 边界限幅和低斜率保护。

验收标准：

- 输入电流和端电压测量后，可以在线输出 `SOC_hat`、`V_pred`、`voltage_residual`。
- 在带 `±0.05` 初始 SOC 偏差的 8 个测试中，8/8 个最终 SOC 误差小于开环。
- 当前未加入电压噪声和电流传感器偏置；低可观性和噪声鲁棒性需要下一阶段继续验证。

### P3：内部变量扩展

任务：

- 阶段 3 已经提取内部变量频响，但阶段 4/5 当前只处理端电压。
- 后续可为关键内部变量建立 ROM：
  - 表面浓度
  - 电解液浓度
  - 反应过电势
  - 界面电流密度
- 用于增强诊断、约束和更复杂的 SOC/状态估计器。

验收标准：

- 内部变量 ROM 与阶段 3 频响数据误差可控。
- 内部变量 LPV 输出在非网格点连续、稳定。
- 明确哪些内部变量对 SOC 估计有实际收益。

### P4：板端部署准备

任务：

- 确定目标采样周期。
- 评估 140 状态 LPV 全并行方案的 RAM/Flash/计算量。
- 对比全 35 ROM 并行、局部 4 ROM 并行、状态缓存切换三种方案。
- 设计 C 代码导出格式。
- 根据目标硬件决定浮点或定点。

验收标准：

- 给出每步乘加次数、RAM 占用、Flash 占用估算。
- 生成可移植 C 接口草案。
- 在桌面端回放测试中 C/Python 输出一致。

## 当前待确认事项

- 阶段 5 修正后，默认 `current_bias_filter_tau_s` 是否继续使用 `30 s`，还是通过阶段 6 敏感性分析重新选择。
- `SOC=0.10, +2C` 的 Loewner ROM 是否需要后续重跑频响或调整阶数。
- SOC 估计器下一版是继续调参并加入噪声/电流偏置鲁棒性，还是升级为标量 EKF。
- 板端目标硬件、采样周期、浮点支持、RAM/Flash 约束。

## 日志规则

- 每次修改都记录到 `logs/YYYY-MM-DD.md`。
- 日志包含：日期、修改内容、原因、影响文件、验证结果、下一步。
- 生成数据和模型必须包含元数据，能追溯参数集、模型选项、SOC/C-rate 工作点、符号约定和生成脚本。

## 追加阶段：负极平均浓度 SOC 对比支线

目标：
- 保留当前“库仑积分 SOC 主状态 + 端电压残差校正”为 baseline。
- 新增按负极平均颗粒浓度定义的 SOC 估计通路：

```text
SOC = (cbar_s_n - c_s_n_0pct) / (c_s_n_100pct - c_s_n_0pct)
```

当前实现状态：
- Stage 3 已新增 `cs_avg_n` 输出，对应 PyBaMM 变量 `Average negative particle concentration [mol.m-3]`。
- 已新增 SOC internal residual 建模链路：
  - `scripts/run_stage4_soc_internal.py`
  - `configs/stage4_soc_internal.yaml`
  - `src/p2d_soc/soc_internal.py`
- 已新增 SOC internal LPV 链路：
  - `scripts/run_stage5_soc_internal_lpv.py`
  - `configs/stage5_soc_internal_lpv.yaml`
  - `configs/stage5_soc_internal_lpv_smoke.yaml`
- 已新增方法对比入口：
  - `scripts/run_stage7_soc_method_comparison.py`
  - `configs/stage7_soc_method_comparison.yaml`
  - `configs/stage7_soc_method_comparison_smoke.yaml`
- 已新增 `LPVInternalSOCObserver`，其 SOC 预测主状态来自负极平均浓度库存积分 + residual ROM，电压残差校正仍通过 `soc_offset` 注入，避免直接改写 ROM 状态。

已完成 smoke：
- `SOC=0.50, C-rate=+1C` 已重跑 Stage 3 medium_high/default，确认生成 `H__cs_avg_n`。
- 单点 SOC residual ROM 已生成，残差幅值约为总 SOC 频响的 `3%`，4 阶 residual ROM 通过当前阈值。
- 单点 SOC internal LPV smoke 通过，最大频响回归绝对误差约 `2.53e-7`，最大离散极点模值约 `0.9960`。
- `mid_soc_pulse` smoke 方法对比通过，两种方法均优于开环；在单点 SOC internal smoke 模型下，新方法结果与原库仑积分 baseline 几乎一致。

待完成：
- 重新运行 Stage 3 全 35 个 medium_high/default 工作点，补齐 `cs_avg_n`。
- 运行 `scripts/run_stage4_soc_internal.py` 生成全网格 SOC residual ROM。
- 运行 `scripts/run_stage5_soc_internal_lpv.py` 生成 `models/lpv_soc_internal/`。
- 运行 `scripts/run_stage7_soc_method_comparison.py --profile all --fidelity medium_high`，正式比较原库仑积分 SOC 方法和负极平均浓度 SOC 方法。
- 若新方法在 clean/robustness/stress 中没有明显优势，则保留库仑积分主线，把负极平均浓度 SOC 写为可选电化学定义和老化扩展接口。

## 2026-05-10 状态评估更新

当前已经达到“PC 端闭环通路跑通”的阶段：

- 端电压 LPV 模型已经可调用并通过阶段 5 自检，状态数为 `140`，最大离散极点模值约 `0.9764`。
- 阶段 6 的高保真 DFN 非网格时域验证表明，慢偏置调度下端电压预测 RMSE 约为 `10.1~30.4 mV`。
- 阶段 7 的 SOC 估计器已经完成第一版闭环验证，8/8 个初始 SOC 偏差用例最终 SOC 误差均小于开环库仑积分，中位 SOC 误差降低比例约 `62.3%`。
- 当前仍有两个风险点：`offgrid_dynamic +0.05` 与 `low_soc_discharge -0.05` 触发电压残差 warning，说明复杂动态和低 SOC 高倍率边界仍需调参或扩展验证。

下一步优先级更新：

1. 扩展阶段 7 鲁棒性验证：加入电压噪声、电流传感器偏置、容量误差和更长时间工况。
2. 做参数敏感性分析：扫描 `gain`、`residual_filter_tau_s`、`max_abs_soc_correction_per_step` 和 `current_bias_filter_tau_s`。
3. 在鲁棒性通过后，拆出 C 友好的状态结构和参数导出格式。
4. C 化通过桌面端回放一致性测试后，再进入交叉编译、板端部署和 PC 可视化上位机。

## 阶段 8：鲁棒性验证与参数敏感性分析

报告入口：

- `reports/stage8_soc_estimator_robustness/robustness_sensitivity_report.md`

当前状态：

- 已建立阶段 8 主报告，记录阶段 5/6/7 baseline、当前两个 warning 用例、鲁棒性验证设计、参数敏感性分析设计和后续追加记录格式。
- 已实现 `configs/stage8_soc_estimator_robustness.yaml`、`src/p2d_soc/soc_robustness.py` 和 `scripts/run_stage8_soc_robustness.py`。
- 已扩展 `LPVSOCObserverConfig.capacity_scale`，估计器库仑积分可按容量误差回放，LPV 端电压模型仍保持标称容量。
- 已完成 smoke、robustness 和 sensitivity 三类套件：
  - smoke：`mid_soc_pulse` clean 与 `10 mV` 电压噪声均通过，2/2 优于开环。
  - robustness：56/56 case 优于开环，中位 SOC 误差降低比例约 `59.6%`，LPV clip 为 `0`，warning `18` 个，集中在 `offgrid_dynamic` 与 `low_soc_discharge` 的电压残差风险区。
  - sensitivity：864/864 case 优于开环，中位 SOC 误差降低比例约 `67.1%`，LPV clip 为 `0`。
- 推荐参数已通过 robustness 复验并固化为阶段 7 默认参数：`gain=0.10`、`residual_filter_tau_s=2.0 s`、`max_abs_soc_correction_per_step=1.0e-3`、`current_bias_filter_tau_s=10.0 s`。
- 推荐参数 robustness 复验结果：56/56 case 优于开环，中位 SOC 误差降低比例约 `58.9%`，LPV clip 为 `0`，warning 从 baseline 的 `18` 降到 `7`。
- 阶段 7 clean 复验结果：8/8 case 优于开环，中位 SOC 误差降低比例约 `60.8%`，LPV clip 为 `0`，warning 从原阶段 7 的 `2` 降到 `1`。
- 已完成推荐参数下的组合扰动 stress 压力测试：80/80 case 优于开环，中位 SOC 误差降低比例约 `56.6%`，LPV clip 为 `0`，warning `11` 个。
- stress warning 分布：`offgrid_dynamic` 10/20，`low_soc_discharge` 1/20，`mid_soc_pulse` 与 `high_soc_mild_charge` 均为 0；warning 仍是端电压残差超阈值，不是 SOC 闭环失败。

下一步任务：

1. 整理 C 化前接口冻结清单：估计器状态结构、LPV 参数导出格式、输入输出单位、定点/浮点约束和采样周期。
2. 实现桌面端 C 回放一致性测试，确认 C 版本与 Python 版本在同一 CSV 工况下逐步输出一致。
3. 将 `offgrid_dynamic +0.05` 作为 C 化前端电压残差风险项单独跟踪；若需要进一步降低 warning，优先诊断 LPV 基线叠加、局部 ROM 质量和动态调度，而不是继续盲目调 `gain`。
4. 如果后续更长时间或组合扰动显示电流偏置导致 SOC 漂移，再引入电流偏置估计、容量自适应或标量 EKF。
5. C 化通过桌面端回放一致性测试后，再进入交叉编译、板端部署和 PC 可视化上位机。

## 阶段 9：C 化前接口冻结与桌面端 C 回放

当前状态：

- 已新增阶段 9 配置、参数导出模块、导出脚本、C99 参考实现和桌面端 C 回放验证脚本。
- 已从 `models/lpv_output_blending/voltage_lpv_model.npz` 导出 `models/c_export/soc_observer_v1/` 参数包，包含 `params.json`、`params.npz`、`soc_observer_params.h` 和 `soc_observer_params.c`。
- 导出参数已按阶段 7 默认配置固化：`gain=0.10`、`residual_filter_tau_s=2.0 s`、`max_abs_soc_correction_per_step=1.0e-3`、`current_bias_filter_tau_s=10.0 s`。
- C 参考实现使用 C99 + `double`，保留 35 个局部 4 阶 ROM，显式状态数为 `140`。
- 当前机器 PATH 中未发现 `gcc`、`clang` 或 `cl`，因此 C 可执行文件尚未构建，8 个阶段 7 clean CSV 的 C/Python 逐样本一致性回放尚未执行。
- `reports/stage9_c_replay/summary.json` 已记录编译器缺失状态；参数导出链路不受影响。

下一步任务：

1. 安装或配置桌面端 C 编译器，例如 MinGW `gcc`、LLVM `clang` 或 Visual Studio `cl`。
2. 重新运行 `scripts/run_stage9_c_replay.py`，生成 C 可执行文件并回放 8 个阶段 7 clean CSV。
3. 验收 C/Python 一致性：`soc_hat` 最大差值目标 `<= 1e-10`，`voltage_pred_v` 最大差值目标 `<= 1e-9 V`，`lpv_clip_count` 逐样本一致。
4. clean C 回放通过后，再扩展到阶段 8 stress CSV 回放。
5. C 回放通过后冻结参数导出格式，再进入交叉编译和板端通信方案。

## 专利文档修订记录（2026-05-10）

当前状态：
- 已完成 `V4.docx` 的公式链条和批注对应修订，并生成备份 `V4.bak-before-formula-fix.docx`。
- 专利主线已统一为：高保真 P2D/DFN 模型 -> SOC x C-rate 二维频域响应提取 -> 端电压 ROM 与 SOC 残差 ROM -> LPV 输出融合 -> 负极平均固相锂浓度 SOC 主状态 -> 端电压残差校正。
- SOC 主状态已从单纯库仑积分表述，调整为“负极平均固相锂浓度定义 + 锂库存积分主趋势 + SOC 残差动态补偿 + 电压残差校正”。
- 已修正 V4 中不可读或不完整的公式，覆盖 P2D/DFN 基础方程、OCP 表述、SOC 定义、频响提取、Loewner ROM、LPV 输出融合和在线 SOC 校正。
- 已将错误展开的 Chen2020 OCP 经验式改为参数集函数形式：`graphite_LGM50_ocp_Chen2020` 与 `nmc_LGM50_ocp_Chen2020`。
- Chen2020 常用参数表保留为“参数、含义、单位、负极取值、隔膜取值、正极取值、备注”的工程可读格式。

验证结果：
- `V4.docx` 可被解析，结构检查结果为 419 个段落、1 个表格、6 个 OMML 公式对象。
- 所有批注均有锚点，未发现脱锚批注。
- 已清零旧路线或错误残留关键词：`公式？`、`Δ∈Δ`、`\bar`、`\frac`、`H{SOC`、`Uocpneg`、`Uocppos`、`PINN`、`Kramers`、`Kronig`、`UKF`、`NIS`、`库伦积分`。
- 当前环境未发现 Word、LibreOffice 或 Pandoc 渲染工具，因此尚未完成页面级视觉渲染检查。

下一步：
1. 用本机 Word 打开 `V4.docx`，人工检查公式换行、表格分页和批注位置。
2. 若需要正式提交版，生成一个删除批注的 clean 版本，并保留当前 V4 作为带批注核对版。
3. 后续继续检查权利要求书、摘要和实施例描述是否完全匹配“负极平均固相锂浓度 SOC + SOC 残差 ROM”的最终专利主线。
4. 若专利中需要流程图，后续补画离线建模、在线估计和部署验证三阶段流程图。

## 2026-05-19 文档同步记录

当前主线状态：

- `README.md` 已同步到 Stage 18 后的项目状态。
- 当前主线仍为 `thermal_voltage_observer`，即三维 thermal LPV 端电压模型 + 电压残差 SOC 校正。
- Stage 12C full 是当前最完整的宽工况多方法基准：
  - `thermal_voltage_observer`: median SOC RMSE `0.0143019`，median voltage RMSE `0.00888771 V`，warning count `38/228`。
  - `isothermal_voltage_observer`: median SOC RMSE `0.0190827`，median voltage RMSE `0.0181717 V`，warning count `74/228`。
  - `ecm_2rc_ekf`: median SOC RMSE `0.0716803`，median voltage RMSE `0.0400935 V`，warning count `222/228`。
- Stage 17 full 新增 `spme_dynamic_surrogate_ekf`：
  - `spme_dynamic_surrogate_ekf`: median SOC RMSE `0.0133524`，median voltage RMSE 约 `0.0136 V`，warning count `17/228`。
  - `thermal_voltage_observer`: median SOC RMSE `0.0143019`，median voltage RMSE `0.00888771 V`，warning count `38/228`。
- Stage 18 three-model comparison 的准确表述：
  - SPMe+EKF 在 SOC 中位误差和 warning count 上略优。
  - 3DLPV+电压残差校正在端电压预测、运行时间和 aging-stress 结论检查上更优。
  - 因此后续文档不应再写“thermal observer 所有指标最强”。
- 当前 `reports/stage13_thermal_aging_mismatch/summary.csv` 已被小规模复查覆盖，只有 `6` 行；如需引用 288-case aging full 结果，需要重新运行 Stage 13 full 或引用 Stage 13B 历史消融报告中的 full 记录。

下一步：

1. 若论文/专利需要 aging full 表格，先重跑 `scripts/run_stage13_thermal_aging_mismatch.py --no-trace --fail-fast`。
2. 若需要增强 SOC 精度对比，优先围绕 Stage 17 SPMe+EKF 做解释和图表，而不是重新引入 SOC residual/internal。
3. 若需要更强 ECM baseline，把 ECM 标定和 EKF 噪声调参作为独立分支推进，避免干扰当前 3DLPV 主线。
4. C replay 仍需安装或配置 `gcc`、`clang` 或 `cl` 后再继续。
