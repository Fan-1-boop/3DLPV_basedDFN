# OKane2022 完整老化模型三层路线计划（暂缓执行）

## Summary

后续完整老化路线改为使用 `OKane2022` 参数集，因为本地已确认 `OKane2022 + DFN + lumped thermal + SEI/plating/cracking/LAM` 可以 build。当前主线仍不执行该路线，继续使用已有 Stage 13 synthetic aging mismatch 机制。本文档只记录后续路线，不改变当前 Chen2020 thermal LPV / SOC observer 主线。

## Current Decision

- 当前不执行 OKane2022 完整物理老化路线。
- 当前主线继续使用已有 `Stage 13 synthetic thermal aging mismatch`。
- OKane2022 用于后续完整物理老化研究；Chen2020 仍作为当前 thermal LPV/SOC observer 主线。
- OKane2022 分支必须与 Chen2020 主线隔离，所有输出使用独立 `stage14/15/16` 目录。

## Layer 1: 物理老化 Truth Model

新增独立 `Stage 14 OKane2022 physical aging truth`，不覆盖 Chen2020 当前 Stage 10-13 结果。

Truth model 使用 PyBaMM：

- parameter set: `OKane2022`
- model: `DFN`
- thermal: `lumped`
- SEI: `solvent-diffusion limited`
- SEI film resistance: `distributed`
- SEI porosity change: `true`
- lithium plating: `partially reversible`
- lithium plating porosity change: `true`
- particle mechanics: `("swelling and cracking", "swelling only")`
- SEI on cracks: `true`
- loss of active material: `stress-driven`

执行策略：

- 先跑小规模 aging protocol，再在 aging checkpoints 做 Stage 6 风格 replay。
- 输出电压、温度、true SOC、capacity loss、LLI、LAM、SEI loss、plating loss、crack/SEI-on-crack 相关状态。
- Observer 侧第一版仍用现有 fresh thermal observer 做对比，不立刻改估计器结构。

## Layer 2: SOH Proxy 映射与 Synthetic Aging 校准

从 OKane2022 physical aging truth 提取低维 SOH proxy：

- `Q_eff_Ah / capacity_scale`
- `lli_soc_offset`
- `resistance_or_polarization_scale`
- `lam_n / lam_p`
- `sei_loss_capacity`
- `plating_loss_capacity`

把这些 proxy 映射回当前 Stage 13 synthetic aging 的三个维度：

- `capacity_scale`
- `lli_initial_soc_offset`
- `resistance_scale`

目标：

- 判断当前简单老化机制是否足够代表 OKane2022 的主要可观测效应。
- 如果 synthetic aging 能复现大部分 SOC/voltage residual 趋势，就继续用简单机制做大规模验证。
- 如果不能，再扩展 Stage 13 synthetic 参数化，而不是直接把完整老化维度塞进 LPV 网格。

## Layer 3: SOC/SOH 联合估计器

只在 Layer 1/2 证明“老化状态可观测且对 SOC 估计有稳定收益”之后再做。

第一版不做完整高维老化状态估计，只估计低维慢变量：

- `Q_eff_hat`
- `soc_inventory_offset_hat`
- `polarization_scale_hat`

估计器策略：

- 快速状态仍是 SOC。
- SOH proxy 用慢时间尺度更新。
- 电压残差先用于 SOC correction，再用长期偏差统计更新 SOH proxy。
- 不把老化维度直接加入 Stage 11 LPV 网格，避免 `SOC × C-rate × temperature × aging` 造成频响/ROM 规模爆炸。
- 若联合估计不稳定，降级为离线 SOH calibration + 在线 SOC observer。

## Test Plan

Layer 1 acceptance:

- OKane2022 full degradation DFN build 成功。
- aging simulation 无 NaN/Inf、无异常 cutoff。
- SEI/plating/LAM/capacity loss 指标趋势合理。
- aging checkpoints 的 replay 可生成完整 voltage/temperature/SOC trace。

Layer 2 acceptance:

- SOH proxy 可从 PyBaMM outputs 稳定提取。
- synthetic aging proxy 能解释主要 voltage residual 和 SOC drift 趋势。
- 若 proxy 映射误差大，报告具体缺失机制，不强行拟合。

Layer 3 acceptance:

- 联合估计器 SOC RMSE 不劣于当前 thermal observer。
- SOH proxy 估计方向正确、慢变量无明显振荡。
- 若联合估计收益不稳定，保留为研究分支，不进入主线。

## Assumptions

- 当前不执行 OKane2022 路线，只记录为后续计划。
- 当前主线继续使用已有 `Stage 13 synthetic thermal aging mismatch`。
- OKane2022 分支与 Chen2020 主线隔离，所有输出使用独立 `stage14/15/16` 目录。
- OKane2022 用于完整物理老化研究；Chen2020 仍作为当前 thermal LPV/SOC observer 主线。
