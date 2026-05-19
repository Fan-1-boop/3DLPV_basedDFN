# 阶段 3 前置笔记：P2D 模型到传递函数的推导

## 1. 阅读范围与目标

本文只整理 Lee, Chemistruck, Plett 的论文 `One-dimensional physics-based reduced-order model of lithium-ion dynamics.pdf` 中第 2 节的内容：从 P2D/porous-electrode 模型出发，经过线性化和 Laplace 变换得到连续时间传递函数。后续 DRA、Ho-Kalman、离散状态空间实现和降阶算法不在本文展开。

这份笔记的目标是为项目阶段 3 做准备：在 SOC 工作点 `[0.1, 0.3, 0.5, 0.7, 0.9]` 附近，从高保真 DFN/P2D 模型得到可用于 Loewner 降阶的频域传递函数。

## 2. P2D 起点方程

论文从标准 Doyle-Fuller-Newman/P2D 模型出发。空间坐标 `x` 沿电芯厚度方向，负极、隔膜、正极依次排列；在电极内部还定义归一化坐标 `z`，负极中 `z = x/L_n`，正极中 `z = (L - x)/L_p`。颗粒径向坐标为 `r`。

主要变量：

- `j(x,t)`：界面反应通量。
- `c_s(r,x,t)`：固相颗粒内锂浓度，表面浓度记为 `c_s,e(x,t) = c_s(R_s,x,t)`。
- `c_e(x,t)`：电解液锂浓度。
- `phi_s(x,t)`：固相电势。
- `phi_e(x,t)`：液相电势。
- `eta(x,t)`：局部过电势。
- `I_app(t)`：外部电流输入。

P2D 模型的五类核心关系如下：

1. 固相球形扩散：
   `partial c_s / partial t = D_s / r^2 * partial/partial r (r^2 partial c_s / partial r)`。
   边界条件为颗粒中心无通量、颗粒表面通量由 `j` 驱动。

2. 电解液浓度守恒：
   `epsilon_e partial c_e / partial t = partial/partial x (D_e^eff partial c_e / partial x) + (1 - t_+^0) a_s j`。
   电芯两端为零浓度通量边界，电极/隔膜交界处要求浓度和扩散通量连续。

3. 固相电荷守恒：
   `partial/partial x (sigma^eff partial phi_s / partial x) - a_s F j = 0`。
   电流集流体边界由 `I_app/A` 给定。

4. 液相电荷守恒：
   `phi_e` 同时受反应通量和 `ln(c_e)` 梯度项影响。论文后续把液相电势拆成由欧姆/反应通量驱动的线性部分，以及由电解液浓度比值产生的浓差项。

5. Butler-Volmer 反应动力学与过电势定义：
   `j` 由 `c_e`、`c_s,e`、`eta` 通过 Butler-Volmer 方程耦合；`eta = phi_s - phi_e - U_ocp(c_s,e) - F R_film j`。

## 3. 两个核心假设

论文第 2.2 节沿用 Smith-Rahn-Wang 控制导向模型的两条关键假设，并加入膜阻 `R_film`：

1. **局部线性化**  
   在工作点 `p* = {c_s,e = c_s,0, c_e = c_e,0, phi_s-e = U_ocp(c_s,0), j = 0}` 附近，将非线性 Butler-Volmer、OCP 和相关系数线性化。这里 `phi_s-e = phi_s - phi_e`。

2. **推导反应通量时暂时解耦电解液浓度影响**  
   求 `j/I_app`、`eta/I_app`、`c_s,e/I_app` 等强耦合变量时，忽略液相电势方程中由 `c_e` 变化引入的项，相当于先令液相电势对电解液浓度变化不敏感。随后再单独推导 `c_e/I_app` 和液相电势的浓差项。

这两个假设是推导闭式传递函数的关键，也是方法误差的主要来源。

## 4. 推导主线

### 4.1 线性化 Butler-Volmer

论文先把 Butler-Volmer 方程在 `p*` 附近做一阶展开。定义去偏置量：

- `tilde(phi_s-e) = phi_s-e - U_ocp(c_s,0)`
- `tilde(c_s,e) = c_s,e - c_s,0`

线性化后得到三者关系：

```text
tilde(phi_s-e) = F R_tot j + U_ocp'(c_s,0) tilde(c_s,e)
R_tot = R_ct + R_film
R_ct = RT / (j_0 F^2)
```

其中 `j_0` 是工作点交换电流密度相关项。这个式子把反应动力学中的非线性指数关系转成了局部电阻 `R_ct` 和膜阻 `R_film` 的线性组合。后续所有强耦合传递函数都从这个式子出发。

### 4.2 固相球形扩散到表面浓度传递函数

固相扩散只沿颗粒径向 `r` 发生，`z` 只表示颗粒位于电极中的哪个位置。因此，对于每个 `z`，颗粒扩散问题具有相同形式。论文引用 Jacobsen-West 型球形扩散结果，得到表面浓度相对反应通量的 Laplace 域关系：

```text
tilde(C_s,e)(s) / J(s) = spherical_diffusion_tf(s)
```

该传递函数包含 `tanh(beta)`，其中 `beta = R_s sqrt(s / D_s)`，因此是超越传递函数，不是有限阶有理函数。物理含义是：颗粒表面浓度不是瞬时跟随 `j`，而是带有固相扩散记忆。

### 4.3 固液相电势差与反应通量

论文把固相电势方程和液相电势方程在单个电极内写成归一化 `z` 坐标形式。忽略液相浓度项后，两式相减得到关于固液相电势差 `phi_s-e` 的二阶空间方程：

```text
d^2 tilde(Phi_s-e)(z,s) / dz^2 - nu(s)^2 tilde(Phi_s-e)(z,s) = 0
```

其中 `nu(s)` 把固相有效电导、液相有效电导、比表面积、`R_tot`、OCP 斜率和球形扩散传递函数合在一起。边界条件来自集流体电流和电极/隔膜界面的零固相电流条件。

解这个二阶常微分方程后得到：

- `tilde(Phi_s-e)(z,s) / I_app(s)`：固液相电势差传递函数。
- `J(z,s) / I_app(s)`：反应通量传递函数。

论文给出的 `J/I_app` 形式可以理解为：双曲函数 `cosh/sinh` 描述沿电极厚度方向的空间分布，`nu(s)` 描述电化学动力学、固相扩散和电导共同形成的频率依赖。正极结果可通过符号调整并替换正极参数得到。

### 4.4 过电势与固相表面浓度

由过电势定义：

```text
eta = phi_s - phi_e - U_ocp(c_s,e) - F R_film j
```

结合线性化 Butler-Volmer 关系，可得线性扰动下：

```text
Eta(z,s) / I_app(s) = F R_ct * J(z,s) / I_app(s)
```

固相表面浓度传递函数则由球形扩散传递函数和反应通量传递函数相乘得到：

```text
tilde(C_s,e)(z,s) / I_app(s)
  = [tilde(C_s,e)(s) / J(s)] * [J(z,s) / I_app(s)]
```

这两个输出都保留空间位置 `z`，因此后续可以在电极内不同位置取样。

### 4.5 固相电势

固相电势由固相电荷守恒式积分得到。论文先写出 `d Phi_s / dz` 与 `I_app`、`J(z,s)` 的关系，再对 `z` 积分，并定义去偏置固相电势：

```text
tilde(phi_s)(z,t) = phi_s(z,t) - phi_s(collector,t)
```

这样可以得到 `tilde(Phi_s)(z,s) / I_app(s)`。负极以负集流体为参考，正极以正极集流体为参考，正极传递函数同样通过符号调整和参数替换得到。

### 4.6 液相电势

液相电势推导更复杂，因为液相电荷守恒中存在电解液浓度梯度项。论文将去偏置液相电势拆为两部分：

```text
tilde(phi_e)(x,t) = [tilde(phi_e)(x,t)]_1 + [tilde(phi_e)(x,t)]_2
```

- `[tilde(phi_e)]_1`：由电流和反应通量积分得到，论文分别给出负极、隔膜、正极三个区域的传递函数。
- `[tilde(phi_e)]_2`：由浓差项给出，形式与 `ln(c_e(x,t) / c_e(0,t))` 有关，因此依赖下一步的 `c_e` 计算。

所以阶段 3 如果要得到液相电势，不能只算 `j/I_app`；还必须计算电解液浓度响应。

### 4.7 电解液浓度

论文相对 Smith-Rahn-Wang 方法的重要扩展，是给出 `c_e(x,t)` 的解析传递函数推导。做法是对电解液浓度 PDE 建立分区特征函数展开。

1. 写出包含三段材料参数的电解液浓度方程：

```text
epsilon_e(x) partial c_e / partial t
  = partial/partial x (D_e^eff(x) partial c_e / partial x)
    + (1 - t_+^0) a_s j(x,t)
```

2. 构造齐次特征值问题：

```text
d/dx(D_e^eff(x) dPsi_k/dx) + lambda_k epsilon_e(x) Psi_k = 0
```

边界条件为电芯两端零通量；负极/隔膜、隔膜/正极界面处要求 `Psi_k` 与 `D_e^eff dPsi_k/dx` 连续。因为 `D_e^eff` 与 `epsilon_e` 在三段区域不同，特征函数在每段中是不同系数的 `sin/cos` 组合。

3. 用这些特征函数展开：

```text
c_e(x,t) = sum_k c_e,k*(t) Psi_k(x)
```

特征函数按权重 `epsilon_e(x)` 正交。把非齐次 PDE 投影到第 `k` 个特征函数后，得到广义 Fourier 系数的一阶系统：

```text
d c_e,k*(t) / dt = -lambda_k c_e,k*(t) + j_k*(t)
```

4. 因为 `j(x,t)/I_app(t)` 已经在 4.3 中得到，所以可对负极和正极源项分别积分，得到 `j_k*(s)/I_app(s)`。于是：

```text
C_e,k*(s) / I_app(s)
  = 1 / (s + lambda_k) * [J_neg,k*(s)/I_app(s) + J_pos,k*(s)/I_app(s)]
```

5. 最终：

```text
C_e(x,s) / I_app(s)
  = sum_k [C_e,k*(s) / I_app(s)] Psi_k(x)
```

其中 `k=0` 项对应平衡浓度。论文将平衡项移除，得到去偏置的 `tilde(C_e)(x,s)/I_app(s)`。实际实现时必须选择截断阶数 `K`，这会引入截断误差。

## 5. 传递函数输出清单

阶段 3 需要优先复现或数值生成下列连续时间频域关系：

- `J(z,s) / I_app(s)`：反应通量。
- `Eta(z,s) / I_app(s)`：局部过电势。
- `tilde(C_s,e)(z,s) / I_app(s)`：固相表面浓度扰动。
- `tilde(Phi_s-e)(z,s) / I_app(s)`：固液相电势差扰动。
- `tilde(Phi_s)(z,s) / I_app(s)`：固相电势扰动。
- `[tilde(Phi_e)(x,s)]_1 / I_app(s)`：液相电势的线性欧姆/反应通量部分。
- `tilde(C_e)(x,s) / I_app(s)`：电解液浓度扰动。

如果阶段 3 直接面向端电压拟合，还需要把边界处的 `j`、`eta`、`phi_e`、`c_s,e`、`c_e` 组合成端电压输出。但该组合属于传递函数输出选择和验证问题，不改变上述推导主线。

## 6. 方法优点

1. **物理可解释性强**  
   每个输出都对应 P2D 内部物理变量，而不只是端电压。相比等效电路模型，后续可以监控固相表面浓度、液相浓度、过电势等内部安全相关量。

2. **避免直接求解颗粒径向伪维度**  
   固相颗粒扩散被球形扩散传递函数替代，不需要在时间域显式离散每个颗粒的 `r` 方向。这对嵌入式应用很有价值。

3. **天然适合频域降阶**  
   输出已经是 `H(s) = Y(s)/I_app(s)` 的形式，可以直接采样频率响应，再用 Loewner、Padé、vector fitting 等有理近似方法生成轻量模型。

4. **空间位置可选**  
   `z` 和 `x` 保留在传递函数表达中，因此可以按需要选择电极/隔膜位置作为输出，不必一次性保留完整空间网格。

5. **为 LPV/多工作点建模提供局部模型单元**  
   单个 SOC/温度工作点的线性传递函数可以作为后续 SOC 调度 LPV 模型的局部模型。

## 7. 方法缺点

1. **只在单个 SOC/温度工作点附近准确**  
   论文自己指出，该 ROM 在固定 SOC 和温度附近有效，离开线性化点后误差上升。Lee 等后续工作也明确说原方法在宽 SOC/温度范围内精度会退化，需要模型融合或调度。

2. **反应通量推导中弱化了电解液浓度耦合**  
   推导 `j/I_app` 时把 `c_e` 对液相电势的影响先解耦，降低了闭式推导难度，但高倍率、强浓差或低温条件下，这个近似会成为误差来源。

3. **等温和常参数假设限制宽工况应用**  
   温度会影响扩散系数、反应速率、液相电导和 OCP 等。只在等温固定参数下推导，难以覆盖低温快充、高倍率脉冲等场景。

4. **电解液浓度的特征函数展开需要截断**  
   `c_e` 传递函数依赖无穷特征函数级数。实际实现必须选 `K`，阶数不足时会损失高频或空间细节。

5. **超越传递函数不能直接部署**  
   `tanh`、`sinh`、`cosh` 和特征函数级数使传递函数不是有限阶有理函数。板端部署前必须再做有理近似或状态空间实现。

6. **参数映射成本较高**  
   论文公式中使用的 `sigma^eff`、`kappa^eff`、`D_e^eff`、`j_0`、`U_ocp'` 等都必须在 PyBaMM/Chen2020 工作点上精确提取或计算。单位、符号和电流方向一旦不一致，会直接污染传递函数。

7. **对复杂几何和非均匀电极适应性有限**  
   推导依赖 1D 厚度方向、分段常参数、理想边界条件和均匀颗粒假设。真实电芯的电流集流、厚电极、粒径分布和老化非均匀性可能不满足这些条件。

## 8. 改进方向

1. **多 SOC/温度工作点 + LPV/模型融合**  
   对 `[0.1, 0.3, 0.5, 0.7, 0.9]` 分别建立传递函数和降阶模型，再按 SOC 插值，是直接针对单点线性化缺陷的改进。Lee, Aldrich, Stetzel, Plett 的宽工况 ROM 工作使用 model blending 扩展 SOC/温度范围；Remmlinger 等低温充电 Part II 也使用面向板端的 LPV 模型做宽工况降阶。

2. **参数化 Loewner 替代“先各点降阶再插值”的粗插值**  
   Ionita 与 Antoulas 的参数化 Loewner 框架支持从参数化频域数据构造多变量有理模型。对本项目而言，可以把 `s` 和 SOC 同时作为插值变量，降低不同 SOC 点模型阶次、状态基不一致带来的 LPV 拼接问题。

3. **热耦合或温度调度**  
   即使阶段 3 先保持等温，也应保留温度作为后续调度参数。Corno 等控制导向电化学-热模型说明，化学物种和温度分布可以用计算效率较高的结构化方法耦合；低温充电文献也显示温度对安全边界和降阶模型有效域很关键。

4. **保留或补偿电解液耦合与 Butler-Volmer 非线性**  
   对高倍率或大扰动，可在传递函数局部线性模型外增加准线性修正。Li 等使用 predictor-corrector 和 quasi-linearization 处理电解液浓度和非均匀反应，说明在保持较低计算复杂度的同时可以改善 P2D 简化模型的非线性适应性。

5. **用 PyBaMM 高保真小信号仿真闭环校验**  
   对每个 SOC 工作点，使用阶段 1 的高保真 DFN 基准模型施加小幅正弦/多正弦电流扰动，验证解析或数值传递函数的幅相响应。若解析参数映射困难，可优先从 PyBaMM 线性化或小信号频响生成数据，再用 Loewner 降阶。

6. **自适应频率采样与误差驱动阶次选择**  
   传递函数在低频扩散区、中频反应区和高频欧姆区具有不同特征。阶段 3 不应使用均匀频率点一刀切，而应在误差较大的频段加密采样，并用高保真小信号响应作为验收基准。

## 9. 对本项目阶段 3 的落地建议

1. 先固定工作点参数提取规则：`U_ocp'`、`j_0`、`D_s`、`D_e^eff`、`kappa^eff`、`sigma^eff`、`a_s`、`epsilon_e`、几何长度和面积。
2. 明确电流符号：项目阶段 1 采用 PyBaMM 约定，正电流为放电，负电流为充电。传递函数输入必须沿用该约定。
3. 第一版可先生成端电压、边界 `c_s,e`、边界 `c_e`、边界 `eta` 的频率响应；空间内部变量可作为第二批输出。
4. 对 `c_e` 先把特征函数截断阶数 `K` 作为配置项，并做 `K` 敏感性分析。
5. 在每个 SOC 点输出元数据：SOC、温度、工作点电压、电流、参数集、几何参数、频率网格、传递函数输出变量、单位和符号约定。

## 10. 参考文献

- Lee, J. L., Chemistruck, A., Plett, G. L. (2012). *One-dimensional physics-based reduced-order model of lithium-ion dynamics*. Journal of Power Sources, 220, 430-448. DOI: [10.1016/j.jpowsour.2012.07.075](https://www.sciencedirect.com/science/article/pii/S0378775312012104). 本地 PDF：`One-dimensional physics-based reduced-order model of lithium-ion dynamics.pdf`。
- Doyle, M., Fuller, T. F., Newman, J. (1993). *Modeling of Galvanostatic Charge and Discharge of the Lithium/Polymer/Insertion Cell*. Journal of The Electrochemical Society, 140(6), 1526-1533. DOI: [10.1149/1.2221597](https://doi.org/10.1149/1.2221597)。
- Fuller, T. F., Doyle, M., Newman, J. (1994). *Simulation and Optimization of the Dual Lithium Ion Insertion Cell*. Journal of The Electrochemical Society, 141(1), 1-10. DOI: [10.1149/1.2054684](https://hero.epa.gov/reference/7749085/)。
- Smith, K. A., Rahn, C. D., Wang, C.-Y. (2007). *Control oriented 1D electrochemical model of lithium ion battery*. Energy Conversion and Management, 48(9), 2565-2578. DOI: [10.1016/j.enconman.2007.03.015](https://doi.org/10.1016/j.enconman.2007.03.015)。
- Lee, J. L., Aldrich, L. L., Stetzel, K. D., Plett, G. L. (2014). *Extended operating range for reduced-order model of lithium-ion cells*. Journal of Power Sources, 255, 85-100. DOI: [10.1016/j.jpowsour.2013.12.134](https://www.sciencedirect.com/science/article/abs/pii/S0378775314000081)。
- Remmlinger, J., Tippmann, S., Buchholz, M., Dietmayer, K. (2014). *Low-temperature charging of lithium-ion cells Part II: Model reduction and application*. Journal of Power Sources, 254, 268-276. DOI: [10.1016/j.jpowsour.2013.12.101](https://www.sciencedirect.com/science/article/pii/S0378775313020909)。
- Ionita, A. C., Antoulas, A. C. (2014). *Data-Driven Parametrized Model Reduction in the Loewner Framework*. SIAM Journal on Scientific Computing, 36(3), A984-A1007. DOI: [10.1137/130914619](https://epubs.siam.org/doi/10.1137/130914619)。
- Onesto, L., Marelli, S., Corno, M. (conference version). *Control-oriented Coupled Electrochemical Thermal Model for Li-Ion Batteries*. PDF: [Politecnico di Milano author page](https://corno.faculty.polimi.it/publications/Controloriented%20Coupled%20Electrochemical%20Thermal%20Model%20for%20LiIon%20Batteries.pdf)。
- Corno, M. (2021). *Efficient Control-Oriented Coupled Electrochemical Thermal Modeling of Li-Ion Cells*. IEEE Transactions on Industrial Electronics. Repository page: [RE.PUBLIC@POLIMI](https://re.public.polimi.it/handle/11311/1165800)。
- Li, X., Fan, G., Rizzoni, G., Canova, M., Zhu, C., Wei, G. (2016). *A simplified multi-particle model for lithium ion batteries via a predictor-corrector strategy and quasi-linearization*. Energy, 116(1), 154-169. DOI: [10.1016/j.energy.2016.09.099](https://www.sciencedirect.com/science/article/pii/S036054421631369X)。
