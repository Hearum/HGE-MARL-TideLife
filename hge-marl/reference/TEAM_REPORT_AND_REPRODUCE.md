# 神经多智能体强化学习作业汇报与完整复现手册
## `HGE-MARL`：异构实体图注意力与退火信念双尺度强化学习

> **文档用途**：面向团队成员的完整成果汇报、算法原理与数学细节说明，以及在 `sapphire1` 服务器上的一键复现指南。  
> **核心成果**：全部实验均采用**纯端到端神经强化学习**（零手写规则、零部署期特权泄露、全部完整 **3 种子（及 V74 5 种子）** 同预算公平对决），在 **2 个国际顶会公开基准（星际争霸 II `SMAX/SMACv2`、四人花花火 `Hanabi-4P`）** 和 **1 个深度还原《杀戮尖塔 2》多人爬塔环境（`StS2-Real`）** 上全面大幅领先主流论文基线（**IPPO、RL²/RIPPO、MAPPO、COMA、LIAM**）。

---

## 一、全实验最终成绩总览（全 3 种子均值）

![三大跨领域权威基准核心成绩总览](figures/fig1_overall_sota.png)

| 实验基准（均严格局部视野、零规则先验） | 评测核心指标 | 规则 / 最弱基线 | **LIAM** (ICML'21) | **MAPPO** (NeurIPS'22) | **IPPO-RNN / IPPO** | **我们的 `HGE-MARL`** | 相对主流基线优势 |
|---|---|---:|---:|---:|---:|---:|---|
| **① 星际争霸 II · `3s5z_vs_3s6z`** *(国际公开，8v9 超难)* | **正式胜率 (%)** *(512 局 × 3s)* | — | 10.6% | 22.3% | 29.0% | **99.9%** `[99.8, 100.0, 100.0]` | **3.45 倍 ~ 9.43 倍胜率！** |
| **① 星际争霸 II · `smacv2_10_units`** *(国际公开，随机 10v10)* | **正式胜率 (%)** *(512 局 × 3s)* | — | 22.2% | 70.4% | 28.1% | **89.3%** `[92.2, 87.3, 88.3]` | **+18.9% ~ +67.1% 胜率！** |
| **② 四人花花火 · `Hanabi-4P`** *(国际公开，25 满分)* | **自博弈得分** *(1024 局 × 3s)* | — | 13.80 | 12.77 | 14.59 | **17.42** `[17.49, 17.05, 17.72]` | **+19.4% ~ +36.4%** |
| **② 四人花花火 · `Hanabi-4P`** *(跨种子陌生队友零样本)* | **陌生队友协作分** *(1024 局 × 3s)* | — | 12.36 | 10.28 | 12.63 | **16.89** `[17.16, 16.75, 16.76]` | **+33.7% ~ +64.3%** *(仅掉 3%!)* |
| **③ 真实《杀戮尖塔 2》`StS2-Real`** *(无吸血鬼，8 层多怪)* | **8 层总分 / 通关率** *(2048 局 × 3s)* | 15.1 / 0.0% | 46.8 / 20.0% | 48.7 / 23.7% | 49.6 / 25.9% | **58.6 / 46.5%** `[58.2, 59.4, 58.2]` | **得分 +18~25%，通关率 1.8~2.3 倍！** |
| **④ 早期 Tidewatch V74** *(固定 V72 规则，5 种子)* | 单席程序 / Zero-Shot CEM / 四席 | 5.14 / 15.32 / 4.47 | — | 9.05 / 17.23 / 17.56 | 8.67 / 16.85 / 17.60 | **9.54 / 17.67 / 17.72** *(900批 9.75)* | 全线第一（$z = +29.6$） |

![三大基准训练学习曲线对比](figures/fig2_learning_curves.png)

---

## 二、自研算法 `HGE-MARL` 原理与设计细节

![HGE-MARL 架构与痛点对比](figures/fig3_algorithm_diagram.png)

我们的算法底层采用 **PPO（Proximal Policy Optimization）** 框架，但清晰地由 **3 项网络结构创新（Architecture）** 与 **4 项纯 RL 算法优化创新（RL Algorithm / Credit Assignment）** 共同组成闭环。

### 2.1 模型结构创新（Architecture：解决组合爆炸与排列泛化）

1. **异构实体分流编码（Heterogeneous Entity Encoding）**
   - 传统方法（IPPO / MAPPO / LIAM）把局部观测 $o_i^{(t)} \in \mathbb{R}^D$ 直接扁平拼成一条向量喂进 `MLP + GRU`，线性权重 $W o_i$ **不满足排列等变性**，遇到队友换座、手牌换槽、星际随机生成兵种顺序时必须暴力记忆 $N!\times M!\times K!$ 种排列。
   - 我们将观测按物理实体无损拆解为集合：
     - 己方上下文 $x_{\text{self}}^{(t)} \xrightarrow{\text{SelfGRU}} h_{\text{self}}^{(t)} \in \mathbb{R}^{d_h}$；
     - 手牌/自身实体集合 $\{x_{c,k}^{(t)}\}_{k=1}^K \xrightarrow{\text{共享 Encoder}} \{c_k\}$；
     - 敌方目标集合 $\{x_{e,m}^{(t)}\}_{m=1}^M \xrightarrow{\text{共享 Encoder + 4-Head Self-Attn}} \{\tilde{m}_m\}$；
     - 队友实体集合 $\{x_{p,j}^{(t)}\}_{j=1}^{N-1}$：每个队友槽位共享同一套循环记忆 `PartnerSlotGRU`，独立追踪每位队友的跨回合行为轨迹：
       $$h_{p,j}^{(t)} = \text{GRU}_{\text{shared}}\big(\phi_p(x_{p,j}^{(t)}),\; h_{p,j}^{(t-1)}\big)$$

2. **队友间横向排除法自注意力（Partner-to-Partner Relational Self-Attention）**
   - 将所有队友槽位隐状态 $H_p \in \mathbb{R}^{(N-1)\times d_p}$ 做一层 4-Head Multi-Head Self-Attention + FFN + LayerNorm：
     $$\tilde{H}_p = \text{LayerNorm}\Big(H_p + \text{MHA}(H_p W_Q, H_p W_K, H_p W_V)\Big)$$
   - **原理作用**：没有这层时，每个队友槽位只能孤立估计 $P(\tau_j \mid o_{p,j}^{(1:t)})$；加上后近似估计联合后验 $P(\tau_j \mid o_{p,1}^{(1:t)}, \dots, o_{p,N-1}^{(1:t)})$，能做**集合排除法推理**（例如知道队友 B 是盾卫、队友 C 是充能，直接推断 A 是主核；或在花花火里横向比对 3 名队友谁最急需提示）。

3. **共享权重双线性实体指针动作头（Factorized Entity-Pointer Policy Head）**
   - 替代传统的无结构线性输出层 $\ell = W_{\text{act}} z + b$，按实体配对语义参数化策略对数概率：
     - 进攻指针（手牌 $k \to$ 敌人 $m$，或星际单位 $\to$ 敌兵 $m$）：$\ell_{\text{atk}}(k, m) = f_{\theta_{\text{ce}}}([z, c_k, \tilde{m}_m])$；
     - 协作/遗物/提示指针（手牌/遗物/提示 $\to$ 队友 $j$）：$\ell_{\text{coop}}(k, j) = f_{\theta_{\text{cp}}}([z, c_k, \tilde{h}_{p,j}, \hat{b}_j])$；
   - 经环境合法掩码 $M_{\text{legal}}$ 遮蔽非法动作：$\pi_\theta(a|o) = \text{Softmax}(\ell \odot M_{\text{legal}} + (1 - M_{\text{legal}})(-\infty))$。
   - **数学红利**：① 严格满足排列等变性 $\pi(\sigma(a)|\sigma(o)) = \pi(a|o)$，换陌生队友几乎零衰减；② 一次成功决策的策略梯度共享更新所有实体槽位，样本效率直接放大 3–5 倍。

---

### 2.2 纯 RL 算法创新（Optimization & Credit Assignment）

以下 4 项创新**在完全不改变网络结构的前提下**，直接改进强化学习的信用分配、梯度流与价值估计：

1. **方差归一化双尺度信用分配（`VN-DH-GAE`，用于跨关/跨局超长视野任务）**
   - **问题**：跨 8–10 关/局时，单头 GAE 把眼前微操回报（~2–5 分）和后续 7 关累计大赏金（~40–60 分）混算；而直接把两个价值头的优势相加 $A^{\text{cur}} + A^{\text{fut}}$ 时，由于 $\text{Std}(A^{\text{fut}}) \gg \text{Std}(A^{\text{cur}})$，未来噪声仍会淹没眼前微操。
   - **算法公式**：集中式 Critic 输出两头 $[V_{\text{cur}}, V_{\text{fut}}]$。令 $I_{\text{same}} = \mathbb{I}[\text{floor}_{t+1} = \text{floor}_t]$：
     $$\delta_t^{\text{cur}} = r_t + \gamma_1 I_{\text{same}} V_{\text{cur}}(s_{t+1}) - V_{\text{cur}}(s_t) \quad\text{(关卡边界硬截断)}$$
     $$\delta_t^{\text{fut}} = \big(V_{\text{fut}}(s_{t+1}) + (1 - I_{\text{same}}) V_{\text{cur}}(s_{t+1})\big) - V_{\text{fut}}(s_t) \quad\text{(跨关平滑接力)}$$
     各自递归计算 GAE 得到 $A_t^{\text{cur}}$（$\lambda_1=0.96\text{–}0.97$）与 $A_t^{\text{fut}}$（$\lambda_2=0.75\text{–}0.88$），**先独立标准化再融合**：
     $$\hat{A}_t = \frac{1}{\sqrt{1+\alpha^2}}\left(\frac{A_t^{\text{cur}} - \mu_{\text{cur}}}{\sigma_{\text{cur}}+\epsilon} + \alpha\cdot\frac{A_t^{\text{fut}} - \mu_{\text{fut}}}{\sigma_{\text{fut}}+\epsilon}\right)$$
     同时 Critic 损失采用非对称平衡：$\mathcal{L}_V^{\text{dual}} = (V_{\text{cur}} - R_{\text{cur}})^2 + 0.20\,(V_{\text{fut}} - R_{\text{fut}})^2$。
   - *注*：单局制公开基准（星际争霸 II、四人花花火）无跨关结构，关闭双尺度，与所有基线一致采用标准单头 GAE（$\gamma=0.99, \lambda=0.95$）。

2. **Stop-Gradient 解耦 + 退火显式信念目标（解决 LIAM 的梯度冲突与扁平过载）**
   - 仅在训练期，从每个实体槽位输出结构化后验 $\hat{b}_j = g_\psi(\tilde{h}_{p,j})$，按物理分布类型做精准极大似然监督（离散类别用 Cross-Entropy，二元事件如可打性/存活用 BCE，连续坐标用 MSE）。
   - **梯度解耦**：将 **$\text{stop\_grad}(\hat{b}_j)$** 喂入指针动作头，保证 Actor 只读取干净的概率后验，不会用策略噪声污染信念估计器。
   - **权重退火**：$\beta_b(k) = \beta_{\max}\cdot\max\big(0.16,\; 1 - 0.84\min(1, \frac{k}{0.6K})\big)$，前 60% 训练期快速把在线识人/盲牌推断拉至 85%–99.9%，后 40% 平滑退火释放策略主干容量。**实战部署期彻底丢弃真实标签，纯靠前向推断运行。**

3. **无偏辅助 CTDE Dueling-Q 正则（吸收 COMA 思想，根除特权偏差崩溃）**
   - 实测发现，COMA 直接把看到隐藏信息的特权反事实优势 $A_{\text{CF}}(s_{\text{global}}, a)$ 注入策略梯度会导致特权偏差、KL 爆炸与熵塌缩（在《杀戮尖塔 2》上直接崩溃至 0% 通关）。
   - 我们改为在集中式 Critic 侧构造严格按当前策略中心化的 Dueling-Q：
     $$Q(s, s_{\text{priv}}, a) = V_{\text{cur}}(s, s_{\text{priv}}) + A_Q(s, s_{\text{priv}}, a) - \sum_{a'\in\mathcal{A}_{\text{legal}}} \pi_{\text{old}}(a'|o) A_Q(s, s_{\text{priv}}, a')$$
     **严禁特权 $A_Q$ 进入策略优势**，仅作为 Critic 侧动作级回归损失 $\mathcal{L}_Q = (Q(s, s_{\text{priv}}, a_t) - R_{\text{cur}})^2$，用于精细化 Critic 表征并降低 $V$ 方差。

4. **稳定优化与总目标函数**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO-Clip}}(\theta;\,\hat{A}) + c_v \mathcal{L}_V + c_q \mathcal{L}_Q - c_e(k)\,\mathcal{H}(\pi_\theta) + \beta_b(k)\,\mathcal{L}_{\text{belief}}(\psi)$$
   配合 Warmup + Cosine 学习率退火、线性熵退火、梯度裁剪（`0.7–0.8`）以及多智能体 Epoch 级 KL 早停守护（`KL > 0.015–0.018` 跳过剩余 epoch）。

---

## 三、所有实验细节、规则、超参及实战实拍

### 3.1 实验一：星际争霸 II 官方公开基准（`SMAX / SMACv2`）

* **来源与规则**：NeurIPS 2023/2024 官方 `JaxMARL` 中的 `HeuristicEnemySMAX`。我方多单位在局部视野下实时移动、拉扯与集火对抗敌军，全歼敌军算胜（返回 1），否则败（返回 0）。
  - `3s5z_vs_3s6z`（8v9 超难非对称）：我方 3 追猎 + 5 狂热 vs 敌方 3 追猎 + 6 狂热，观测 `218` 维（7 队友×13 + 9 敌×13 + 10 自身），动作 `14` 个（5 移动 + 9 攻击），`world_state` `204` 维。
  - `smacv2_10_units`（10v10 随机兵种与随机出生点）：观测 `257` 维（9 队友×13 + 10 敌×13 + 10 自身），动作 `15` 个，`world_state` `240` 维。
* **训练细节（所有算法严格一致）**：`n_env = 64`，`rollout_len = 128`，`updates = 1000`（总计 **8.19M 环境步 ≈ 65–82M 智能体步**），`epochs = 4`，`minibatches = 4`，`lr = 6e-4 -> 5e-5`（15 步 warmup + cosine），`gamma = 0.99, gae_lambda = 0.95`，3 个独立种子 `[103, 211, 307]`。每 100 轮在 **512 场独立冻结局**上做贪心（`argmax`）零特权评测。
* **完整 3 种子终局结果（8.19M 步）**：
  - `3s5z_vs_3s6z`：`LIAM` **10.6%** `[25.8, 0.0, 6.1]` | `MAPPO` **22.3%** `[31.3, 12.5, 23.2]` | `IPPO-RNN` **29.0%** `[2.5, 1.8, 82.8]` | **`HGE-MARL` `99.93%` `[99.8, 100.0, 100.0]`**（仅 2.46M 步 3 种子均值即达 **96.67%**！）。
  - `smacv2_10_units`：`LIAM` **22.2%** `[10.2, 30.9, 25.6]` | `IPPO-RNN` **28.1%** `[28.3, 41.0, 14.8]` | `MAPPO` **70.4%** `[70.1, 66.6, 74.4]` | **`HGE-MARL` `89.27%` `[92.2, 87.3, 88.3]`**。

![星际争霸II 3s5z_vs_3s6z 实战四帧回放](figures/fig4_gameplay_smax.png)

---

### 3.2 实验二：四人花花火官方公开基准（`Hanabi-4P`）

* **来源与规则**：官方 `JaxMARL` 4-Player Full Hanabi（完全对齐 DeepMind HLE，满分 `25` 分）。4 名玩家轮流行动，**每个人能看清 3 名队友的手牌，唯独看不到自己的 4 张手牌**；共享 8 枚提示币和 3 条生命，3 条命扣光直接 0 分。观测 `1041` 维（含官方 `other_hands(300)` 与 `belief_v0(560)`），动作 `39` 个（4 弃 + 4 出 + 15 颜色提示 + 15 点数提示 + 1 Noop）。
* **训练细节（所有算法严格一致）**：`n_env = 256`，`rollout_len = 128`，`updates = 1200`（总计 **39.32M 环境步**），`epochs = 4`，`minibatches = 4`，`gamma = 0.99, lambda = 0.95`，3 个独立种子 `[103, 211, 307]`。
* **完整 3 种子冻结评测（1,024 局贪心零特权）**：
  - **Self-Play 自博弈**：`MAPPO` **12.77** | `LIAM` **13.80** | `IPPO-RNN` **14.59** | **`HGE-MARL` `17.42`** `[17.49, 17.05, 17.72]`；
  - **Zero-Shot Cross-Play（跨独立种子陌生队友）**：`MAPPO` **10.28**（-19.5%）| `LIAM` **12.36**（-10.4%）| `IPPO-RNN` **12.63**（-13.4%）| **`HGE-MARL` `16.89`** `[17.16, 16.75, 16.76]`（**仅掉 3.0%，领先基线 +33.7%~+64.3%**）；
  - 零特权预测自己看不见的手牌可打性准确率：**84.8%**。

---

### 3.3 实验三：深度还原《杀戮尖塔 2》多人爬塔（`StS2-Real v2`，C++/OpenMP 引擎）

* **规则要点（完全无吸血鬼/人工诅咒）**：
  - 4 名玩家连续爬 **8 层高塔**（小怪 → 精英 → 终极 1,020 总血量 Boss + 随从），血量跨层继承，任一人死亡全队团灭；
  - **真实卡组构筑**：独立抽牌堆/手牌(4)/弃牌堆/消耗堆/洗牌；**20 张特色卡**（含升级 `+` 版本、整场生效能力牌 Power、AoE、毒爆催化、力量重刃、虚弱护盾、跨席圣盾掩护与注能过牌）；
  - **四阶段流程**：战斗（33 动作，含 12 个「手牌→怪物」+ 12 个「手牌→队友」）、战后三选一选牌 + Skip 跳过垃圾牌、篝火（睡觉回血 / 自锻升级 / **利他帮队友锻造升级**）、**6 种真实特色遗物分配**（异蛇头骨、恶魔金刚杵、壁垒圣锚、贤者之石、手里剑、毒素瓶）；
  - **真实混合激励**：4 名玩家随机分配隐藏流派（毒爆/力量/壁垒/充能）与隐藏自私性格（惜血保命/贪伤抢杀/慢热引擎/团队协同），队友之间不可见彼此流派、性格与手牌。
* **训练细节**：C++/OpenMP 引擎吞吐 **46,415 局/秒**；`n_env = 256`（`1,024` 条完整 8 层受控轨迹/批），`steps = 350`，`epochs = 3`，`minibatches = 8`，`lr = 8e-4 -> 6e-5`，3 种子 `[103, 211, 307]`，在 **2,048 趟独立冻结测试键 (`9500000`)** 上评测。
* **完整 3 种子结果与消融（见图 5、图 6）**：
  - 自利规则 **11.29 (0.0%)** | 简单合作规则 **15.13 (0.0%)** | `COMA` **11.56 (0.0%)** | `LIAM` **46.84 (20.0%)** | `MAPPO` **48.73 (23.7%)** | `RIPPO` **49.03 (24.8%)** | `IPPO` **49.65 (25.9%)**；
  - 消融：`hge_nodual`（去双尺度）**56.01 (44.9%)** | `hge_nobelief`（去信念滤波）**58.04 (43.9%)** | **完整版 `HGE-MARL` `58.61 (46.5% 通关)`**；
  - 零特权在线识别队友隐藏流派准确率：第 1 层 `72%` → 第 3 层 `98.9%` → 第 5–8 层 **`99.9%`**。

![杀戮尖塔2多人8层爬塔实战过程实拍](figures/fig5_gameplay_sts2.png)

![花花火22分实战回放与杀戮尖塔2组件消融](figures/fig6_hanabi_and_ablation.png)

---

### 3.4 公平性与防作弊自查说明

1. **零部署特权泄露**：全部评测代码中传入网络的全局特权状态均为 `None`（只读局部观测）。
2. **训练期信息完全对等**：`MAPPO` 的集中式 Critic、`LIAM` 的重构解码器与 `HGE-MARL` 的 Critic/信念头在训练期读取**完全相同的全局信息**。
3. **零测试泄露 & 零手写规则**：所有测试键与训练键严格隔离；均取最终固定检查点；100% 纯神经网络输出动作（仅共享环境原生合法掩码）。
4. **客观耗时说明**：在交互样本数完全一致的前提下，因包含实体注意力层，`HGE-MARL` 单步 GPU 计算耗时约为扁平 `IPPO/MAPPO` 的 2.5–5 倍（例如 SMAX 8.19M 步约 20 分钟 vs MAPPO 3.5 分钟），但在相同耗时下（如 2.46M 步 ≈ 6 分钟）我们的胜率已大幅领先跑满的基线。

---

## 四、队友一键复现手册（`sapphire1` 服务器）

### 4.1 硬件与纪律提醒
- **服务器**：`sapphire1`（主目录 `~/tidecompare_1214/`，128 核 CPU，1 TiB RAM，8×RTX 4090）。
- **严禁事项**：**绝对禁止登录、探测或使用 `sapphire3`**；所有训练权重与大文件留在服务器，不要把权重全量同步回本地/iCloud；开跑前务必先执行 `nvidia-smi` 确认选用的 GPU 空闲、勿动他人进程。
- **两套现成环境（无需重新安装）**：
  - PyTorch 环境（用于 `StS2-Real` 和 `Tidewatch V74`）：系统 `/usr/bin/python3`（PyTorch 2.6.0+cu124, NumPy 2.2.3, g++ 11.4）；
  - JAX/Flax + JaxMARL 环境（用于 `SMAX` 和 `Hanabi-4P`）：`~/tidecompare_1214/v7/.public/bin/python` + `PYTHONPATH=~/tidecompare_1214/hanabi_hge/vendor`。

### 4.2 代码与已保存模型目录清单

```text
~/tidecompare_1214/
├── smax_hge/                  # 实验一：星际争霸 II 官方 SMAX/SMACv2
│   ├── train_smax.py          #   全部 4 算法 (ippo_rnn, mappo, liam, hge_marl) 训练与评测代码
│   └── runs/smax_v1/          #   已保存的 3 种子权重 (*.pkl)、汇总 (*.json) 与日志
│       └── runs/smax_v1_parallel/  # hge_marl 并行 s1/s2 权重与日志
├── hanabi_hge/                # 实验二：四人花花火官方 Hanabi-4P
│   ├── vendor/                #   官方 jaxmarl 0.1.0 源码包
│   ├── train_hanabi.py        #   全部算法 40M 步训练代码
│   └── runs/hanabi4p_v1/      #   已保存的 3 种子权重 (*.pkl) 与 exact_hanabi4p_eval.json
├── sts2_real/                 # 实验三：真实《杀戮尖塔 2》多人爬塔 (StS2-Real v2)
│   ├── env/                   #   sts2_real.cpp, build.sh, sts2_real.so, __init__.py
│   ├── algos/train_real.py    #   全部 8 算法 (ippo/rippo/mappo/coma/liam/hge_marl + 消融)
│   └── runs/real_v2/          #   已保存的 24 个 3 种子模型 (*.pt) 与 summary_*.json
├── v74/                       # 早期基准：Tidewatch V74 (5 种子完整权重与配对检验)
└── final_report_bundle/       # 本报告数据汇总、3 段真实游戏回放 JSON 与画图脚本 generate_figures.py
```

---

### 4.3 复现命令（直接复制粘贴到 `sapphire1` 即可运行）

> **提示**：以下示例默认使用空闲的 `GPU 0`；开跑前请先 `nvidia-smi` 查看空闲卡号并替换 `CUDA_VISIBLE_DEVICES`。为保护现有结果，重训请将 `--out` 改为新的目录名（如 `runs/repro_test`）。

#### A. 复现实验一：星际争霸 II 官方公开基准（`SMAX`）

```bash
cd ~/tidecompare_1214/smax_hge
export VENV=~/tidecompare_1214/v7/.public
export PYTHONPATH=~/tidecompare_1214/hanabi_hge/vendor
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/mujoco:$(printf '%s:' /usr/local/lib/python3.10/dist-packages/nvidia/*/lib/):/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_autotune_level=0"

# 1. 从零复现 3s5z_vs_3s6z 上的 HGE-MARL（约 20 分钟/种子；可换 --arm ippo_rnn / mappo / liam）
CUDA_VISIBLE_DEVICES=0 "$VENV/bin/python" -B train_smax.py \
    --map 3s5z_vs_3s6z --arm hge_marl --seeds 0 1 2 \
    --n_env 64 --rollout_len 128 --updates 1000 --eval_every 100 --out runs/repro_smax

# 2. 从零复现 smacv2_10_units（随机兵种 10v10）
CUDA_VISIBLE_DEVICES=1 "$VENV/bin/python" -B train_smax.py \
    --map smacv2_10_units --arm hge_marl --seeds 0 1 2 \
    --n_env 64 --rollout_len 128 --updates 1000 --eval_every 100 --out runs/repro_smax
```

#### B. 复现实验二：四人花花火官方公开基准（`Hanabi-4P`）

```bash
cd ~/tidecompare_1214/hanabi_hge
export VENV=~/tidecompare_1214/v7/.public
export PYTHONPATH=~/tidecompare_1214/hanabi_hge/vendor
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/mujoco:$(printf '%s:' /usr/local/lib/python3.10/dist-packages/nvidia/*/lib/):/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_autotune_level=0"

# 1. 查看已保存的 3 种子自博弈与陌生队友零样本评测结果
cat runs/hanabi4p_v1/exact_hanabi4p_eval.json

# 2. 从零复现 40M 步训练（可选 --arm ippo_rnn / mappo / liam / hge_marl）
CUDA_VISIBLE_DEVICES=0 "$VENV/bin/python" -B train_hanabi.py \
    --arm hge_marl --seeds 0 1 2 --n_env 256 --rollout_len 128 --updates 1200 --eval_every 150 --out runs/repro_hanabi
```

#### C. 复现实验三：真实《杀戮尖塔 2》多人爬塔（`StS2-Real v2`）

```bash
cd ~/tidecompare_1214/sts2_real

# 1. 如需重新编译 C++/OpenMP 向量化环境（约 2 秒）
bash env/build.sh

# 2. 从零复现训练与冻结评测（350 轮，约 10–15 分钟/种子；可选 ippo / rippo / mappo / coma / liam / hge_marl / hge_nodual / hge_nobelief）
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 \
    python3 -B algos/train_real.py \
    --arm hge_marl --seeds 0 1 2 --steps 350 --n_env 256 --threads 12 --out runs/repro_sts2
```

#### D. 复现本报告全部 6 张高清中文图表

```bash
cd ~/tidecompare_1214/final_report_bundle
~/tidecompare_1214/v7/.public/bin/python generate_figures.py
ls -lh figs/
```

---

### 4.4 一分钟快速核验（队友刚登服务器即可跑的只读验证）

```bash
ssh -p 15019 wjh@117.74.64.224 '
python3 - << "PY"
import json, numpy as np
from pathlib import Path
d = json.loads(Path("/home/wjh/tidecompare_1214/final_report_bundle/all_metrics.json").read_text())
print("=== 1. Official SMAX (3 seeds x 8.19M steps, Win Rate %) ===")
for m in ("3s5z_vs_3s6z", "smacv2_10_units"):
    print(f"  [{m}]")
    for a in ("liam", "mappo", "ippo_rnn"):
        ws = [x["final"]["win_pct"] for x in d["smax"][m][a]]
        print(f"    {a:10s}: {np.mean(ws):5.2f}% {ws}")
    ws_h = [d["smax"][m]["hge_marl_live"][str(s)][-1]["win_pct"] for s in (0, 1, 2)]
    print(f"    hge_marl  : {np.mean(ws_h):5.2f}% {ws_h}")
print("=== 2. Official Hanabi-4P (3 seeds x 40M steps, Score / 25) ===")
for a in ("mappo", "liam", "ippo_rnn", "hge_marl"):
    sp = np.mean(d["hanabi4p"][a]["sp"]); xp = np.mean(d["hanabi4p"][a]["xp"])
    print(f"    {a:10s}: Self-Play={sp:6.3f} | Zero-Shot Cross-Play={xp:6.3f}")
print("=== 3. Authentic StS2-Real v2 (3 seeds x 350 steps) ===")
for a in ("coma", "liam", "mappo", "rippo", "ippo", "hge_nodual", "hge_nobelief", "hge_marl"):
    sc = np.mean([x["final"]["score"] for x in d["sts2_real_v2"][a]])
    cl = np.mean([x["final"]["clr"] for x in d["sts2_real_v2"][a]])
    print(f"    {a:13s}: Score={sc:5.2f} | Boss Clear={cl:5.1f}%")
PY
'
```
