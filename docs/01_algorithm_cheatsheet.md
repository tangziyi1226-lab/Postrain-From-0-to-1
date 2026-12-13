# 后训练全路线算法全景速查表（SFT → DPO → PPO → GRPO/DAPO/GSPO/CISPO/OPD）

本仓库把当前主流与前沿的 **14 种后训练方法** 拆解为统一的五个正交旋钮，对应 `src/posttrain_compass/losses/` 中的纯 PyTorch 实现：

1. **数据来源（Rollout Policy）**：离线静态数据（Off-policy） vs 当前策略实时采样（On-policy $y \sim \pi_{\theta_{\text{old}}}$）
2. **优势/监督信号（Signal / Advantage $\hat{A}_{i,t}$）**：Token 交叉熵 / 隐式偏好 Margin / Critic GAE / 组内相对归一化 / Teacher 逐 Token 逆向 KL
3. **重要性采样粒度（IS Ratio）**：逐 Token 比率 $\rho_{i,t}$ vs **GSPO** 序列几何平均比率 $s_i(\theta)$
4. **截断与梯度传递（Clipping）**：对称截断 $[1-\epsilon, 1+\epsilon]$ vs **DAPO Clip-Higher** $[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$ vs **CISPO** `stop_grad` 截断权重
5. **长度归一化（Loss Reduction）**：序列均值 $\frac{1}{|y_i|}$ vs 全局有效 Token 均值 $\frac{1}{\sum |y_i|}$ vs **Dr.GRPO** 常数 $L_{\max}$

---

## 1. 监督、蒸馏与偏好对齐家族（Track 1 & Track 2）

| 方法 | 是否 On-Policy | 是否需 $\pi_{\text{ref}}$ / Teacher | 核心目标函数 / 机制 | 显存开销（以 8B 计） | 优势与典型痛点 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **SFT (Packed)** | 否 | 否 | $-\frac{1}{\sum m_{i,t}}\sum m_{i,t}\log \pi_\theta(y_{i,t}\mid x, y_{i,<t})$ | 1× 模型 | 冷启动最快；过度训练易背诵模板、损失泛化（“SFT memorizes”） |
| **RFT (Best-of-$N$)** | 半在线 | 否（需 Verifier） | 对同题采样 $G$ 条，筛正确轨迹做 SFT | 1× 模型 | 最稳健的零崩溃基线；只学正样本，不知道“错在哪” |
| **OPD (在线策略蒸馏)** | **是** | **需冻结 Teacher** | 学生自己采样 $y\sim\pi_{\theta_{\text{old}}}$，用 $\hat{A}_t = \log\pi_T(y_t)-\log\pi_{\theta_{\text{old}}}(y_t)$ 跑策略梯度 | 学生 + Teacher | **2025/2026 大热门**：无暴露偏差 + 稠密逐 Token 信号，算力约为 RLVR 的 1/10 |
| **DPO** | 否 / 迭代在线 | 需 $\pi_{\text{ref}}$ | $-\log\sigma\big(\beta\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\big)$ | 2× 模型 | 实现极简；离线易出现 **Likelihood Displacement**（正负样本概率同降） |
| **IPO** | 否 / 迭代在线 | 需 $\pi_{\text{ref}}$ | $\big(\Delta\log\frac{\pi_\theta}{\pi_{\text{ref}}} - \frac{1}{2\beta}\big)^2$ | 2× 模型 | 防止确定性偏好下 DPO 过拟合导致 KL 爆炸 |
| **SimPO** | 否 / 迭代在线 | **无需 $\pi_{\text{ref}}$** | $-\log\sigma\big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l) - \gamma\big)$ | **1× 模型** | 省一半前向显存，与推理长度归一化天然对齐；对 $\beta,\gamma$ 较敏感 |
| **ORPO** | 否 | **无需 $\pi_{\text{ref}}$** | $\mathcal{L}_{\text{SFT}}(y_w) - \lambda\log\sigma(\log\frac{\text{odds}(y_w)}{\text{odds}(y_l)})$ | **1× 模型** | 单阶段合并 SFT+偏好对齐；数学推理上限弱于多阶段 RL |

---

## 2. 在线强化学习与前沿 RLVR 家族（Track 3 & Track 4）

记组采样数为 $G$，逐 Token 重要性比率 $\rho_{i,t}(\theta)=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})}$。

| 算法 | Critic $V_\phi$ | 优势函数 $\hat{A}$ | 比率与截断方式 | 长度归约方式 | 解决了什么核心问题？ |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **PPO** | **需要** | $\text{GAE}(\gamma,\lambda)$ | Token $\rho_{i,t}$，对称 $[1-\epsilon, 1+\epsilon]$ | `token_mean` | 细粒度信用分配上限高；但 4 模型显存重、Critic 预热难 |
| **RLOO** | 否 | $\frac{G}{G-1}(r_i - \bar{r}_g)$ | Token $\rho_{i,t}$，对称截断 | `seq_mean` | 无偏 Leave-One-Out 基线，方差低于朴素 REINFORCE |
| **REINFORCE++** | 否 | 逐 Token 扣 KL 后全局 Batch 白化 | Token $\rho_{i,t}$，对称截断 | `token_mean` | 无需组采样（$G=1$ 也能跑），稳定性逼近 PPO |
| **GRPO** | 否 | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | Token $\rho_{i,t}$，对称 $[0.8, 1.2]$ + k3 KL | `seq_mean` ($\frac{1}{|y_i|}$) | DeepSeek-R1 基石；但存在**错误回答变长稀释惩罚**与**后期熵坍缩** |
| **Dr.GRPO** | 否 | $r_i - \mu_g$（**去掉 $\sigma_g$**） | Token $\rho_{i,t}$，对称 $[0.8, 1.2]$，去 KL | `constant_max_len` ($\frac{1}{L_{\max}}$) | 根治原版 GRPO 长度膨胀（Length Bloat）与题目难度权重偏置 |
| **DAPO** | 否 | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ + **动态过滤全对/全错组** | **Clip-Higher** $[0.80, 1.28]$，去 KL | `token_mean` ($\frac{1}{\sum |y_i|}$) | 上调 $\epsilon_{\text{high}}$ 允许低概率反思词抬头，**防止熵坍缩**，长思维链标杆 |
| **GSPO** *(Qwen)* | 否 | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | **序列几何均值** $s_i = (\prod_t \rho_{i,t})^{\frac{1}{|y_i|}}$ | `seq_mean` | 消除长 CoT 与 **MoE 路由抖动**带来的单 Token 比率爆炸 |
| **CISPO** *(MiniMax)* | 否 | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | $-\text{sg}(\text{clip}(\rho_{i,t})) \hat{A}_{i,t} \log\pi_\theta(y_{i,t})$ | `token_mean` | PPO/GRPO 截断后梯度直接清零；CISPO **保留截断处关键分叉词梯度** |
