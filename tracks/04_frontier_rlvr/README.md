# 路线四：前沿可验证奖励强化学习路线（GRPO / Dr.GRPO / DAPO / GSPO / CISPO）

> **路线定位**：DeepSeek-R1 之后大模型推理能力跃迁的**主战场**。无需人工偏好标注与神经网络 RM，直接用确定性规则验证器（数学 `\boxed{}` 等价判定、算术 AST 求值、代码单元测试）驱动纯预训练或冷启动模型涌现自我反思（Aha Moment）、多步验算与回溯能力。

- **本路线脚本**：[`run.sh`](run.sh)
- **对应核心源码**：[`src/posttrain_compass/losses/rl_objectives.py`](../../src/posttrain_compass/losses/rl_objectives.py) | [`src/posttrain_compass/verifiers/rewards.py`](../../src/posttrain_compass/verifiers/rewards.py) | [`src/posttrain_compass/engine/minimal_fsdp_vllm_loop.py`](../../src/posttrain_compass/engine/minimal_fsdp_vllm_loop.py)

---

## 一、核心方法与逐行代码差异（Methods）

很多人跑通了开源框架脚本，却说不清 **Dr.GRPO、DAPO、GSPO、CISPO 到底分别改了原版 GRPO 的哪几行 Tensor 运算**。本仓库在 `RLObjectiveConfig` 中将它们精确拆解为四个正交维度：

记每道题采样 $G$ 条回答 $\{y_1, \dots, y_G\}$，结果奖励 $r_i \in \{0, 1\}$，逐 Token 重要性比率 $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$：

| 算法 | 1. 优势归一化 $\hat{A}_i$ | 2. 比率粒度与截断区间 | 3. 长度归约方式 | 4. KL 项 | 核心解决的「原版 GRPO 痛点」 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **GRPO** *(DeepSeek-R1)* | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | Token $\rho_{i,t}$，对称 $[0.80, 1.20]$ | `seq_mean`：先除每条长度 $\frac{1}{|y_i|}$ | `0.04 * k3` | 砍掉 Critic 省一半显存；但**答错越长负梯度越稀疏（废话膨胀）**且后期易**熵坍缩** |
| **Dr.GRPO** *(OAT-Zero)* | $r_i - \mu_g$（**去掉 $\sigma_g$**） | Token $\rho_{i,t}$，对称 $[0.80, 1.20]$ | `constant_max_len`：除以常数 $\frac{1}{L_{\max}}$ | `0.0` | 根治**错误回答长度膨胀（Length Bloat）**与极简单/极难题因 $\sigma_g \to 0$ 导致的梯度放大偏置 |
| **DAPO** *(ByteDance)* | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ + **动态过滤全对/全错组** | **Clip-Higher** 非对称 $[0.80, 1.28]$ | `token_mean`：按 Batch 总有效 Token 除 $\frac{1}{\sum |y_i|}$ | `0.0` | 上调 $\epsilon_{\text{high}}=0.28$ 给低概率反思词（`"Wait,"`）松绑，**彻底抑制熵坍缩**；配合 Soft Overlong 惩罚稳训 16K+ 长思维链 |
| **GSPO** *(Qwen3)* | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | **序列几何平均比率** $s_i = \exp\big(\frac{1}{|y_i|}\sum_t \log \rho_{i,t}\big)$ | `seq_mean`（截断阈值为 `3e-4 ~ 4e-4`） | `0.0` | **MoE 模型后训练救星**：消除 MoE 专家路由切换引发的单 Token $\rho_{i,t}$ 尖峰爆炸，重要性比率与序列级奖励粒度严格对齐 |
| **CISPO** *(MiniMax-M1)* | $\frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ | $-\text{sg}\big(\text{clip}(\rho_{i,t}, 0.8, 1.28)\big) \hat{A}_{i,t} \log\pi_\theta(y_{i,t})$ | `token_mean` | `0.0` | PPO/DAPO 在 $\rho_{i,t} > 1+\epsilon_{\text{high}}$ 时因 `min()` 截平导致**梯度直接清零**；CISPO 用 `detach()` 截断权重乘 $\log\pi_\theta$，**持续保留关键推理分叉词的正向梯度** |

> **单元测试验证**：可运行 `pytest tests/test_losses_and_advantages.py -k cispo` 直观验证在相同超界比率下，DAPO 梯度精确为 `0`，而 CISPO 依然保有严格非零的策略提升梯度。

---

## 二、实操指南（Hands-on Practice）

### 2.1 分阶段硬件与数据集路线（先小后大，绝不盲跑大模型）
1. **30 分钟冒烟关（单机 8×H100 + `Qwen3-1.7B-Base` + `Countdown`）**：
   - 使用 `Jiayi-Pan/Countdown-Tasks-3to4` 与 `verify_countdown` 验证器；
   - 如果 150 步内看不到格式合规率破 `95%`、奖励曲线抬头以及回答中自发涌现 `"Wait, let's try another combination"`，说明学习率或采样温度有 Bug，切勿直接上 8B/30B。
2. **主力控制变量横评关（单机 8×H100 训推分离 + `Qwen3-8B-Base` + `DAPO-Math-17k`）**：
   - GPUs `0..3` 运行 PyTorch FSDP2 Learner，GPUs `4..7` 运行 vLLM 高吞吐采样引擎，每步广播权重同步。
3. **多机长思维链与 MoE 扩展关（4 机 32×A100 + `Qwen3-30B-A3B-Base`）**：
   - 使用 `CLUSTER=32xa100` 通过 `Ray + verl` 开启 `TP=4` Rollout 与 16K 上下文，正面对比 MoE 上 `gspo` 与 `grpo` 的路由稳定性。

### 2.2 一键脚本运行方式

```bash
# 1. 本地验证数学/Countdown 规则验证器与五大 RLVR 目标函数前反向计算
bash tracks/04_frontier_rlvr/run.sh dapo --smoke

# 2. 预检单机 8×H100 上的五大算法启动配置
for algo in grpo dr_grpo dapo gspo cispo; do
  bash tracks/04_frontier_rlvr/run.sh "${algo}" --dry-run
done

# 3. 预检 4 机 32×A100 上 Qwen3-30B-A3B-Base (MoE) 的 GSPO 启动方案
CLUSTER=32xa100 ALGO=gspo bash tracks/04_frontier_rlvr/run.sh gspo --dry-run

# 4. 在 8×H100 上正式启动 DAPO 训练
MODEL=Qwen/Qwen3-8B-Base MAX_LEN=8192 GROUP_SIZE=8 \
  bash tracks/04_frontier_rlvr/run.sh dapo --launch
```

### 2.3 关键超参数与防崩清单

| 参数项 | 8B Dense (`8×H100`) | 30B-A3B MoE (`32×A100`) | 实战经验说明 |
| :--- | :---: | :---: | :--- |
| `Actor LR` | `1e-6` | `1e-6` | RLVR 学习率超过 `3e-6` 极易在 100 步后崩溃 |
| `Rollout Temperature` | `1.0`（训练）/ `0.6`（评测） | `1.0`（训练）/ `0.6`（评测） | 训练采样温度太低会导致组内 $G$ 条轨迹高度雷同，方差归零 |
| `Group Size (G)` | `8 ~ 16` | `16` | 配合 DAPO `filter_dynamic_sampling_groups` 剔除全 `0` 和全 `1` 组 |
| `Clip Bounds` | DAPO/CISPO: `[0.80, 1.28]` | GSPO: `[1-3e-4, 1+4e-4]` | **注意 GSPO 是序列几何均值尺度，截断阈值在 $10^{-4}$ 量级** |
| `Overlong Shaping` | `max=8192, buffer=1024` | `max=16384, buffer=4096` | 用 `soft_overlong_penalty` 柔性扣分，避免截断未完正确思路引入噪声 |

---

## 三、实验结果与核心现象对比（Results）

### 3.1 五大 RLVR 算法核心行为对照（锁死同一 Base 基座）

| 算法 | 平均推理长度演化 | 策略熵 (`approx_token_entropy`) | `MATH-500` / `AIME24` Pass@1 | MoE (`Qwen3-30B-A3B`) 稳定性 |
| :--- | :--- | :--- | :--- | :--- |
| **GRPO** | 答错样本明显变长（稀释负梯度） | 150～200 步后快速下降（易早熟收敛） | 显著高于 Base/SFT，但后期遇瓶颈 | Off-policy 多步更新时易梯度尖峰崩溃 |
| **Dr.GRPO** | **长度最克制、单位 Token 信息密度高** | 平稳下降 | 与 GRPO 持平或略优，省约 20%～30% 推理 Token | 中等（仍为 Token 比率） |
| **DAPO** | 随难题复杂度自然增长（健康反思变长） | **长期维持健康平台期（不坍缩）** | **Dense 模型综合表现第一梯队** | 中等偏稳 |
| **GSPO** | 平稳可控 | 稳定 | 长 CoT 上与 DAPO 同处第一梯队 | **极度稳定（序列级比率免疫专家抖动）** |
| **CISPO** | 反思分叉词涌现最快 | 较高 | **收敛步数最快**，长序列探索极强 | 稳定 |

### 3.2 `Pass@1` vs `Pass@16/32` 诊断：真学到新能力还是分布锐化？
使用 `eval/run_eval.py` 对任意 RLVR Checkpoint 同时评测 `k ∈ {1, 8, 16}`：
```bash
python3 eval/run_eval.py \
  --rollout-jsonl outputs/04_dapo_math500_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 05_dapo \
  --base-model Qwen/Qwen3-8B-Base \
  --algo "DAPO"
```
- **关键结论**：纯稀疏奖励 RLVR 会大幅拉升 `Pass@1`（将预训练潜在的正确路径概率集中放大），但若训练中策略熵过早坍缩，`Pass@16/32` 可能停滞甚至低于 Base；开启 **DAPO Clip-Higher / CISPO** 或结合 **路线五（On-Policy Distillation）**，才能同时推高 `Pass@1` 与 `Pass@16` 上限。
