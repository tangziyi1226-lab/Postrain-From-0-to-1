# 路线五：在线策略蒸馏路线（On-Policy Distillation, OPD & OPD+RLVR 混合训练）

> **路线定位**：2025–2026 后训练领域最具性价比的前沿范式（Qwen3 技术报告与 Thinking Machines Lab 核心推崇方案）——**让学生模型自己在线采样（On-Policy Rollout），再用冻结的强推理教师模型做逐 Token 稠密指导**，以约 **1/10 的 RLVR 算力** 突破离线蒸馏天花板并注入新推理知识。

- **本路线脚本**：[`run.sh`](run.sh)
- **对应核心源码**：[`src/posttrain_compass/losses/rl_objectives.py`](../../src/posttrain_compass/losses/rl_objectives.py)（`compute_opd_advantages`） | [`src/posttrain_compass/engine/minimal_fsdp_vllm_loop.py`](../../src/posttrain_compass/engine/minimal_fsdp_vllm_loop.py)

---

## 一、核心方法与原理（Methods）

### 1.1 为什么 Off-Policy SFT 蒸馏和纯 RLVR 都有短板？
后训练中存在著名的「信号密度 vs 分布匹配」二难困境：

| 训练范式 | 轨迹采样分布 | 监督信号粒度 | 核心痛点 |
| :--- | :---: | :---: | :--- |
| **Off-Policy CoT 蒸馏（路线一）** | 教师轨迹 $y \sim \pi_T$ | **稠密**（逐 Token 交叉熵） | **暴露偏差（Exposure Bias）**：学生推理时一旦自己走偏一步，就落入训练未见过的状态空间，连续出错崩溃 |
| **Sparse RLVR（路线四：GRPO/DAPO）** | **学生自采样** $y \sim \pi_\theta$ | **极度稀疏**（整条 8,000 Token 仅末尾 1 bit 对/错） | **信用分配效率低**：为了在几千个 Token 中试出正确路径，需要大组采样 $G=16$ 与上千卡时；且若小模型 Base 完全不会某类难题（全组得 0 分），RLVR 梯度恒为 0 |
| **On-Policy Distillation（OPD，本路线）** | **学生自采样** $y \sim \pi_\theta$ | **稠密**（每个位置给出教师与学生的对数概率差） | **两全其美**：既在学生自身真实访问的状态上纠偏（无暴露偏差），又在每一步精确指出「哪一个推理分叉词偏离了专家思路」 |

### 1.2 数学推导与策略梯度无缝统一（见 `compute_opd_advantages`）
在学生当前采样出的轨迹 $y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$ 上最小化逐位置逆向 KL 散度（Reverse KL / Mode-Seeking）：

$$\min_\theta \; \mathbb{E}_{y \sim \pi_{\theta_{\text{old}}}} \Big[ D_{\text{KL}}\big(\pi_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi_T(\cdot \mid x, y_{<t})\big) \Big]$$

将其转化为策略梯度形式后，等价于直接复用路线四的 PPO/CISPO 裁剪框架，只需将**第 $t$ 个 Token 的优势函数 $\hat{A}_{i,t}$ 替换为稠密的对数似然差**：

$$\hat{A}_{i,t}^{\text{OPD}} = \log \pi_T(y_{i,t} \mid x, y_{i,<t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})$$

- 当学生在某一步生成了教师高度认可的推导词（$\pi_T > \pi_{\theta_{\text{old}}}$），$\hat{A}_{i,t}^{\text{OPD}} > 0$，正向强化该步；
- 当学生在某一步开始胡算或幻觉（$\pi_T \ll \pi_{\theta_{\text{old}}}$），$\hat{A}_{i,t}^{\text{OPD}} < 0$，**无需等整道题算完，立刻在该分叉位置精准施加负梯度**！

### 1.3 进阶形态：`OPD + RLVR` 混合优势
`compute_opd_advantages` 原生支持将稠密教师信号与稀疏结果验证器优势线性融合：

$$\hat{A}_{i,t}^{\text{Hybrid}} = w_{\text{OPD}} \cdot \big(\log \pi_T(y_{i,t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t})\big) + w_{\text{RLVR}} \cdot \hat{A}_i^{\text{GRPO}}$$

前期靠 $w_{\text{OPD}}$ 快速教会小模型解题框架，后期靠 $w_{\text{RLVR}}$ 允许学生探索出比教师更简短或更巧妙的正确解法（超越教师上限）。

---

## 二、实操指南（Hands-on Practice）

### 2.1 前提条件与单机 8×H100 卡间切分
- **关键硬性前提**：Student 与 Teacher **必须共享完全一致的 Tokenizer（词表）**！例如用 `Qwen/Qwen3-32B`（已后训练强推理版）指导 `Qwen/Qwen3-1.7B-Base` 或 `Qwen/Qwen3-8B-Base`（100% 词表对齐，零重分词误差）。
- **8×H100 推荐异构拓扑**：
  - `GPUs 0..1`：Student FSDP2 Learner（前反向更新）
  - `GPUs 2..3`：Student `vLLM` Rollout Engine（仅需小组采样 $G=2 \sim 4$ 即可，无需大 $G$）
  - `GPUs 4..7`：Frozen Teacher Scorer（`TP=4` 纯前向 Prefill 计算 `teacher_logps`，无自回归解码瓶颈，速度极快！）

### 2.2 一键脚本运行方式

```bash
# 1. 本地算子冒烟测试（验证纯 OPD 稠密优势与 OPD+RLVR 混合优势前反向梯度）
bash tracks/05_on_policy_distillation/run.sh opd --smoke

# 2. 预检 Qwen3-32B -> Qwen3-1.7B-Base 的 8×H100 在线蒸馏启动方案
bash tracks/05_on_policy_distillation/run.sh opd --dry-run
bash tracks/05_on_policy_distillation/run.sh opd_rlvr --dry-run

# 3. 在 8×H100 上正式启动 OPD 训练
STUDENT=Qwen/Qwen3-1.7B-Base TEACHER=Qwen/Qwen3-32B \
  bash tracks/05_on_policy_distillation/run.sh opd --launch
```

### 2.3 关键超参数建议

| 参数项 | `1.7B-Base` Student | `8B-Base` Student | 调参要点 |
| :--- | :---: | :---: | :--- |
| `Teacher Model` | `Qwen/Qwen3-32B` | `Qwen/Qwen3-32B` (或 `235B-A22B`) | 教师只需做一次 Prefill 算 `logprobs`，无需自回归生成，开销极低 |
| `Group Size (G)` | `2 ~ 4` | `4` | 因为每条轨迹都有逐 Token 稠密信号，$G=2\sim 4$ 已足够稳定 |
| `Student LR` | `2e-6` | `1e-6` | 比纯 RLVR 可略微激进一点，收敛极快 |
| `Steps` | `150 ~ 250` | `200 ~ 300` | 通常 200 步内即可逼近纯 RLVR 上千步的分数 |

---

## 三、实验结果与核心结论（Results）

### 3.1 四种推理提升路线卡时效率与上限横评（以 `1.7B / 8B` 小模型为锚点）

| 对比方案 | 达到收敛所需相对 GPU Hours | `MATH-500` / `AIME24` Pass@1 | `Pass@16`（大 $k$ 能力天花板） | 核心优劣总结 |
| :--- | :---: | :--- | :--- | :--- |
| **Off-Policy CoT SFT 蒸馏** | **0.10×（最省）** | 中高 | 易受限于静态模板而饱和 | 适合第一轮冷启动，但长链推理后半段易滚雪球出错 |
| **纯 Sparse RLVR (DAPO)** | 1.00×（基准，开销最大） | 高（在 8B+ 基座上极强） | 持平或受分布锐化限制 | 1.7B 等小基座本身想不出难题解法时，纯 RLVR 很难突破知识边界 |
| **纯 OPD（在线策略蒸馏）** | **~0.12× ~ 0.18×（省近 85% 算力）** | **在小模型上显著反超纯 RLVR** | **显著抬升**（真正从强教师注入新解题路径） | 受限于同词表强教师模型的上限 |
| **OPD + RLVR 混合训练** | ~0.35× | **全路线最高** | **全路线最高** | **当前工业界训练小尺寸强推理模型（1.7B～8B）的黄金配方** |

### 3.2 统一评测与排行榜归档
```bash
python3 eval/run_eval.py \
  --rollout-jsonl outputs/05_opd_math500_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 08_opd_distill \
  --base-model Qwen/Qwen3-8B-Base \
  --algo "On-Policy Distill (OPD)"
```
