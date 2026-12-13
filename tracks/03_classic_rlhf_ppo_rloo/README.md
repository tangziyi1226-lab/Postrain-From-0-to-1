# 路线三：经典强化学习与无 Critic 基线路线（PPO-GAE / RLOO / REINFORCE++）

> **路线定位**：理解大模型在线策略梯度（On-Policy RL）演进的核心枢纽——回答**「什么时候真正需要训练一个同尺寸 Critic 价值网络（PPO），什么时候用 RLOO 或 REINFORCE++ 就能以一半显存达到同等甚至更稳的收敛效果？」**

- **本路线脚本**：[`run.sh`](run.sh)
- **对应核心源码**：[`src/posttrain_compass/losses/rl_objectives.py`](../../src/posttrain_compass/losses/rl_objectives.py) | [`src/posttrain_compass/losses/kl.py`](../../src/posttrain_compass/losses/kl.py)

---

## 一、核心方法与原理（Methods）

### 1.1 三种优势估计器（Advantage Estimators）数学对照

在线策略梯度都共享裁剪替代目标 $\mathcal{L}^{\text{CLIP}}(\theta) = -\mathbb{E}\big[\min(\rho_{i,t}\hat{A}_{i,t}, \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t})\big]$，核心区别在于如何估计 $\hat{A}_{i,t}$（见 `compute_advantages`）：

| 算法 | 是否需 Critic $V_\phi$ | 是否需同题多采样 $G>1$ | 优势函数 $\hat{A}_{i,t}$ 计算公式 | 核心优缺点 |
| :--- | :---: | :---: | :--- | :--- |
| **PPO (GAE)** | **需要**（通常与 Actor 同尺寸） | 否（$G=1$ 即可） | $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$，$\hat{A}_t = \sum_{l\ge 0}(\gamma\lambda)^l \delta_{t+l}$ | **细粒度逐 Token 信用分配能力最强**；但驻留 Actor+Critic+Ref+RM 四模型显存极重，且 Critic 冷启动未对齐时易带崩早期策略 |
| **RLOO** | **不需要** | 需要（$G \ge 2$，常取 $4\sim 8$） | $\hat{A}_i = \frac{G}{G-1}\big(r_i - \frac{1}{G}\sum_{j=1}^G r_j\big)$（等价于用其余 $G-1$ 条样本均值作基线） | **严格数学无偏（Unbiased）**，不除以组标准差 $\sigma_g$，无难度偏置；省去整个 Critic 显存与反向传播 |
| **REINFORCE++** | **不需要** | **否（$G=1$ 也能跑）** | 先在每步奖励中扣除逐 Token KL：$r_t = \mathbb{I}(t=T)R(x,y) - \beta_{\text{KL}} \log\frac{\pi_\theta}{\pi_{\text{ref}}}$，再对反向累积回报做**全局 Batch 均值方差白化** | 兼具 PPO 的单样本灵活性（无需分组采样）与无 Critic 的低显存优势，训练稳定性远高于朴素 REINFORCE |

### 1.2 KL 散度估计器 `k1 / k2 / k3` 选型（见 `kl.py`）
令 $r = \frac{\pi_{\text{ref}}(y_t)}{\pi_\theta(y_t)}$，三种常用近似器在后训练中的正确位置各不相同：
- **`k1` $= -\log r = \log\pi_\theta - \log\pi_{\text{ref}}$**：无偏但**单点可正可负**，方差大。**只能放进奖励塑形（Reward Shaping：$r_t - \beta \cdot k_1$，如 PPO / REINFORCE++）**，绝不能直接加进 Loss 求梯度（否则等于对本身概率求导无锚点）。
- **`k2` $= \frac{1}{2}(\log r)^2$**：非负、梯度平滑，但有轻微二阶近似偏置。
- **`k3` $= (r - 1) - \log r$**：**既严格非负（$\ge 0$）又数学无偏**，适合直接作为可微正则项 $\beta_{\text{KL}}\cdot k_3$ 加在目标函数上（如 RLOO / GRPO）。

---

## 二、实操指南（Hands-on Practice）

### 2.1 硬件与显存规划（以 `Qwen3-8B-Base` 为例）
- **PPO 四模型模式**：Actor（训练态，权重+梯度+Adam 状态）+ Critic（训练态，权重+梯度+Adam 状态）+ Reference（推理态）+ Reward Model（推理态），建议 **8×H100-80GB 开启 FSDP FULL_SHARD + 激活重计算**。
- **RLOO / REINFORCE++ 轻量模式**：省掉 Critic 训练态（节省约 40%～45% 训练显存），若用规则验证器替代 RM，仅需驻留 Actor + Reference（甚至去掉 KL 时只需单 Actor）。

### 2.2 一键脚本运行方式

```bash
# 1. 本地算子冒烟测试（同时验证 PPO-GAE、RLOO、REINFORCE++ 三种优势与梯度）
bash tracks/03_classic_rlhf_ppo_rloo/run.sh rloo --smoke

# 2. 预检 PPO / RLOO / REINFORCE++ 在 8×H100 上的分布式启动配置
bash tracks/03_classic_rlhf_ppo_rloo/run.sh ppo --dry-run
bash tracks/03_classic_rlhf_ppo_rloo/run.sh rloo --dry-run
bash tracks/03_classic_rlhf_ppo_rloo/run.sh reinforce_pp --dry-run

# 3. 正式在单机 8×H100 上启动 RLOO 训练
MODEL=Qwen/Qwen3-8B-Base GROUP_SIZE=4 bash tracks/03_classic_rlhf_ppo_rloo/run.sh rloo --launch
```

### 2.3 关键调参与防崩技巧
1. **PPO 必做 Critic Warmup**：用奖励模型或 SFT 权重初始化 Critic 头时，前 `20 ~ 50` 步务必冻结 Actor（或做 Critic 单独预热），待 `critic/vf_explained_var > 0.3` 后再放开 Actor 更新，否则随机 Value 估计会瞬间冲毁预训练语言能力。
2. **GAE 参数设置**：长文本任务建议设 `gamma = 1.0, gae_lambda = 0.95`；若奖励仅在序列末尾给出且长度超过 8K，`gae_lambda` 过小会导致句首 Token 收不到有效梯度信号。
3. **防范 Reward Hacking（奖励黑客）**：当使用神经网络 Bradley-Terry RM 打分时，切勿将 KL 系数设为 `0`。一旦观察到 `rm_score` 暴涨而生成长度翻倍、满屏固定致谢套话或加粗排比句，立即调大 `kl_coef`（`0.02 -> 0.05`）并叠加长度惩罚。

---

## 三、实验结果与核心结论（Results）

### 3.1 系统开销与效果横评（8B 模型，单机 8×H100）

| 算法 | 训练态模型数 | 相对单步耗时 | 超参敏感度 | 对话 RM 对齐表现 | 数学结果奖励（GSM8K / MATH-500） |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **PPO (GAE)** | 2（Actor + Critic） | 1.00×（最慢） | 高（依赖 Critic LR 与预热） | **精调后上限极高**（密集信用分配） | 优秀，但长 CoT（>8K）下 Critic 显存吃紧 |
| **RLOO ($G=4$)** | **1（仅 Actor）** | **~0.62×** | **极低（无偏稳定）** | 紧逼甚至持平 PPO | 稳定收敛，无长度膨胀偏置 |
| **REINFORCE++** | **1（仅 Actor）** | **~0.58×** | 低 | 优于朴素 REINFORCE，接近 PPO | 单样本场景（$G=1$）性价比最优 |

### 3.2 统一评测与排行榜归档
```bash
python3 eval/run_eval.py \
  --rollout-jsonl outputs/03_rloo_math500_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 03_rloo \
  --base-model Qwen/Qwen3-8B-Base \
  --algo "RLOO"
```

**工程选型结论**：
- 若使用**神经网络 Reward Model 做多轮开放域对话对齐**且算力充裕：经过充分 Critic Warmup 的 **PPO** 或单样本 **REINFORCE++** 依然非常能打；
- 若目标是**长思维链数学/代码推理（上下文 8K～32K）**：砍掉 Critic 把省下的全部显存换成更大的组采样数 $G=8\sim 16$，转向 **RLOO** 或 **路线四（Frontier RLVR）** 是绝对主流。
