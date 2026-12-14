# 路线一：监督微调与拒绝采样微调（SFT / Off-Policy CoT 蒸馏 / Best-of-$N$ RFT）

> **路线定位**：大模型从纯预训练基座（`-Base`）迈向指令遵循与长思维链（Long-CoT）推理的**第一站与冷启动基石**。本路线涵盖带序列打包（Sequence Packing）的标准 SFT、离线长思维链蒸馏（Off-Policy CoT Distillation）以及带规则验证器的拒绝采样微调（Rejection Sampling Fine-Tuning, RFT）。

- **本路线脚本**：[`run.sh`](run.sh)
- **对应核心源码**：[`src/posttrain_compass/losses/sft.py`](../../src/posttrain_compass/losses/sft.py) | [`src/posttrain_compass/verifiers/rewards.py`](../../src/posttrain_compass/verifiers/rewards.py)

---

## 一、核心方法与原理（Methods）

### 1.1 三种子方法对比

| 子方法 | 训练数据来源 | 核心机制 | 优势 | 局限性 |
| :--- | :--- | :--- | :--- | :--- |
| **标准 SFT (Varlen Packed)** | 人工标注或通用高质量指令集 | 仅对 Response Token 计算交叉熵，Prompt 与 Padding 置为 `-100` | 格式对齐最快，1× 模型显存即可训练 | 容易死记硬背表面句式（SFT Memorizes），过度训练会损伤多样性 |
| **Off-Policy CoT 蒸馏** | 强推理教师（如 DeepSeek-R1 / Qwen3-32B）离线生成的长思维链 | 直接模仿强模型的 `<think>...</think>` 反思轨迹 | 低成本赋予小基座「自我检查、分步拆解」先验 | 存在**暴露偏差（Exposure Bias）**：教师分布与学生自身分布差异过大时易退化 |
| **Best-of-$N$ RFT（拒绝采样微调）** | **当前基座/策略自己采样** $N$ 条轨迹，经规则验证器筛选正确样本 | 过滤掉答错样本，仅在自身生成的正确轨迹上做 SFT | 分布完全贴合自身能力，几乎**零崩溃风险**，是进入 RL 前极佳的强基线 | 只学「怎么对」，缺乏对错误路径的显式负梯度抑制 |

### 1.2 关键数学细节与白盒代码对应

#### （1）`token_mean` vs `seq_mean` 损失归约（见 `compute_sft_loss`）
给定输入序列 $(x, y)$，令 $m_{i,t} \in \{0, 1\}$ 表示第 $i$ 条样本第 $t$ 个位置是否为需要学习的 Response Token（Prompt 位置 `labels = -100`）：

$$\mathcal{L}_{\text{SFT}}^{\text{token-mean}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{B} \sum_{t=1}^{T_i} m_{i,t} \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$$

- **为什么要选 `token_mean`？** 在梯度累积（Gradient Accumulation）或变长思维链训练中，如果先对单条序列求均值（`seq_mean`），一条只有 20 个 Token 的简短回答与一条 8,000 Token 的深度数学推导会获得相同的样本权重，导致短回答的单 Token 梯度被放大数百倍。`compute_sft_loss(..., reduction="token_mean")` 按全局有效 Token 总数归一化，彻底消除短序列偏置。

#### （2）无 Padding 序列打包（FlashAttention Varlen Sequence Packing）
长短不一的推理样本直接 Pad 到 `16384` 会浪费 60%～80% 的无效算力。将多条样本拼接为一条一维序列时，必须同时满足两点（对应 `build_packed_position_ids(cu_seqlens)`）：
1. 向 FlashAttention-2/3 传入累积长度数组 `cu_seqlens = [0, L_1, L_1+L_2, ...]` 隔离跨样本注意力；
2. **在每条子样本起点将 `position_ids` 重置回 `0`**（如 `[0,1,2, 0,1, 0,1,2,3]`），防止后一条样本继承前一条样本的 RoPE 旋转位置偏移。

---

## 二、实操指南（Hands-on Practice）

### 2.1 数据准备规范
- **推荐基座**：`Qwen/Qwen3-8B-Base`（主力对比）或 `Qwen/Qwen3-1.7B-Base`（15 分钟快速验证）。
- **推荐数据集**：
  - 长思维链冷启动 / 离线蒸馏：`open-thoughts/OpenThoughts-114k`
  - RFT 自采样题库：`BytedTsinghua-SIA/DAPO-Math-17k`（用 `vLLM` 按 `temperature=0.7, n=8` 采样后，调用 `verify_math_answer` 保留得分为 `1.0` 的轨迹）。
- **关键检查项**：务必确认每条训练数据的 Response 末尾包含模型的 `eos_token`（且其 `label != -100`），否则微调后模型在推理时会无限复读直到撞上 `max_tokens` 上限。

### 2.2 一键脚本运行方式

```bash
# 1. 本地算子冒烟测试（验证 Masked SFT 梯度反传与 Varlen position_ids 重置）
bash tracks/01_sft_and_rft/run.sh sft --smoke

# 2. 预检分布式训练参数与完整启动命令（无需 GPU 即可在本地检查）
bash tracks/01_sft_and_rft/run.sh sft --dry-run
bash tracks/01_sft_and_rft/run.sh rft --dry-run

# 3. 在单机 8×H100 上正式启动 16K 序列打包 SFT（开启 Ulysses SP=2）
MODEL=Qwen/Qwen3-8B-Base MAX_SEQ_LEN=16384 LR=1e-5 \
  bash tracks/01_sft_and_rft/run.sh sft --launch
```

### 2.3 推荐超参数配置（8×H100-80GB）

| 超参数 | `Qwen3-1.7B-Base` | `Qwen3-8B-Base` | 调参说明 |
| :--- | :---: | :---: | :--- |
| `LR` (Cosine Decay) | `2e-5` | `1e-5` | 若后续还要接 RLVR，SFT 学习率不宜过大，避免预训练熵过早坍缩 |
| `Global Batch Tokens` | `512K` | `1M` | 使用 Varlen Packing 按总有效 Token 数控制 Batch |
| `Max Sequence Length` | `16384` | `16384` | 配合 `ulysses_sequence_parallel_size=2` 轻松放下 16K～32K CoT |
| `Epochs` | `2 ~ 3` | `2 ~ 3` | 超过 3 个 Epoch 后验证集 `Pass@16` 往往不升反降 |
| `RFT Rollouts (N)` | `8` | `8 ~ 16` | 每题保留最多 2～4 条不同长度的正确推理链，避免简单题主导训练集 |

### 2.4 常见翻车信号与排查
1. **生成永不停止（Missing EOS）**：检查数据预处理是否在 `<|im_end|>` / `<|endoftext|>` 上误打了 `-100` Mask。
2. **长文本准确率骤降**：检查开启 Sequence Packing 时是否漏传了重置后的 `position_ids`。
3. **`Pass@1` 涨但 `Pass@16` 暴跌**：说明 Epoch 过多或离线蒸馏数据同质化严重，模型分布过度窄化，会限制下一阶段 RLVR 的探索空间。

---

## 三、实验结果与核心结论（Results）

> **最新单卡实测报告**：我们已在单张 A100（仅占 `22.1 GB` 显存）上用 `1,000 GSM8K + 500 OpenThoughts` 实训 `Qwen3-1.7B-Base` 150 步（14 分 51 秒），`Pass@1` 从 **`25.00%` 跃升至 `71.25%`**，`Pass@8` 达 **`100.0%`**。完整配置、`:6006` 随堂考“512 词截断假跌”破案与原题进化对比见 [`docs/04_track1_sft_experiment_notes.md`](../../docs/04_track1_sft_experiment_notes.md)。

### 3.1 系统吞吐量表现（Padding vs Varlen Sequence Packing）
在长思维链数据集（样本长度跨度 `512 ~ 16,384` Tokens）上，开启 FlashAttention Varlen Packing + `token_mean` 相比传统静态 Padding：
- **有效 Token 利用率**：从 `~28%` 提升至 **`>96%`**；
- **单卡有效训练吞吐（Tokens/s/GPU）**：获得 **`2.6× ~ 3.4×`** 端到端加速，且数值梯度与非打包形式严格等价。

### 3.2 控制变量基准对比与评测归档
训练完成后，统一使用仓库自带的评测器计算无偏 `Pass@1`、`Pass@16`、平均推理长度与格式合规率，并自动写入 [`results/leaderboard.md`](../../results/leaderboard.md)：

```bash
python3 eval/run_eval.py \
  --rollout-jsonl outputs/01_sft_math500_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 01_sft_packed \
  --base-model Qwen/Qwen3-8B-Base \
  --algo "SFT (Packed)"
```

| 方法阶段（同一 7B/8B Base 锚点） | 格式合规率 (`<think>` + `\boxed{}`) | `Pass@1` 典型变化趋势 | `Pass@16`（探索上限）变化趋势 | 推荐下游衔接 |
| :--- | :---: | :--- | :--- | :--- |
| **Pretrained Base (Zero-Shot)** | 低（`15% ~ 40%`，常漏标签） | 基线锚点 | **高**（预训练潜在知识丰富但采样不稳定） | 直接进 R1-Zero RLVR 或先做轻量冷启动 |
| **SFT (Standard Short CoT)** | `>98%` | 中幅提升 | 持平或小幅下降（模板固化） | 衔接路线二（偏好对齐） |
| **Best-of-$8$ RFT** | `>98%` | 稳步提升（+5%～+10%） | 基本保持基座多样性 | 算力受限或验证器高噪场景的首选稳健方案 |
| **Off-Policy Long-CoT 蒸馏** | `>99%` | **大幅跃升**（学会长反思结构） | 若控在 1～2 Epoch 可同步抬升上限 | **衔接路线四（DAPO/GSPO）或路线五（OPD）的最佳冷启动点** |
