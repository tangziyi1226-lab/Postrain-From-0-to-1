# 5 周开源推进路线图（8×H100 开发 + 32×A100 扩展）

建议采用 **Build in Public（边跑边发 Release）** 策略，每完成一个里程碑就更新首页 Leaderboard 并配一篇带 WandB 截图的技术复盘：

## Week 1：Phase 0 评测基建 + Track 1（SFT / RFT / 离线蒸馏）
- **算力**：单机 8×H100
- **动作**：
  1. 用 `vLLM` 跑完 `Qwen3-1.7B-Base`、`Qwen3-8B-Base`、`Qwen2.5-7B` 在 `GSM8K`、`MATH-500`、`AIME24`、`IFEval` 上的初始 `Pass@1 / Pass@16`，填入 `results/leaderboard.md` 第 1～3 行。
  2. 跑通带 Sequence Packing 的 FSDP SFT 与 Best-of-8 RFT，测算打包前后的 `Tokens/sec/GPU` 吞吐提升。
- **Release v0.1**：发布评测基座 + SFT vs RFT 对比报告。

## Week 2：Track 2（离线 DPO / SimPO vs 在线 Iterative DPO）
- **算力**：单机 8×H100
- **动作**：
  1. 在同一个 SFT Checkpoint 上横向跑完 `DPO`、`IPO`、`SimPO`（验证免 Reference 省显存效果）。
  2. 接入 `vLLM` 实时采样跑 3 轮 **Online Iterative DPO**，并复现「Likelihood Displacement」消融图。
- **Release v0.2**：发布《为什么 On-Policy 偏好数据全面碾压离线偏好集》。

## Week 3：Track 3 & 4（手搓训推分离引擎 + RLVR 五大算法横评）
- **算力**：单机 8×H100（4 卡 FSDP2 + 4 卡 vLLM）
- **动作**：
  1. 先在 `Countdown` 数据集上用 `Qwen3-1.7B-Base` 30 分钟跑出 R1-Zero 的自我纠错（Aha Moment）。
  2. 在 `Qwen3-8B-Base` + `DAPO-Math-17k` 上严格控制同算力预算，横评 **`GRPO` vs `Dr.GRPO` vs `DAPO` vs `GSPO` vs `CISPO`**。
- **Release v0.3（核心爆点）**：公开五条 RLVR 算法在同一基座上的准确率、输出长度演化、策略熵曲线与 `Pass@k` 锐化分析。

## Week 4：前沿杀手锏 —— On-Policy Distillation (OPD) vs RLVR
- **算力**：单机 8×H100
- **动作**：
  1. 用 `Qwen3-32B` 作为冻结 Teacher，给 `Qwen3-1.7B-Base` 和 `Qwen3-8B-Base` 跑 **OPD（在线策略蒸馏）**。
  2. 正面对比 **Off-Policy SFT 蒸馏 vs Sparse RLVR (DAPO) vs Dense OPD vs OPD+RLVR 混合** 的卡时效率（GPU Hours vs Pass@1/Pass@16）。
- **Release v0.4**：这一部分目前开源实测极少，非常容易在知乎 / X / Hacker News 出圈。

## Week 5：32×A100 多机长思维链与 MoE 后训练扩展
- **算力**：4 机 32×A100 + `verl`
- **动作**：
  1. 测试 16K～32K 上下文下 Colocated（共卡分时复用）vs Disaggregated（训推分离）的 GPU 气泡率与吞吐差异。
  2. 在 `Qwen3-30B-A3B-Base` MoE 上实测 **GSPO vs GRPO**，完成算法 × 系统闭环。
- **Release v1.0**：整理完整电子书式 README 与 Checkpoint 集合开源发布。
