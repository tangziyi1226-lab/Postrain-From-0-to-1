# 后训练六大经典「翻车现场」复现实验指南（Failure Modes Cookbook）

> **为什么做这个专栏？**
> GitHub 上 90% 的仓库只贴跑通后的最高分，但真正让你深入理解后训练底层机制（以及面试对答如流）的，是**亲手复现一遍每种算法的经典崩溃模式，并对照修复前后的 WandB 曲线**。

在 **8×H100 + `Qwen3-1.7B-Base` / `Qwen3-8B-Base`** 上，每个消融实验只需 **15～45 分钟** 即可完整复现：

---

### 实验 1：DPO 的「似然同时下降（Likelihood Displacement）」现象
- **复现设置**：在静态离线偏好集上用 `method="dpo"`, `lr=2e-6` 训 2 个 Epoch，监控 `src/posttrain_compass/losses/preference.py` 输出的 `logps/chosen_mean` 和 `logps/rejected_mean`。
- **预期现象**：`rewards/margins` 一路飙升、`loss` 一路下降，但 `logps/chosen_mean`（好回答的真实生成概率！）竟然跟着 `rejected` 一起暴跌，生成结果开始胡言乱语或退化成重复词。
- **对照修复**：切换到 **Online Iterative DPO**（用当前策略实时采样构造偏好对）或加入 `orpo` / RFT 正则项，对比曲线变化。

### 实验 2：原版 GRPO 的「废话变长（Length Bloat）」vs Dr.GRPO / DAPO
- **复现设置**：在 Countdown 或 GSM8K 上分别跑 `--algo grpo`（`agg_mode="seq_mean"`）与 `--algo dr_grpo`（`agg_mode="constant_max_len"`）。
- **预期现象**：原版 GRPO 中，当模型答错（$\hat{A}_i < 0$）时，目标函数里除了一个 $\frac{1}{|y_i|}$，导致**越长的错误回答，每个 Token 分摊到的负梯度越小**！你会亲眼看到错误样本的平均长度快速膨胀。而 `dr_grpo` 长度保持克制且有效推理密度更高。

### 实验 3：对称 Clipping 导致的「熵坍缩（Entropy Collapse）」vs DAPO Clip-Higher
- **复现设置**：固定其他参数完全一致，对比 `eps_low=0.2, eps_high=0.2` vs DAPO 的 `eps_low=0.2, eps_high=0.28`，重点监控 `rollout/approx_token_entropy` 与 `Pass@16`。
- **预期现象**：对称 `[0.8, 1.2]` 下，原本概率只有 `0.01` 的反思词（如 `"Wait,"`、`"Let's double check"`）单步最多只能涨到 `0.012`，很快被高概率套话挤压，熵在 100 步内掉到底，`Pass@16` 停止增长；打开 `eps_high=0.28` 后，策略熵维持健康平台期。

### 实验 4：RLVR 到底在「学新能力」还是「分布锐化（Sharpening）」？
- **复现设置**：用 `eval/run_eval.py` 在 Base、SFT、GRPO、DAPO、OPD 五个 Checkpoint 上同时画出 **`k ∈ {1, 2, 4, 8, 16, 32, 64}` 的 Pass@k 曲线**。
- **核心看点**：验证社区最热争议——纯 RLVR 是否提升了 `Pass@1` 却在大 `k`（如 `Pass@64`）上被 Base / OPD 反超？什么时候混合 **OPD（在线策略蒸馏）+ RLVR** 能同时抬高 `Pass@1` 和 `Pass@64` 天花板？

### 实验 5：经典 RLHF 中的 Reward Hacking（钻奖励模型空子）
- **复现设置**：训一个 1.7B Bradley-Terry Reward Model，跑 PPO/GRPO 时将 `kl_loss_coef` 设为 `0.0`。
- **预期现象**：代理 RM 分数冲破天际，但真实评测集雪崩——模型学会疯狂输出 Markdown 加粗列表、固定致谢套话或超长排比句来骗高分。

### 实验 6（32×A100 专属王牌）：MoE 模型上 GRPO 崩溃 vs GSPO 稳定收敛
- **复现设置**：在 4 机 32×A100 上加载 `Qwen/Qwen3-30B-A3B-Base`（MoE），开启 2～4 次 mini-batch off-policy 更新，对比 `grpo`（Token 级比率）与 `gspo`（序列几何均值比率）。
- **预期现象**：MoE 参数微小更新会触发专家路由切换，导致单个 Token 的 $\rho_{i,t}$ 瞬间飙到几十甚至上百，Token 级 GRPO 频繁梯度震荡；而 `gspo` 在序列级做几何平均，训练曲线稳如磐石。
