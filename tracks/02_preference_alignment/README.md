# 路线二：偏好对齐路线（Offline DPO / IPO / SimPO / ORPO 与 Online Iterative DPO）

> **路线定位**：无需显式训练庞大且不稳定的 Critic 价值网络，直接利用成对偏好数据 $(x, y_w \succ y_l)$ 将模型输出风格、安全性、指令遵循度与人类偏好对齐；进一步通过 **Online Iterative DPO** 引入当前策略实时采样，架起从离线偏好学习通往在线 RL 的桥梁。

- **本路线脚本**：[`run.sh`](run.sh)
- **对应核心源码**：[`src/posttrain_compass/losses/preference.py`](../../src/posttrain_compass/losses/preference.py)

---

## 一、核心方法与原理（Methods）

### 1.1 四大直接偏好优化目标函数统一拆解

本仓库在 `compute_preference_loss` 中用不到 120 行纯 PyTorch 统一实现了四种代表性偏好损失，核心差异仅在于**隐式奖励定义**与**是否依赖冻结参考模型 $\pi_{\text{ref}}$**。

记策略对回答 $y$ 的有效 Token 对数似然和为 $S_\theta(y) = \sum_t m_t \log \pi_\theta(y_t \mid x, y_{<t})$，长度归一化对数似然均值为 $\bar{S}_\theta(y) = \frac{1}{|y|} S_\theta(y)$：

| 算法 | 是否需要 $\pi_{\text{ref}}$ | 隐式奖励 / 偏好间隔（Logit Margin） | 损失函数形式 | 核心解决痛点 |
| :--- | :---: | :--- | :--- | :--- |
| **DPO** | 需要（2× 模型显存） | $\beta\big[(S_\theta(y_w) - S_{\text{ref}}(y_w)) - (S_\theta(y_l) - S_{\text{ref}}(y_l))\big]$ | $-\log \sigma(\text{margin})$ | 绕开显式 RM + PPO 复杂工程，闭式解直接优化策略 |
| **IPO** | 需要（2× 模型显存） | $\Delta_{\theta,\text{ref}} = (S_\theta(y_w) - S_{\text{ref}}(y_w)) - (S_\theta(y_l) - S_{\text{ref}}(y_l))$ | $\big(\Delta_{\theta,\text{ref}} - \frac{1}{2\beta}\big)^2$ | 当偏好近似确定性（$P(y_w \succ y_l)\to 1$）时，防止 DPO 无限推大 Margin 导致 KL 爆炸 |
| **SimPO** | **不需要（1× 显存）** | $\beta\big(\bar{S}_\theta(y_w) - \bar{S}_\theta(y_l)\big) - \gamma$ | $-\log \sigma(\text{margin})$ | 省去 $\pi_{\text{ref}}$ 前向计算与一半显存；**长度归一化奖励与自回归生成概率天然一致**，抑制废话变长 |
| **ORPO** | **不需要（1× 显存）** | $\log \frac{\text{odds}_\theta(y_w)}{\text{odds}_\theta(y_l)}$，其中 $\text{odds}(y) = \frac{\exp(\bar{S}_\theta(y))}{1 - \exp(\bar{S}_\theta(y))}$ | $-\bar{S}_\theta(y_w) - \lambda \log\sigma(\Delta\log\text{odds})$ | 单阶段融合 SFT 与偏好惩罚，适合中小规模指令对齐 |

### 1.2 为什么从 Offline DPO 走向 Online Iterative DPO？
在静态离线偏好集上跑 DPO 时，最著名的底层陷阱是 **似然同降（Likelihood Displacement）**：
- 目标函数只要求拉大 $\log \pi_\theta(y_w) - \log \pi_\theta(y_l)$；
- 当离线集里的 $y_w$ 并非当前模型高概率生成的自然序列时，优化器往往选择一条捷径——**把 $y_l$ 概率猛烈压低的同时，连 $y_w$ 的绝对对数概率也一起降下去**，概率质量外溢到分布外乱码或重复词上；
- **Online Iterative DPO** 每轮用当前策略实时采样多条回答，经 RM 或规则验证器打分构造 $(y_w, y_l)$，确保偏好对始终落在当前策略的高密度区域（On-Policy），从根源上消除分布偏移。

---

## 二、实操指南（Hands-on Practice）

### 2.1 数据与前置模型准备
- **推荐起点权重**：**不要在纯 `-Base` 上直接跑离线 DPO**（缺少对话格式先验会导致分布剧烈漂移），应以路线一产出的 `01_sft_Qwen3-8B-Base` 为起点（仅 `ORPO` 可直接从 Base 启动）。
- **推荐数据集**：
  - 通用指令与风格对齐：`argilla/ultrafeedback-binarized-preferences-cleaned`
  - 数学推理迭代偏好对齐：在 `DAPO-Math-17k` 上用 `vLLM` 每题采样 $G=8$ 条，取验证通过的回答为 $y_w$、未通过的回答为 $y_l$。

### 2.2 一键脚本运行方式

```bash
# 1. 本地算子冒烟测试（一次对比 DPO / IPO / SimPO / ORPO 四个目标函数与诊断指标）
bash tracks/02_preference_alignment/run.sh dpo --smoke

# 2. 查看 SimPO（免 Reference 省显存）与 Online DPO 的执行方案与参数预检
bash tracks/02_preference_alignment/run.sh simpo --dry-run
bash tracks/02_preference_alignment/run.sh online_dpo --dry-run

# 3. 在 8×H100 上启动偏好对齐训练
MODEL=checkpoints/01_sft_Qwen3-8B-Base bash tracks/02_preference_alignment/run.sh simpo --launch
```

### 2.3 关键超参数速查表（切勿混用 `beta` 量纲）

| 方法 | 推荐学习率 `LR` | `beta` 推荐范围 | 专属旋钮 | Epochs | 关键注意事项 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Offline DPO** | `5e-7` | `0.05 ~ 0.1` | `label_smoothing=0.0~0.1` | `1` | 学习率比 SFT 小一个数量级，训超 1～2 Epoch 极易过拟合 |
| **IPO** | `5e-7` | `0.1 ~ 0.5` | 目标间隔 $\frac{1}{2\beta}$ | `1` | 噪声较大的偏好集上比标准 DPO 更稳健 |
| **SimPO** | `3e-7 ~ 8e-7` | **`2.0 ~ 2.5`** | `simpo_gamma=0.5 ~ 1.4` | `1` | 因做了长度平均 $\frac{1}{|y|}$，`beta` 必须比 DPO 大约 20 倍 |
| **ORPO** | `5e-6 ~ 8e-6` | - | `orpo_lambda=0.1 ~ 0.25` | `2 ~ 3` | 含 SFT 主损失，可用接近 SFT 量级的学习率 |
| **Online DPO** | `5e-7` | `0.1` | `3` 轮迭代 × 每题采样 `4~8` 条 | 每轮 `1` | 每轮更新后建议同步刷新 $\pi_{\text{ref}} \leftarrow \pi_\theta$ |

### 2.4 必看监控曲线与翻车诊断
在 `src/posttrain_compass/losses/preference.py` 返回的 `metrics` 中，务必同时钉住以下三条曲线：
- `rewards/accuracies` 与 `rewards/margins`：正常应稳步上升（准确率从 `0.50` 升至 `0.75 ~ 0.88`）。
- **`logps/chosen_mean` vs `logps/rejected_mean`（核心排雷指标）**：
  - **健康状态**：`rejected_mean` 明显下降，而 `chosen_mean` 保持平稳或微升；
  - **翻车报警（Likelihood Displacement）**：`rewards/margins` 在涨，但 `logps/chosen_mean` 从 `-0.4` 一路跌破 `-1.5`。此时立刻降低 `LR`、增加微弱 SFT NLL 正则（如 $\mathcal{L}_{\text{DPO}} + \alpha \mathcal{L}_{\text{NLL}}(y_w)$），或切换为 **Online Iterative DPO**。

---

## 三、实验结果与核心结论（Results）

### 3.1 显存开销与控制变量对比总结（以 `Qwen3-8B` 单机 8×H100 为基准）

| 对比方法 | 峰值显存开销 | 训练相对吞吐 | 指令遵循 (`IFEval`) | 回答长度偏置 (Verbosity) | 数学推理 (`MATH-500` Pass@1) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **SFT Checkpoint（起点）** | 1.0× | - | 基准锚点 | 无额外偏置 | 基准锚点 |
| **Offline DPO** | 1.7×（需驻留或卸载 $\pi_{\text{ref}}$） | 1.0× | 明显提升（+4%～+8%） | 容易偏爱更长回答 | 小幅提升或因似然同降退化 |
| **Offline IPO** | 1.7× | 1.0× | 稳定提升，抗噪更强 | 温和 | 保守稳定，不易崩坏 |
| **Offline SimPO** | **1.0×（免 $\pi_{\text{ref}}$）** | **~1.45×** | **离线方法中最优之一** | **长度控制最紧致（无长度作弊）** | 小幅稳健提升 |
| **Online Iterative DPO (3 轮)** | 1.7× + vLLM 采样阶段 | 约 0.35×（含采样） | **显著领先全部离线方法** | 可结合长度惩罚精确控制 | **大幅优于离线 DPO（+5%～+9%），逼近早期在线 RL** |

### 3.2 统一评测与排行榜归档
```bash
python3 eval/run_eval.py \
  --rollout-jsonl outputs/02_online_dpo_math500_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 02_online_dpo \
  --base-model Qwen/Qwen3-8B-Base \
  --algo "Online DPO"
```

**工程选型结论**：
1. 如果目标是**通用对话质感、格式与指令遵循（IFEval / Arena-Hard）**且算力有限：**SFT + SimPO** 是显存最低、性价比最高的组合。
2. 如果手头有验证器或高质量 RM，希望进一步压榨偏好对齐上限：**Online Iterative DPO** 全面优于静态离线 DPO；而若任务具备严格可验证客观真值（数学、代码、逻辑），建议直接进入 **路线四（Frontier RLVR）** 或 **路线五（OPD）**。
