# PostTrain-Compass: 从零手撕大模型后训练与前沿 RLVR 全路线横评

> **Readable Pure-PyTorch Implementations × Disaggregated 8×H100 / 32×A100 Scaling × Controlled Benchmarks**
>
> 锁死同一开源预训练基座，用 **不到 600 行可读性极高的纯 PyTorch 核心代码** 手撕从经典 **SFT / DPO / SimPO / PPO** 到 2025–2026 最火的 **GRPO / Dr.GRPO / DAPO / GSPO / CISPO / On-Policy Distillation (OPD)** 全套算法，并公开真实多卡训练日志与「故意调崩」消融复盘。

---

## 为什么做这个项目？

目前社区的大模型后训练（Post-training）资料存在明显断层：
- **玩具小模型派**（几十 MB 参数从头预训练 + 后训练）：基座本身没有数学与代码先验，根本观察不到真实的推理涌现（Aha moment）、熵坍缩（Entropy Collapse）或对齐税。
- **黑盒调参派**（直接调庞大框架脚本）：几万行分布式封装掩盖了核心数学差异——很多人跑完了全程，却说不清 **Dr.GRPO、DAPO、GSPO、CISPO 到底分别改了原版 GRPO 的哪几行 Tensor 运算**。

**PostTrain-Compass** 采用 **「双轨对照 + 严格控制变量」** 设计：
1. **纯 PyTorch 白盒核心（`src/posttrain_compass/losses/`）**：把 14 种后训练算法拆解为 **优势估计、重要性比率粒度、非对称截断、长度归一化、KL 估计器** 五个正交模块，每个公式与代码逐行对应。
2. **极简训推分离闭环 + 工业级多机扩展**：既提供单机 **8×H100（4 卡 FSDP2 训练 + 4 卡 vLLM 采样）** 的 ~220 行透明实现，又提供 **32×A100（Ray + `verl`）** 跑 16K 长思维链与 MoE 后训练的生产级脚本。
3. **真实踩坑手册（Failure Modes Cookbook）**：保留并复现 DPO 似然同降、Reward Hacking、原版 GRPO 错误回答变长、对称截断熵坍缩、MoE 路由震荡等六大经典翻车现场。

---

## 推荐基座模型体系（分层锚点）

> **关键避坑提醒**：做从零后训练对比时，**务必使用带 `-Base` 后缀的纯预训练权重**（例如 `Qwen/Qwen3-8B-Base`），不要误用已经内置思维链后训练的 `Qwen/Qwen3-8B`！

| 档位定位 | 推荐 HuggingFace 权重 | 参数结构 | 推荐算力分工 | 核心用途 |
| :--- | :--- | :--- | :--- | :--- |
| **快速验证档** | `Qwen/Qwen3-1.7B-Base` | 1.7B Dense | 单机 8×H100 | 10～20 分钟跑完一轮代码验证与超参扫描，分词器与主力档 100% 一致 |
| **主力横评档（首推）** | `Qwen/Qwen3-8B-Base` | 8B Dense | 单机 8×H100 / 16×A100 | 全仓库所有路线核心对比基座，推理涌现明显且未受后训练污染 |
| **论文对齐档** | `Qwen/Qwen2.5-7B` | 7.6B Dense | 单机 8×H100 | 直接对标 DAPO / Dr.GRPO / SimpleRL-Zoo 论文报告的原始指标 |
| **MoE 扩展档** | `Qwen/Qwen3-30B-A3B-Base` | 30B 总参 / 3B 激活 | 4 机 32×A100 | 实测为什么 MoE 模型上 Token 级 GRPO 会崩而序列级 **GSPO** 稳如磐石 |

---

## 五大后训练路线总览（每条路线 = 1 个 `run.sh` + 1 份完整说明文档）

```text
                      Qwen3-8B-Base (Locked Pretrained Checkpoint)
                                           │
   ┌───────────────────┬───────────────────┼───────────────────┬──────────────────────┐
   ▼                   ▼                   ▼                   ▼                      ▼
[路线 01: SFT/RFT]  [路线 02: 偏好对齐]  [路线 03: 经典 RLHF]  [路线 04: 前沿 RLVR]  [路线 05: 在线策略蒸馏]
 • SFT (Varlen)      • Offline DPO/IPO   • PPO (Critic GAE)  • GRPO (DeepSeek-R1)  • Pure OPD (逆向KL)
 • CoT 离线蒸馏      • SimPO / ORPO      • RLOO (留一基线)    • Dr.GRPO (去长度偏置) • OPD + RLVR 混合🔥
 • Best-of-N RFT     • Online DPO        • REINFORCE++       • DAPO / GSPO / CISPO
```

每条路线独立存放在 `tracks/` 下，均包含**一份涵盖「方法原理、实操命令与调参、实验结果分析」的 `README.md`** 以及**一个支持 `--smoke` / `--dry-run` / `--launch` 的 `run.sh` 脚本**：

| 路线目录 | 覆盖算法 | 说明文档（方法 / 实操 / 结果） | 启动与自检脚本 | 核心解决痛点 |
| :--- | :--- | :---: | :---: | :--- |
| **`tracks/01_sft_and_rft/`** | `SFT` (Varlen Packing), `Off-Policy CoT`, `Best-of-N RFT` | [查看文档](tracks/01_sft_and_rft/README.md) | [`run.sh`](tracks/01_sft_and_rft/run.sh) | 格式冷启动、无 Padding 吞吐加速 3×、零崩溃自采样基线 |
| **`tracks/02_preference_alignment/`** | `DPO`, `IPO`, `SimPO`, `ORPO`, `Online Iterative DPO` | [查看文档](tracks/02_preference_alignment/README.md) | [`run.sh`](tracks/02_preference_alignment/run.sh) | 免 Critic 偏好对齐、SimPO 省 50% 显存、根治似然同降 |
| **`tracks/03_classic_rlhf_ppo_rloo/`** | `PPO (GAE)`, `RLOO`, `REINFORCE++` | [查看文档](tracks/03_classic_rlhf_ppo_rloo/README.md) | [`run.sh`](tracks/03_classic_rlhf_ppo_rloo/run.sh) | 对比有/无 Critic 价值网络的显存开销、方差与信用分配 |
| **`tracks/04_frontier_rlvr/`** | `GRPO`, `Dr.GRPO`, `DAPO`, `GSPO`, `CISPO` | [查看文档](tracks/04_frontier_rlvr/README.md) | [`run.sh`](tracks/04_frontier_rlvr/run.sh) | 推理涌现、抑制长度爆炸与熵坍缩、32×A100 MoE 路由稳定 |
| **`tracks/05_on_policy_distillation/`** | `OPD` (On-Policy Distillation), `OPD + RLVR` | [查看文档](tracks/05_on_policy_distillation/README.md) | [`run.sh`](tracks/05_on_policy_distillation/run.sh) | 消除离线蒸馏暴露偏差，以 ~1/10 RLVR 算力注入强教师推理能力 |

详细公式推导与一行级代码差异对比请见 [`docs/01_algorithm_cheatsheet.md`](docs/01_algorithm_cheatsheet.md)。

---

## 仓库目录结构

```text
posttrain-compass/
├── tracks/                              # 五条核心后训练路线（每条路线 = 1 个 run.sh + 1 份 README.md）
│   ├── 01_sft_and_rft/                  # 路线一：监督微调、序列打包与拒绝采样 RFT
│   │   ├── README.md
│   │   └── run.sh
│   ├── 02_preference_alignment/         # 路线二：DPO / IPO / SimPO / ORPO 与在线迭代 DPO
│   │   ├── README.md
│   │   └── run.sh
│   ├── 03_classic_rlhf_ppo_rloo/        # 路线三：经典 PPO-GAE 与无 Critic 基线 RLOO / REINFORCE++
│   │   ├── README.md
│   │   └── run.sh
│   ├── 04_frontier_rlvr/                # 路线四：GRPO / Dr.GRPO / DAPO / GSPO / CISPO (8xH100 & 32xA100)
│   │   ├── README.md
│   │   └── run.sh
│   └── 05_on_policy_distillation/       # 路线五：在线策略蒸馏 OPD 与 OPD+RLVR 混合训练
│       ├── README.md
│       └── run.sh
├── configs/
│   ├── models/                          # Qwen3-1.7B/8B-Base, Qwen2.5-7B, Qwen3-30B-A3B-Base 配置
│   └── experiments/controlled_matrix.yaml
├── src/posttrain_compass/
│   ├── losses/
│   │   ├── kl.py                        # Schulman k1 / k2 / k3 KL 估计器
│   │   ├── sft.py                       # Masked CE SFT 与 FlashAttn Sequence Packing position_ids
│   │   ├── preference.py                # DPO / IPO / SimPO / ORPO 统一实现与似然偏移监控
│   │   └── rl_objectives.py             # PPO / RLOO / REINFORCE++ / GRPO / Dr.GRPO / DAPO / GSPO / CISPO / OPD
│   ├── verifiers/
│   │   └── rewards.py                   # 数学 \boxed{}、Countdown 算术验证器、Soft Overlong 惩罚、无偏 Pass@k
│   └── engine/
│       └── minimal_fsdp_vllm_loop.py    # 单机 8xH100 (4 FSDP2 + 4 vLLM) 极简训推分离主循环
├── eval/
│   ├── run_eval.py                      # 统一评测器（自动计算无偏 Pass@1/8/16 并写入排行榜）
│   ├── serve_models.sh                  # 单卡 80GB 同时部署三基座 / 切换 30B MoE 与 32B Teacher 脚本
│   ├── parallel_probe.py                # 多端口并发探测与 10x8 定量数学基准压测脚本
│   ├── ask_model.py                     # 轻量单题与交互式 REPL 提示词测试工具
│   └── sample_rollouts.jsonl            # 开箱即用的示例采样结果
├── docs/                                # 实操部署笔记、算法全景速查表、六大翻车实验手册、推进路线图
├── results/leaderboard.md               # 控制变量实验总榜
└── tests/                               # 验证器与全部 PyTorch 目标函数梯度/性质单元测试
```

---

## 快速上手（Quickstart）

### 1. 安装环境与运行单元测试
```bash
# 基础安装 + 开发测试依赖
pip install -e ".[dev]"

# 在 GPU 训练节点上安装完整训练与 vLLM 采样环境
pip install -e ".[train,rollout,scale,dev]"

# 验证所有算法 Loss、优势估计器、截断梯度与奖励验证器
pytest -v
```

### 2. 第一步永远先跑 Phase-0 统一评测
```bash
python3 eval/run_eval.py \
  --rollout-jsonl eval/sample_rollouts.jsonl \
  --task math \
  --benchmark-name MATH-500 \
  --run-name 00_qwen3_8b_base \
  --algo Base \
  --no-write-leaderboard
```

### 3. 按路线体验算子冒烟检查（`--smoke`）、配置预检（`--dry-run`）与集群启动（`--launch`）
```bash
# 路线 01：SFT (Sequence Packing) 与 Best-of-N RFT
bash tracks/01_sft_and_rft/run.sh sft --dry-run

# 路线 02：DPO / IPO / SimPO / ORPO / Online DPO
bash tracks/02_preference_alignment/run.sh simpo --dry-run

# 路线 03：经典 PPO-GAE vs RLOO vs REINFORCE++
bash tracks/03_classic_rlhf_ppo_rloo/run.sh rloo --dry-run

# 路线 04：前沿 RLVR 横评（单机 8×H100 切换 grpo | dr_grpo | dapo | gspo | cispo）
bash tracks/04_frontier_rlvr/run.sh dapo --dry-run
# 扩展至 4 机 32×A100 跑 Qwen3-30B-A3B-Base (MoE) GSPO
CLUSTER=32xa100 bash tracks/04_frontier_rlvr/run.sh gspo --dry-run

# 路线 05：On-Policy Distillation (Qwen3-32B 逐 Token 指导 Qwen3-1.7B/8B-Base)
bash tracks/05_on_policy_distillation/run.sh opd --dry-run
```

---

## 核心深度阅读文档
- [Phase-0 实测记录：在一张 80G A100 上跑通 5 个基座模型（显存、速度与真实现象）](docs/00_base_model_deployment_notes.md)
- [路线一实测笔记：15 分钟用 1,500 条数据把 Qwen3-1.7B-Base 从 25% 训到 71.25%](docs/04_track1_sft_experiment_notes.md)
- [算法公式与代码旋钮全景表](docs/01_algorithm_cheatsheet.md)
- [六大经典翻车现场（Failure Modes）消融实验指南](docs/02_failure_modes_cookbook.md)
- [5 周开源节奏与实验排期路线图](docs/03_roadmap_and_publishing_guide.md)
