# PostTrain-Compass 控制变量全局实验总榜（Controlled Leaderboard）

> 所有路线统一锁死同一预训练基座（默认主锚点 `Qwen/Qwen3-8B-Base`），并通过 `eval/run_eval.py` 按完全一致的解码温度（`temperature=0.6, n=16`）自动计算无偏 `Pass@1`、`Pass@16`、平均输出长度与格式合规率。

| Date | Track / Run Name | Base Model | Method | Benchmark | Pass@1 (%) | Pass@16 (%) | Avg Tokens | Format (%) | GPU Hours |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Baseline | `00_base_eval` | `Qwen/Qwen3-8B-Base` | **Base (Zero-Shot)** | MATH-500 | - | - | - | - | 0.0 |
| Route 01 | `01_sft_packed` | `Qwen/Qwen3-8B-Base` | **SFT (Varlen Packed)** | MATH-500 | - | - | - | - | - |
| Route 01 | `01_rft_bo8` | `Qwen/Qwen3-8B-Base` | **Best-of-8 RFT** | MATH-500 | - | - | - | - | - |
| Route 02 | `02_simpo` | `Qwen/Qwen3-8B-Base` | **Offline SimPO (Ref-Free)** | MATH-500 | - | - | - | - | - |
| Route 02 | `02_online_dpo` | `Qwen/Qwen3-8B-Base` | **Online Iterative DPO** | MATH-500 | - | - | - | - | - |
| Route 03 | `03_ppo_gae` | `Qwen/Qwen3-8B-Base` | **PPO (GAE)** | MATH-500 | - | - | - | - | - |
| Route 03 | `03_rloo` | `Qwen/Qwen3-8B-Base` | **RLOO** | MATH-500 | - | - | - | - | - |
| Route 04 | `04_grpo` | `Qwen/Qwen3-8B-Base` | **GRPO** | MATH-500 | - | - | - | - | - |
| Route 04 | `04_dr_grpo` | `Qwen/Qwen3-8B-Base` | **Dr.GRPO** | MATH-500 | - | - | - | - | - |
| Route 04 | `04_dapo` | `Qwen/Qwen3-8B-Base` | **DAPO** | MATH-500 | - | - | - | - | - |
| Route 04 | `04_gspo` | `Qwen/Qwen3-8B-Base` | **GSPO** | MATH-500 | - | - | - | - | - |
| Route 04 | `04_cispo` | `Qwen/Qwen3-8B-Base` | **CISPO** | MATH-500 | - | - | - | - | - |
| Route 05 | `05_opd_distill` | `Qwen/Qwen3-8B-Base` | **On-Policy Distill (OPD)** | MATH-500 | - | - | - | - | - |
| Route 05 | `05_opd_rlvr` | `Qwen/Qwen3-8B-Base` | **OPD + RLVR Hybrid** | MATH-500 | - | - | - | - | - |

---

## Phase-0 已完成实测：五大模型并发探测基准（10-Problem × 8-Rollout R1-Zero Math Probe，`1 × A100-80GB`）

> 详细指令、显存/耗时账本与原始生成案例剖析见 [`docs/00_base_model_deployment_notes.md`](../docs/00_base_model_deployment_notes.md)。

| Date | Model | Role | VRAM (MiB) | Load Time | Throughput (tok/s) | Pass@1 (%) | Pass@8 (%) | Avg Tokens | R1 Format (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-13 | `Qwen/Qwen3-1.7B-Base` | Fast Dev Base (`:8001` Co-hosted) | 11,314 | 2.77s | 687.4 | 25.00 | 80.00 | 439.6 | 0.00 |
| 2026-12-13 | `Qwen/Qwen3-8B-Base` | Primary Anchor Base (`:8002` Co-hosted) | 29,198 | 6.90s | 300.2 | 7.50 | 40.00 | 233.8 | 0.00 |
| 2026-12-13 | `Qwen/Qwen2.5-7B` | Paper Anchor Base (`:8003` Co-hosted) | 27,482 | 13.32s | 752.8 | **70.00** | **100.00** | 241.9 | **91.25** |
| 2026-12-13 | `Qwen/Qwen3-30B-A3B-Base` | MoE Base (`:8004` Solo) | 73,036 | 29.30s | 152.5 | 16.25 | 80.00 | 281.4 | 0.00 |
| 2026-12-13 | `Qwen/Qwen3-32B` | Post-Trained Teacher (`:8005` Solo) | 74,306 | 92.17s | 94.8 | 67.50 | 80.00 | 1150.2 | 8.75 |
| 2026-12-14 | `01_sft_Qwen3-1.7B-Base` *(Step 150)* | **Route 01 SFT** (`1k GSM8K + 500 OT`, 15 min) | 22,660 *(Train)* | - | **1654.9** | **71.25** | **100.00** | 1066.7 | **51.25** |
