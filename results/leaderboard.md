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
