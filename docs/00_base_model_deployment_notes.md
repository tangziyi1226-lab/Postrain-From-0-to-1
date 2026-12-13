# Phase-0 实操笔记：单卡 A100-80GB 部署五大开源基座与提示词测试指南

> 本文档记录在开发机（`1 × NVIDIA A100-SXM4-80GB`，CUDA 13.0，`vLLM 0.35.0`）上部署本仓库全部 5 个核心开源模型的显存账本、服务切换命令以及预训练 `-Base` 模型的提示词测试方法。配套服务脚本见 [`eval/serve_models.sh`](../eval/serve_models.sh)。

---

## 一、五大模型实测规格与显存账本（`1 × A100-80GB`）

所有权重统一存放在本地高速 NVMe 盘（`HF_HOME=/scratch/$USER/hf_cache`，并在 `/scratch/$USER/models/` 下建立清晰软链，总磁盘占用约 **150.5 GiB**）：

| 模型名称 | 架构类名 (`architectures`) | 词表大小 | BF16 权重体积 | 部署模式与端口 | A100-80GB 实测显存占用 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `Qwen/Qwen3-1.7B-Base` | `Qwen3ForCausalLM` (28 层) | `151,669` | `3.20 GiB` | **三基座并存** `:8001` (`mem=0.14`) | `11,314 MiB` |
| `Qwen/Qwen3-8B-Base` | `Qwen3ForCausalLM` (36 层) | `151,669` | `15.26 GiB` | **三基座并存** `:8002` (`mem=0.36`) | `29,198 MiB` |
| `Qwen/Qwen2.5-7B` | `Qwen2ForCausalLM` (28 层) | `151,665` | `14.19 GiB` | **三基座并存** `:8003` (`mem=0.34`) | `27,482 MiB` |
| `Qwen/Qwen3-30B-A3B-Base` | `Qwen3MoeForCausalLM` (48 层, 128 专家 `TritonExperts`) | `151,669` | `56.87 GiB` | **单卡独占** `:8004` (`mem=0.90`) | `73,036 MiB` |
| `Qwen/Qwen3-32B` | `Qwen3ForCausalLM` (OPD Teacher) | `151,669` | `61.02 GiB` | **单卡独占** `:8005` (`mem=0.92`) | 权重 `61.02 GiB` + KV Cache（共 `~75 GiB`） |

**关键工程细节**：
1. **为什么单张 80GB 卡能同时跑起 `1.7B + 8B + 7B` 三个 vLLM 实例？**
   - 三个模型 BF16 权重合计仅 `32.65 GiB`，开启 `--enforce-eager` 跳过多进程重复的 CUDA Graph 显存预留（每实例可省 `2~3 GiB`），按 `0.14 + 0.36 + 0.34` 顺序启动后，`nvidia-smi` 实测总显存稳定在 **`68,020 MiB / 81,920 MiB`**，剩余近 `14 GiB` 安全余量，非常适合同一道题同时向三个基座发请求做对照评测。
2. **Qwen3 全尺寸词表 100% 对齐（`vocab=151,669`）**：
   - 实测验证 `Qwen3-1.7B-Base`、`Qwen3-8B-Base`、`Qwen3-30B-A3B-Base` 与 `Qwen3-32B` 词表完全一致，这意味着做 **路线五（On-Policy Distillation）** 时学生采样的 Token ID 序列可直接喂给 `Qwen3-32B` 前向算 `teacher_logps`，零重分词损耗；而 `Qwen2.5-7B` 词表为 `151,665`，不能与 `Qwen3-32B` 跨代直接做逐 Token OPD。

---

## 二、标准手敲操作流（Step-by-Step CLI）

### 1. 登录开发机并检查三个并存基座状态
```bash
ssh <your-gpu-dev-host>
```
等终端提示符切换为远端机器后，再执行：
```bash
cd ~/posttrain-compass
source .venv/bin/activate
bash eval/serve_models.sh status
```
预期输出：
```text
=== GPU Memory Status ===
index, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA A100-SXM4-80GB, 68020 MiB, 81920 MiB, 0 %
=== Active vLLM Endpoints ===
  [UP]   http://127.0.0.1:8001/v1  ->  Qwen/Qwen3-1.7B-Base
  [UP]   http://127.0.0.1:8002/v1  ->  Qwen/Qwen3-8B-Base
  [UP]   http://127.0.0.1:8003/v1  ->  Qwen/Qwen2.5-7B
  [DOWN] http://127.0.0.1:8004/v1
  [DOWN] http://127.0.0.1:8005/v1
```

### 2. 模式切换命令
```bash
# 启动三个 Dense 基座并存 (:8001 / :8002 / :8003)
bash eval/serve_models.sh start-dense

# 切换到 30B-A3B MoE 模型 (:8004)
bash eval/serve_models.sh start-moe

# 切换到 32B Teacher 模型 (:8005)
bash eval/serve_models.sh start-teacher

# 训练前一键关停所有推理进程，腾空 80GB 显存
bash eval/serve_models.sh stop
```

---

## 三、如何给预训练 `-Base` 与推理模型设计测试 Prompt

纯预训练 `-Base` 模型本质是**文档续写器（Document Completer）**，尚未绑定 Chat 模板；给它不同结构的上文，会触发截然不同的补全行为：

### 1. 标准数学分步推导模板（`Problem / Solution` 结构 + `stop` 截断）
给 `-Base` 模型测数学题时，用清晰的 `Problem: ... \nSolution:` 引导，并设置 `"stop": ["\nProblem:"]` 防止它答完一道题后自己接着编下一道题：
```bash
curl -s http://127.0.0.1:8002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B-Base",
    "prompt": "Problem: A store sells notebooks for 4 dollars each and pens for 1.5 dollars each. Alice buys 5 notebooks and 6 pens. How much does she spend in total? Put your final answer in \\boxed{}.\nSolution:",
    "max_tokens": 256,
    "temperature": 0.0,
    "stop": ["\nProblem:"]
  }' | python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["text"])'
```

### 2. R1-Zero 思维链引导模板（观察零样本 `<think>` 遵循能力）
这也是路线四（RLVR）训练前测试基座初始格式合规率的标准 Prompt：
```bash
curl -s http://127.0.0.1:8002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B-Base",
    "prompt": "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively.\nUser: Solve 3x + 7 = 22. Put the final value inside \\boxed{}.\nAssistant: <think>",
    "max_tokens": 256,
    "temperature": 0.6,
    "stop": ["</answer>", "\nUser:"]
  }' | python3 -c 'import sys,json; print("<think>" + json.load(sys.stdin)["choices"][0]["text"] + "</answer>")'
```

### 3. 代码续写与 Few-Shot 问答模板
- **代码补全**：直接输入函数签名与 Docstring（例如 `"def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target or -1.\"\"\"\n"`），设 `"stop": ["\ndef ", "\n\n\n"]`。
- **中文 Few-Shot 问答**：给 1～2 个 `问题：...\n回答：...\n\n` 示例后再接新问题，`-Base` 模型会严格对齐示例格式作答。
