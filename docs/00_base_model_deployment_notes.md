# Phase-0 实操笔记：单卡 A100-80GB 部署五大开源基座与采样排坑记录

> 本文档记录在开发机（`1 × NVIDIA A100-SXM4-80GB`，CUDA 13.0，`vLLM 0.35.0`）上一次性拉齐并部署本仓库全部 5 个核心开源模型的真实参数、显存账本、在线补全现象与终端踩坑复盘。配套服务脚本见 [`eval/serve_models.sh`](../eval/serve_models.sh)。

---

## 一、五大模型实测规格与显存账本（`1 × A100-80GB`）

所有权重统一存放在本地高速 NVMe 盘（`HF_HOME=/scratch/$USER/hf_cache`，并在 `/scratch/$USER/models/` 下建立清晰软链，总磁盘占用约 **150.5 GiB**）：

| 模型名称 | 架构类名 (`architectures`) | 词表大小 | BF16 权重体积 | 部署模式与端口 | A100-80GB 实测显存占用 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `Qwen/Qwen3-1.7B-Base` | `Qwen3ForCausalLM` (28 层) | `151,669` | `3.20 GiB` | **三基座并存** `:8001` (`mem=0.14`) | `11,314 MiB` |
| `Qwen/Qwen3-8B-Base` | `Qwen3ForCausalLM` (36 层) | `151,669` | `15.26 GiB` | **三基座并存** `:8002` (`mem=0.36`) | `29,198 MiB` |
| `Qwen/Qwen2.5-7B` | `Qwen2ForCausalLM` (28 层) | `151,665` | `14.19 GiB` | **三基座并存** `:8003` (`mem=0.34`) | `27,482 MiB` |
| `Qwen/Qwen3-30B-A3B-Base` | `Qwen3MoeForCausalLM` (48 层, 128 专家 `TritonExperts`) | `151,669` | `56.87 GiB` | **单卡独占** `:8004` (`mem=0.90`) | 权重 `56.88 GiB` + KV Cache（共 `~73 GiB`） |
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

### 2. 在线推理冒烟请求与切换大模型
```bash
curl -s http://127.0.0.1:8001/v1/completions -H "Content-Type: application/json" -d '{"model":"Qwen/Qwen3-1.7B-Base","prompt":"14 / 28 = \\boxed{","max_tokens":16,"temperature":0}'; echo

curl -s http://127.0.0.1:8002/v1/completions -H "Content-Type: application/json" -d '{"model":"Qwen/Qwen3-8B-Base","prompt":"Problem: 5*4 + 6*1.5 = ?\nSolution: Let us calculate step by step.","max_tokens":128,"temperature":0}'; echo

# 切换到 30B-A3B MoE 模型（首次启动会编译 48 层 TritonExperts 融合算子，约需 2 分钟）
bash eval/serve_models.sh start-moe

# 训练前一键关停所有推理进程，腾空全部 80GB 显存
bash eval/serve_models.sh stop
```

---

## 三、真实实操现象与踩坑复盘（Troubleshooting Notes）

### 现象 1：为什么给纯 `-Base` 模型喂 `"Solve: 5*4 + 6*1.5 = \\boxed{"` 会吐出 `"?} To solve..."`？
在实测 `/v1/completions`（`max_tokens=16`）时，观察到了非常典型的预训练基座续写差异：
- **请求 `Qwen3-1.7B-Base`**（Prompt: `"14 / 28 = \\boxed{"`）：
  ```json
  {"text": "0.5}$.", "finish_reason": "stop", "completion_tokens": 6}
  ```
  直接补全了数值并闭合括号停下。
- **请求 `Qwen3-8B-Base` 与 `Qwen2.5-7B`**（Prompt: `"Solve: 5*4 + 6*1.5 = \\boxed{"`）：
  ```json
  {"text": "?} To solve the expression \\(5 \\times 4 + 6 \\", "finish_reason": "length", "completion_tokens": 16}
  ```
- **原因剖析**：纯预训练 `-Base` 权重是在海量数学网页、LaTeX 讲义和试卷语料上做 Next-Token Prediction 训练出来的，没有经过聊天轮次微调。当开头出现动词 `"Solve: ... = \boxed{"` 时，模型高概率将其识别为**试卷题干里的填空框 `\boxed{?}`**，于是先补全 `?}` 结束题干，紧接着自发开启 `"To solve the expression..."` 的分步解答！因为 `max_tokens` 只设了 `16`，推导刚写一半就被 `finish_reason: "length"` 截断了。
- **正确姿势**：评测 `-Base` 预训练模型时，**不要把半截 `\boxed{` 塞在题干末尾强行截断续写**，而应给出清晰的题目-解答分隔（如 R1-Zero System Prompt 或 `Problem: ...\nSolution:`）并留足 `max_tokens >= 512`，模型会在完整推导末尾自然输出 `\boxed{29}`。

### 现象 2：SSH 与本地终端混敲的三类高频报错
1. **`ssh host` 与后续 `cd` / `source` 多行一次性粘贴导致目录错位**：
   - 若在 SSH 握手完成前把多行命令一次性粘进本地终端，后续行可能未能进入远端 Shell（甚至在退出 SSH 后落回本地机器执行，报 `cd: no such file or directory`），导致远端仍停留在 `$HOME` 目录而找不到项目脚本。**务必先单独执行 `ssh <host>`，看到远端提示符后再粘贴后续命令。**
2. **在本地终端直连 `127.0.0.1:8001` 报 `Connection refused`**：
   - `vLLM` 默认绑定在远端 GPU 机的 `127.0.0.1`。若希望在本地笔记本直接 `curl` 或挂载本地评测脚本访问，登录时加上端口转发即可：
     ```bash
     ssh -L 8001:127.0.0.1:8001 -L 8002:127.0.0.1:8002 -L 8003:127.0.0.1:8003 <your-gpu-dev-host>
     ```
3. **macOS `zsh` 粘贴中文带括号注释报 `zsh: unknown file attribute: 8`**：
   - macOS 默认交互式 `zsh` 未开启 `INTERACTIVE_COMMENTS`，粘贴 `# 测模型 (8001)` 时会把 `#` 当普通命令、把 `(8001)` 当作 zsh 文件通配修饰符解析而报错。可在本地 `~/.zshrc` 中加一行 `setopt INTERACTIVE_COMMENTS` 永久解决。

### 现象 3：首次启动 `Qwen3-30B-A3B-Base` 时卡在 `59404 MiB` 约 1～2 分钟
- 查看日志可见 `Loading weights took 84.08 seconds` 且 `moe | 48 | TritonExperts`，并提示 `Using default MoE config... E=128,N=768`。首次在特定卡型（如 A100-SXM4-80GB + CUDA 13）上加载 Qwen3 MoE 或首次触发 `FlashInfer` 采样器时，底层会即时编译（JIT）Triton / CUDA Kernel 并写入 `~/.triton` 与 `~/.cache/flashinfer`；编译完成后后续重启仅需读取缓存。
