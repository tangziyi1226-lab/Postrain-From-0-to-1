# Phase-0 实验报告：单卡 A100-80GB 五大模型部署、系统账本与并行评测深度分析

> **实验环境**：`1 × NVIDIA A100-SXM4-80GB`（81,920 MiB VRAM），CUDA 13.0，`PyTorch 2.14.0+cu130`，`vLLM 0.35.0`（FlashAttention-2 + FlashInfer，本地 NVMe 存储）。  
> **配套脚本**：服务编排 [`eval/serve_models.sh`](../eval/serve_models.sh) | 并行压测与定性探测 [`eval/parallel_probe.py`](../eval/parallel_probe.py) | 单题交互 [`eval/ask_model.py`](../eval/ask_model.py)。

---

## 一、完整复现指令（Commands）

### 1. 模型服务启动与切换
```bash
cd ~/posttrain-compass
source .venv/bin/activate

# 模式 A：单卡同时拉起 3 个 Dense 基座 (:8001 1.7B-Base | :8002 8B-Base | :8003 Qwen2.5-7B)
bash eval/serve_models.sh start-dense
bash eval/serve_models.sh status

# 模式 B：单卡独占拉起 30B-A3B MoE 基座 (:8004)
bash eval/serve_models.sh start-moe

# 模式 C：单卡独占拉起 32B 已后训练推理教师 (:8005)
bash eval/serve_models.sh start-teacher

# 训练前一键释放整张 80GB A100
bash eval/serve_models.sh stop
```

### 2. 多模型并行探测与 10×8 定量基准评测
```bash
# 同时向 :8001, :8002, :8003 三个并存基座并发打入 4 类定性探测 + 10题×8采样数学基准
python eval/parallel_probe.py --ports 8001,8002,8003 --out outputs/probe_dense_parallel.json

# 评测 :8004 (Qwen3-30B-A3B-Base MoE) 与 :8005 (Qwen3-32B Teacher)
python eval/parallel_probe.py --ports 8004 --out outputs/probe_8004_moe.json
python eval/parallel_probe.py --ports 8005 --out outputs/probe_8005_teacher.json
```

### 3. 单题快速交互测试
```bash
# 交互式 REPL（加 --r1 自动套用 R1-Zero <think>/<answer> 模板）
python eval/ask_model.py -p 8002 --r1 -i

# 单行指定风格提示词测试
python eval/ask_model.py -p 8002 "Problem: Solve 3x + 7 = 22. Put the final value in \boxed{}.\nSolution:"
python eval/ask_model.py -p 8002 "问题：法国的首都是哪里？\n回答：巴黎。\n\n问题：为什么大模型后训练里 DPO 比 PPO 更省显存？\n回答："
```

---

## 二、系统开销账本：显存占用、加载耗时与推理吞吐（System Metrics）

以下所有指标均由 `nvidia-smi`、`vLLM EngineCore` 日志与 `eval/parallel_probe.py` 实测采集（开启 `--enforce-eager`）：

| 模型名称 | 架构与词表 | BF16 权重体积 | 权重加载耗时 | 部署模式 (`gpu_mem_util`) | `nvidia-smi` 实测显存 | 单流解码速度 (`T=0`) | 并发吞吐峰值 (`10×8` Batch) | 完整探测总耗时 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-1.7B-Base`** | `Qwen3ForCausalLM` (28L, `151,669`) | `3.21 GiB` | **`2.77 s`** | 三基座并存 `:8001` (`0.14`) | **`11,314 MiB`** | `27.0 ~ 31.1 tok/s` | **`687.4 tok/s`** | `69.2 s` *(三模并发)* |
| **`Qwen/Qwen3-8B-Base`** | `Qwen3ForCausalLM` (36L, `151,669`) | `15.27 GiB` | **`6.90 s`** | 三基座并存 `:8002` (`0.36`) | **`29,198 MiB`** | `24.7 ~ 25.3 tok/s` | **`300.2 tok/s`** | `95.6 s` *(三模并发)* |
| **`Qwen/Qwen2.5-7B`** | `Qwen2ForCausalLM` (28L, `151,665`) | `14.28 GiB` | **`13.32 s`** | 三基座并存 `:8003` (`0.34`) | **`27,482 MiB`** | `23.7 ~ 24.7 tok/s` | **`752.8 tok/s`** | **`44.9 s`** *(三模并发)* |
| **`Qwen/Qwen3-30B-A3B-Base`** | `Qwen3MoeForCausalLM` (48L, 128专家, `151,669`) | `56.88 GiB` | `29.3 s` *(热)* / `85.8 s` *(冷)* | 单卡独占 `:8004` (`0.90`) | **`73,036 MiB`** | `9.9 ~ 11.1 tok/s` | **`152.5 tok/s`** | `218.7 s` |
| **`Qwen/Qwen3-32B`** *(Teacher)* | `Qwen3ForCausalLM` (64L, `151,669`) | `61.03 GiB` | `92.17 s` | 单卡独占 `:8005` (`0.92`) | **`74,306 MiB`** | `14.5 ~ 14.7 tok/s` | `94.8 ~ 111.2 tok/s` *(n=8)* | `1072.4 s` *(长思维链)* |

**系统层关键观察**：
1. **单卡三模型并存的超高利用率**：`1.7B + 8B + 7B` 三个实例在单张 A100-80GB 上共占 **`68,020 MiB / 81,920 MiB`（83%）**；当 `parallel_probe.py` 同时向三个端口打满 `3 × 80 = 240` 条并发轨迹时，整张 A100 聚合生成吞吐高达 **`1,740.4 tokens/s`**，全部三模型在 **95.6 秒** 墙钟时间内同时跑完。
2. **MoE 在单卡 Eager 模式下的访存与算子特征**：`Qwen3-30B-A3B-Base` 虽然每 Token 仅激活 3.3B 参数，但在单请求 `batch=1` 下因未调优默认 `TritonExperts (E=128, N=768)` 算子开销，单流仅 `11.1 tok/s`；一旦切入 `10×8` Continuous Batching，吞吐立刻飙升 **14 倍**至 `152.5 tok/s`。
3. **OPD 词表前提得到严格验证**：全系 `Qwen3`（`1.7B-Base`、`8B-Base`、`30B-A3B-Base`、`32B`）词表均为 **`151,669`**，可直接无损做路线五逐 Token 在线策略蒸馏；`Qwen2.5-7B` 词表为 `151,665`，不可与 `Qwen3-32B` 直接跨代对齐 Token ID。

---

## 三、五模型控制变量评测总表（10 题 × 8 采样 R1-Zero 数学基准）

测试题库覆盖线性方程、平均速度陷阱题、容斥原理、模幂同余（$2^{100}\bmod 7$）、排列组合不相邻计数、约数和、韦达定理三次方和、直角三角形内切圆半径、双骰子分数概率与高斯求和共 10 题，每题 `temperature=0.6, n=8, max_tokens=1536`：

| 模型 | 角色定位 | `Pass@1 (%)` | `Pass@8 (%)` | 严格 R1 标签率 `Format (%)` | 平均生成长度 (`Avg Tokens`) | 单题韦达定理 ($r^3+s^3=154$) 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-1.7B-Base`** | 快速验证小基座 | `25.00%` | **`80.00%`** | `0.00%` | `439.6` | `9.82 s` (`293 tok`) |
| **`Qwen/Qwen3-8B-Base`** | 主力纯预训练基座 | `7.50%` | `40.00%` | `0.00%` | `233.8` | `15.29 s` (`384 tok`, 未停) |
| **`Qwen/Qwen3-30B-A3B-Base`** | MoE 纯预训练基座 | `16.25%` | **`80.00%`** | `0.00%` | `281.4` | `23.27 s` (`257 tok`) |
| **`Qwen/Qwen2.5-7B`** | 论文对齐基座 | **`70.00%`** | **`100.00%`** | **`91.25%`** | `241.9` | **`4.77 s` (`118 tok`)** |
| **`Qwen/Qwen3-32B`** | 已后训练推理 Teacher | **`67.50%`** | **`80.00%`** | `8.75%` *(原生格式差异)* | **`1150.2`** | `22.12 s` (`320 tok`) |

---

## 四、四大核心实测现象与后训练机理剖析（Findings & Analysis）

### 现象 1：`Pass@8 = 80%` vs `Pass@1 = 7.5% ~ 25%` 的巨大剪刀差——预训练基座「会算但拿不到分」
查看原始生成文本可以发现一个极具启发性的事实：**`Qwen3-8B-Base` 和 `Qwen3-30B-A3B-Base` 绝大多数时候数学推导完全正确，却在自动验证器上丢了分！**

- 以平均速度陷阱题（真值 `100`）为例，`Qwen3-8B-Base` 的真实输出为：
  ```text
  <think> To find the average speed, we need to find the total distance traveled and the total time taken.
  First, let's convert 30 minutes = 0.5 hours.
  120 km + 80 km = 200 km ... 200 km / 2 hours = 100 km/h
  <answer>100 km/h</answer>
  ```
  它完美避开了「直接对两段速度求算术平均」的陷阱并算出了 `100 km/h`，但同时犯了两个纯格式错误：① 漏写了闭合标签 `</think>`（导致 `r1_format_ok = 0.0%`）；② 没有遵照指令把纯数字放进 `\boxed{100}`，而是写了带单位的 `<answer>100 km/h</answer>`！
- 同样在韦达定理题（真值 `154`）上，`Qwen3-30B-A3B-Base` 一步不差算出了 `r^3 + s^3 = 7(31 - 9) = 7*22 = 154. Therefore, the value of r^3 + s^3 is 154.`，仅仅因为末尾没加 `\boxed{}` 被判 `0` 分；而在 8 次随机采样（`Pass@8`）中只要有 1 次碰巧带上了 `\boxed{154}`，`Pass@8` 就直接跳到了 **`80.0%`**！
- **反观 `Qwen2.5-7B`**：零样本下对 Prompt 中示例标签 `<think>...</think> <answer>...\boxed{}...</answer>` 的指令跟随率高达 **`91.25%`**，直接跑出 **`Pass@1 = 70.0%, Pass@8 = 100.0%`**。这直观解释了为什么早期 R1-Zero 论文偏爱 `Qwen2.5-7B` 直接冷启动 RL，而对 `Qwen3-*-Base` 做后训练时，先跑几百步 **路线一（SFT 格式冷启动）** 或在 **路线四（RLVR）** 早期给 `0.1` 的格式奖励，就能瞬间释放出隐藏在 `Pass@8` 里的巨大潜能。

### 现象 2：纯 `-Base` 模型被当场抓拍的三类典型未对齐退化（Degeneracies）
在贪心解码（`temperature=0`）定性探测中，四个纯预训练基座暴露出了教科书级的未对齐特征：
1. **贪心复读死循环（Repetition Loop）**：在中文 1-Shot 问答中，`Qwen3-30B-A3B-Base` 陷入句式死锁直至撞上长度上限（`finish=length`）：
   > *"在计算损失函数时，DPO 只需要计算一个损失函数，而 PPO 需要计算两个损失函数。因此，DPO 只需要计算一个损失函数，而 PPO 需要计算两个损失函数。因此，DPO 只需要计算一个损失函数……"*
2. **答完不吐 `EOS`、无限续写题解或附赠代码**：`Qwen3-8B-Base` 在第 3 行就已经算出 `Therefore, the final value is \boxed{154}.`，但因为没有经过 SFT 对话终止符训练，紧接着又另起一段从头把题目复述讲解了一遍，直到耗尽 `384` 个 Token 被截断。
3. **预训练语料碎片泄露**：`Qwen3-1.7B-Base` 在 `<think>` 后直接照抄了 Prompt 里的占位词并蹦出代码语料残片：`<think> reasoning process here .waitKey: ibraries, and the final answer is \boxed{100} km/h.`。

### 现象 3：已后训练 `Qwen3-32B` 的长思维链自检与「原生标签先验冲突」
- **内生反思行为与 Token 开销**：在同样的 10 道数学题上，已后训练的 `Qwen3-32B` 平均生成长度达 **`1,150.2 Tokens`**（是基座模型的 **4～5 倍**）。在平均速度题中，它花费 `742 Tokens`（耗时 `51.3s`）自发进行单位检查：
  > *"`<think>` Okay, let's see... First part: 120 km in 1.5 hours. Second part: 80 km in 30 minutes. **Wait, the times are given in different units.** The first is in hours, the second in minutes. I need to convert everything..."*
- **为什么强模型的 `r1_format_ok` 只有 `8.75%`？** 查看原始输出结尾真相大白：`Qwen3-32B` 在原生后训练中被固化为「`</think>` 之后先写面向用户的完整 LaTeX 解答摘要，最后再附 `<answer> \boxed{100} </answer>`」——因为 `</think>` 和 `<answer>` 中间插了一段正文，触发了严格紧邻正则 `</think>\s*<answer>` 的拒判。这提醒我们在 **路线五（OPD）** 或跨模型评测时，**验证器与模板必须匹配模型原生的推理段分隔约定**。

### 现象 4：领域概念幻觉 vs 代码补全的强先验差异
- **后训练专业概念问答（中文 1-Shot）**：问及 *“为什么 DPO 通常比 PPO 更省显存？”* 时，`1.7B-Base` 编造了 *“DPO 使用了更少的梯度更新次数”*，`Qwen2.5-7B` 混淆成了 *“只在每个时间步计算 KL”*；唯有 `Qwen3-32B` 准确指出了 **PPO 需同时维护策略网络、价值网络（Critic）以及重要性采样旧策略开销**。
- **Python 算法代码补全（`O(n log n)` 最长递增子序列）**：与开放问答不同，**全部 5 个模型（上至 `32B`，下至仅 `3.2 GiB` 的 `Qwen3-1.7B-Base`）100% 一次性正确写出 `tails` 数组 + `bisect.bisect_left` 二分耐心排序实现**（`1.7B-Base` 仅用 `4.18s` / `130 tokens`）。说明现代预训练基座的经典算法代码先验极度扎实，在代码 RLVR 中无需过多 SFT 即可直接通过单元测试奖励激发能力。
