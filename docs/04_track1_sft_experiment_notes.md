# 路线一实测笔记：15 分钟用 1,500 条数据把 `Qwen3-1.7B-Base` 从 25% 训到 71.25%

> **实验机器**：单张 `NVIDIA A100-SXM4-80GB`（只用了 **22.1 GB** 显存，连一张 24G 消费级显卡都能跑）  
> **训练时长**：150 步总耗时 **14 分 51 秒**（含 7 次随堂考试；纯训练本身不到 3 分钟）  
> **涉及脚本**：造数据 [`tracks/01_sft_and_rft/prepare_sft_data.py`](../tracks/01_sft_and_rft/prepare_sft_data.py) | 边训边看 [`tracks/01_sft_and_rft/train_sft_live.py`](../tracks/01_sft_and_rft/train_sft_live.py) | 实时看板 [`eval/live_dashboard.py`](../eval/live_dashboard.py)  
> **原始日志归档**：[`results/track1_sft/live_train_state.json`](../results/track1_sft/live_train_state.json) | [`results/track1_sft/probe_01_sft_1_7b.json`](../results/track1_sft/probe_01_sft_1_7b.json)

在 Phase-0 摸底时，我们发现纯预训练的 `Qwen3-1.7B-Base` 有三大毛病：**不会关 `</think>` 标签（格式率 `0%`）、开头蹦 `.waitKey` 代码乱码、答完不刹车**。这一轮我们就用最简单的 SFT（监督微调），看看只喂 1,500 道题、训 150 步会发生什么变化——中间还抓到了一个特别有意思的**「随堂考假性暴跌」乌龙**。

---

## 一、实验配置与执行命令（Configuration & Commands）

### 1. 训练配置一览表

| 配置项 | 实际取值 | 大白话说明 |
| :--- | :--- | :--- |
| **起点基座模型** | `Qwen/Qwen3-1.7B-Base` | 纯预训练权重，没做过任何对话或指令微调 |
| **训练教材配比** | **共 1,500 条**（`1,000` 条 GSM8K + `500` 条 OpenThoughts） | GSM8K 教它简明步骤；OpenThoughts（DeepSeek-R1 蒸馏轨迹）教它慢下来验算反思 |
| **目标统一格式** | `<think>\n思考过程\n</think>\n<answer>\boxed{得数}</answer><|endoftext|>` | 只对 `Assistant:` 后面的回答和末尾结束符算误差，题目部分全打 `-100` 忽略 |
| **序列截断过滤** | `max_seq_len = 1280` | 超过 1280 词的超长题直接跳过不训，**绝不腰斩截断**（否则会把末尾 `</answer>` 和结束符切掉，把模型教成半截话） |
| **批大小与步数** | `micro_batch=4` × `grad_accum=4` = **每步 16 道题**，共 **150 步** | 150 步一共看了 `2,400` 道题次（约合 1.8 轮），每步平均有效回答词数约 `4,000 ~ 6,300` 词 |
| **损失归一化** | `compute_sft_loss(..., reduction="token_mean")` | 按整批总词数求平均，防止短题权重过大 |
| **学习率与精度** | `lr = 2e-5`（前 15 步预热 + 余弦退火），`BF16` + 梯度检查点 | **实测峰值显存仅 `22.13 GB`** |

### 2. 手敲复现命令
```bash
# 1. 登录并绑定 6006 可视化网页端口
ssh -L 6006:127.0.0.1:6006 <your-gpu-dev-host>

# 2. 关掉推理进程腾显存，流式生成 1,500 条教材（约 20 秒）
cd ~/posttrain-compass && source .venv/bin/activate
bash eval/serve_models.sh stop
python tracks/01_sft_and_rft/prepare_sft_data.py --gsm8k-count 1000 --openthoughts-count 500 --out data/sft_math_1500.jsonl

# 3. 启动实时可视化 SFT 训练（同时浏览器打开 http://localhost:6006 看曲线和做题直播）
python tracks/01_sft_and_rft/train_sft_live.py --model /scratch/$USER/models/Qwen3-1.7B-Base --steps 150 --eval-every 25

# 4. 训完后用 vLLM 按 Phase-0 完全一致的标准考场（max_tokens=1536, 10题×8遍）正式复测
python eval/parallel_probe.py --ports 8011 --out outputs/probe_01_sft_1_7b.json
```

---

## 二、训练结果：从「随堂考假跌惊魂」到「正式考场暴涨近 3 倍」

### 1. 训练误差（SFT Loss）变化：稳步收敛
| 训练步数 | Step 1 | Step 15 | Step 25 | Step 50 | Step 75 | Step 100 | Step 150 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT Loss** | `0.7879` | `0.7587` | `0.5824` | `0.5955` | `0.5448` | `0.5105` | **`0.4340`** |
| **梯度范数 (`grad_norm`)** | `10.69` | `4.38` | `3.77` | `4.22` | `3.14` | `3.08` | **`2.64`** |

### 2. 第一幕悬念：为什么 `:6006` 随堂考曲线看起来“越训越差”？
在训练过程中，盯着 `:6006` 监控台看每 25 步的随堂小测验时，出现了一条特别反直觉的曲线：

| 随堂考节点 *(当时设了 `max_new_tokens=512`)* | Step 0 (训前) | Step 25 | Step 50 | Step 75 | Step 100 | Step 150 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **随堂考 `Pass@1`** | `22.5%` | `17.5%` | `15.0%` | `15.0%` | `10.0%` | `7.5%` *(？看似暴跌)* |
| **平均答题词数 (`Avg Tokens`)** | `298.4 词` | `398.1 词` | `483.1 词` | `489.8 词` | `484.1 词` | **`493.9 词` *(顶满 512 上限！)*** |

**把监控台底部的做题原话点开一看，当场破案：**
- 模型根本不是变笨了，而是**太听话了**——它把教材里那 500 条 `OpenThoughts`（DeepSeek-R1 风格长反思）学到了骨子里，养成了一边做题一边碎碎念自检（`"Wait, let me double-check..."`）的习惯，做一道题平均要写 **800～1,100 个词**；
- 而第一版随堂考为了贪快，把答题纸长度死卡在了 **`max_new_tokens = 512` 词**！
- 看 Step 150 考韦达定理的原话：模型在第 350 个词时其实早就一字不差算出了 `r^3 + s^3 = 7 * 22 = 154`，接着它写了一句 `"Wait, let me double-check my steps to make sure I didn't make any mistakes..."` 开始从头验算，结果刚验算到第 **511 个词**，时间到被强行收卷了，最后那句 `</think><answer>\boxed{154}</answer>` 没来得及写出来，白白被判了 0 分！

### 3. 第二幕真相：放回 Phase-0 同标准考场（`max_tokens=1536`）正式复测
把训好的 `checkpoints/01_sft_Qwen3-1.7B-Base` 挂上 `vLLM`，用和训练前**一模一样**的评测脚本 `eval/parallel_probe.py`（`max_tokens=1536`，10 道数学题 × 每题 8 遍）重考，真实成绩单直接起飞：

| 对比阶段（同一 `Qwen3-1.7B-Base`） | `Pass@1` (一次做对率) | `Pass@8` (8次至少对1次) | 严格 R1 格式率 `Format (%)` | 平均答题长度 | 并发生成速度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **训练前（Phase-0 纯基座）** | `25.00%` | `80.00%` | `0.00%` | `439.6 词` | `687.4 词/秒` |
| **SFT 150 步后（仅 15 分钟）** | **`71.25%` (+46.25% ↑)** | **`100.00%` (+20.0% ↑)** | **`51.25%` (+51.25% ↑)** | `1,066.7 词` | **`1,654.9 词/秒`** |
| *参考对比：未微调 `Qwen2.5-7B` (大4倍)* | *`70.00%`* | *`100.00%`* | *`91.25%`* | *`241.9 词`* | *`752.8 词/秒`* |
| *参考对比：`Qwen3-32B` 老师 (大18倍)* | *`67.50%`* | *`80.00%`* | *`8.75%`* | *`1,150.2 词`* | *`94.8 词/秒`* |

> **注**：我们已经同步把 `train_sft_live.py` 里随堂考的默认 `max_new_tokens` 从 `512` 调大到了 `1280`，以后在 `:6006` 面板上实时看也不会再被字数墙误杀了。

---

## 三、肉眼看进化：同一道火车速度题在 Step 0 → Step 25 → Step 150 的原话对比

**原题**：火车前 1.5 小时跑了 120 km，后 30 分钟跑了 80 km，求全程平均速度？（标准答案：`\boxed{100}`，常见陷阱是直接把两段速度 80 和 160 求平均算成 120）

### 1. Step 0（训练前纯基座）：直接卡死在代码乱码复读机
```text
<think>reasoning process here .waitKey
.waitKey
.waitKey
...（连着复读了 250 多遍 .waitKey 直到字数耗尽，0 分）
```

### 2. Step 25（刚训 25 步 / 约 1.5 分钟）：改掉了乱码、算对了数，但还没学会填卡和闭嘴
```text
<think>The train travels 120 km in 1.5 hours, so its speed is 120/1.5 = 80 km/h.
The train travels 80 km in 30 minutes, so its speed is 80/0.5 = 160 km/h.
The total distance traveled is 120 + 80 = 200 km.
The total time taken is 1.5 + 0.5 = 2 hours.
The average speed is 200/2 = 100 km/h.
The answer is 100
...（算完没写 </think> 和 \boxed{}，自己又莫名其妙编了一道“西安到北京高铁票价”的新题接着做）
```

### 3. Step 150（训完 150 步）：不仅格式严丝合缝，还学会了「主动识别出题人陷阱」！
```text
<think>
Okay, let's see. I need to find the average speed of a train that travels two different distances in different times...
First, convert 30 minutes to 0.5 hours. Total distance = 120 + 80 = 200 km. Total time = 1.5 + 0.5 = 2 hours.
...
Wait: if someone did 120/1.5 = 80, 80/0.5 = 160, average is (80+160)/2 = 120.
But that's the average of the two speeds, not the average speed over the entire trip!
The correct average speed is 200/2 = 100. So, the answer is 100 km/h. I think that's solid.
</think>
<answer>\boxed{100}</answer>
```
看倒数第四行——这个只有 **1.7B 参数**的小模型，在只看了 500 条长反思样本后，居然自己把 `(80+160)/2 = 120` 这个经典错法拎出来批判了一顿（*“那是两段速度的平均，不是全程的平均速度！”*），然后干干净净关上 `</think>`、填好 `<answer>\boxed{100}</answer>` 并立刻停笔！

---

## 四、本轮实验的 4 条实在结论（自然引出下一站）

1. **SFT 冷启动的性价比高得惊人**：只用了 **1,500 条数据 + 单卡 22G 显存 + 15 分钟**，就把 `1.7B` 小基座的一次做对率从 **`25.0%` 拉到了 `71.25%`**，10 道题的 `Pass@8` 更是达到了 **`100%`**，连之前瞎续写代码乱码和不刹车的毛病也一并治好了。
2. **混入少量长思维链数据，会立刻改变模型的“说话长度分布”**：哪怕长反思数据只占 1/3（500 条 OpenThoughts vs 1,000 条短 GSM8K），模型也会迅速倾向于生成 1,000 词左右的长思考链。因此**评测长思维链模型时，答题上限 `max_tokens` 至少要给到 `1536 ~ 4096`**，给 512 词就会出现“题早算对了、死在验算没写完”的假性低分。
3. **发现了 SFT 留下的新痛点——「简单题也过度验算（话痨）」**：虽然 `Pass@1` 涨到了 `71.25%`，但格式率停在 `51.25%`——去翻剩下的卷子发现，有些题它翻来覆去验算了三四遍，连 `1,536` 个词都没刹住车！这是因为 **SFT 只是死板地模仿老师的语气，它自己并不知道“写太长撞上长度上限会拿 0 分”**。
4. **下一步怎么治它的“过度啰嗦”并继续提分？**  
   现在我们手里已经有了一个会思考、懂格式的 `checkpoints/01_sft_Qwen3-1.7B-Base`，接下来两条路都能直接拿它接着训：
   - **去路线二（DPO / SimPO 偏好对齐）**：同一道题让它写 4 遍，挑「又短又对、格式完整」的当正样本 $y_w$，「啰嗦超长或算错」的当负样本 $y_l$，专门治话痨和漏标签；
   - **去路线四（GRPO / Dr.GRPO / DAPO 强化学习）**：直接上真刀真枪的强化学习——超长没写完 `\boxed{}` 直接给 `0` 分（或者加 `soft_overlong_penalty` 超长扣分），逼着它自己学会“简单题干脆收尾、难题再深入验算”！
