"""Single-GPU Live-Visualized SFT Trainer for Route 01 (with :6006 Web Dashboard).

Trains Qwen3-1.7B-Base (or Qwen3-8B-Base) on 1,500 R1-formatted math reasoning examples using
`compute_sft_loss(reduction="token_mean")` from `posttrain_compass.losses.sft`, while streaming
real-time Loss, Pass@1, Pass@4, R1 Format%, Avg Tokens, and side-by-side generation diffs to
http://127.0.0.1:6006.

Usage:
    python tracks/01_sft_and_rft/train_sft_live.py \
        --model /scratch/$USER/models/Qwen3-1.7B-Base \
        --data-jsonl data/sft_math_1500.jsonl \
        --steps 150 \
        --eval-every 25
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.parallel_probe import MATH_MINI_BENCH
from posttrain_compass.losses.sft import compute_sft_loss
from posttrain_compass.verifiers.rewards import (
    compute_pass_at_k,
    verify_format_tags,
    verify_math_answer,
)

SYSTEM_INSTRUCTION = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves "
    "it. The assistant first thinks about the reasoning process in the mind and then provides the "
    "user with the answer. The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. Put your final mathematical value inside \\boxed{}."
)

SHOWCASE_PROBLEMS = [
    (
        "题 1：火车平均速度陷阱题",
        "A train travels 120 km in 1.5 hours, and then 80 km in 30 minutes. What is its average speed in km/h for the entire trip?",
        "100",
    ),
    (
        "题 2：韦达定理 (r³+s³=154)",
        "Let r and s be the roots of x^2 - 7x + 9 = 0. Compute r^3 + s^3.",
        "154",
    ),
]


class BatchStopOnAnswer(StoppingCriteria):
    """Stop batched generation early once every sequence has emitted </answer>, \nUser:, or EOS."""

    def __init__(self, tokenizer, prompt_len: int, eos_id: int) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_id = eos_id
        self.done = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        bsz = input_ids.size(0)
        if self.done is None or len(self.done) != bsz:
            self.done = [False] * bsz

        for i in range(bsz):
            if self.done[i]:
                continue
            gen_ids = input_ids[i, self.prompt_len :]
            if gen_ids.numel() == 0:
                continue
            if int(gen_ids[-1].item()) == self.eos_id:
                self.done[i] = True
                continue
            # Check only recent tail tokens to keep per-step overhead negligible
            tail_ids = gen_ids[-12:].tolist()
            tail_txt = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
            if "</answer>" in tail_txt or "\nUser:" in tail_txt:
                self.done[i] = True
        return all(self.done)


def _truncate_generated(text: str, eos_str: str) -> tuple[str, bool]:
    """Trim text cleanly at EOS, </answer>, or next-turn \nUser: and report if stopped cleanly."""
    stopped_cleanly = False
    if eos_str and eos_str in text:
        text = text.split(eos_str, 1)[0]
        stopped_cleanly = True
    if "\nUser:" in text:
        text = text.split("\nUser:", 1)[0]
        stopped_cleanly = True
    if "</answer>" in text:
        idx = text.find("</answer>") + len("</answer>")
        text = text[:idx]
        stopped_cleanly = True
    return text.strip(), stopped_cleanly


def ensure_dashboard_running(port: int, state_file: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            print(f"[Dashboard] Already running at http://127.0.0.1:{port}")
            return

    cmd = [
        sys.executable,
        str(_REPO_ROOT / "eval" / "live_dashboard.py"),
        "--port",
        str(port),
        "--state-file",
        str(state_file),
    ]
    log_path = state_file.parent / "dashboard.log"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_f:
        subprocess.Popen(cmd, stdout=log_f, stderr=log_f, start_new_session=True)
    time.sleep(0.5)
    print(f"[Dashboard] Started background web UI -> http://127.0.0.1:{port}")


def write_state_atomic(state_file: Path, payload: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_file)


def load_tokenized_dataset(
    data_jsonl: Path, tokenizer, max_seq_len: int
) -> list[tuple[list[int], list[int]]]:
    eos_id = tokenizer.eos_token_id
    dataset: list[tuple[list[int], list[int]]] = []
    skipped_long = 0

    for line in data_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompt_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
        resp_ids = tokenizer.encode(rec["response"], add_special_tokens=False) + [eos_id]
        input_ids = prompt_ids + resp_ids
        if len(input_ids) > max_seq_len:
            skipped_long += 1
            continue
        labels = [-100] * len(prompt_ids) + resp_ids
        dataset.append((input_ids, labels))

    print(
        f"[Data] Loaded {len(dataset)} complete SFT sequences <= {max_seq_len} tokens "
        f"(skipped {skipped_long} overlong examples so closing </answer> + EOS is never cut off)."
    )
    return dataset


def collate_sft_batch(
    batch: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in batch)
    # Pad to multiple of 8 for Tensor Core efficiency
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

    for i, (ids, lbls) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[i, :n] = 1
        # Keep trailing EOS unmasked in labels; only positions >= n remain -100!
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long, device=device)

    return input_ids, attention_mask, labels


@torch.no_grad()
def run_live_eval(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    step: int,
    n_samples: int = 4,
    max_new_tokens: int = 512,
) -> dict:
    was_training = model.training
    model.eval()
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    eos_str = tokenizer.eos_token or "<|endoftext|>"
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    # Use `<think>` prefill at Step 0 ONLY if model hasn't seen SFT yet?
    # Better: use `<think>` prefill consistently across all steps (matches Phase-0 probe AND SFT prefix!)
    def _fmt_eval_prompt(q: str) -> str:
        return f"{SYSTEM_INSTRUCTION}\nUser: {q}\nAssistant:\n<think>"

    # 1) Deterministic greedy showcase on the 2 signature problems
    showcase_prompts = [_fmt_eval_prompt(q) for _, q, _ in SHOWCASE_PROBLEMS]
    enc_show = tokenizer(showcase_prompts, return_tensors="pt", padding=True).to(device)
    p_len_show = enc_show["input_ids"].size(1)
    stopper_show = StoppingCriteriaList([BatchStopOnAnswer(tokenizer, p_len_show, eos_id)])
    out_show = model.generate(
        **enc_show,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        use_cache=True,
        stopping_criteria=stopper_show,
    )
    showcase_cards = []
    for i, (title, q, gt) in enumerate(SHOWCASE_PROBLEMS):
        raw_gen = tokenizer.decode(out_show[i, p_len_show:], skip_special_tokens=False)
        trimmed, clean_stop = _truncate_generated(raw_gen, eos_str)
        full_resp = "<think>" + trimmed
        tok_cnt = len(tokenizer.encode(trimmed, add_special_tokens=False))
        showcase_cards.append(
            {
                "title": title,
                "question": q,
                "gt": gt,
                "text": full_resp,
                "tokens": tok_cnt,
                "stopped_cleanly": clean_stop,
                "math_ok": verify_math_answer(full_resp, gt) >= 0.99,
                "format_ok": verify_format_tags(full_resp) >= 0.99,
            }
        )

    # 2) Quantitative 10-problem x n_samples sampled evaluation (in chunks of 20 sequences)
    expanded_prompts: list[str] = []
    expanded_gts: list[str] = []
    for _, q, gt in MATH_MINI_BENCH:
        for _ in range(n_samples):
            expanded_prompts.append(_fmt_eval_prompt(q))
            expanded_gts.append(gt)

    all_texts: list[str] = []
    all_tok_lens: list[int] = []
    chunk_size = 20
    for start in range(0, len(expanded_prompts), chunk_size):
        sub_p = expanded_prompts[start : start + chunk_size]
        enc = tokenizer(sub_p, return_tensors="pt", padding=True).to(device)
        p_len = enc["input_ids"].size(1)
        stopper = StoppingCriteriaList([BatchStopOnAnswer(tokenizer, p_len, eos_id)])
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            use_cache=True,
            stopping_criteria=stopper,
        )
        for row_idx in range(gen.size(0)):
            raw_gen = tokenizer.decode(gen[row_idx, p_len:], skip_special_tokens=False)
            trimmed, _ = _truncate_generated(raw_gen, eos_str)
            all_texts.append("<think>" + trimmed)
            all_tok_lens.append(len(tokenizer.encode(trimmed, add_special_tokens=False)))

    pass1_vals, pass4_vals, fmt_vals = [], [], []
    for prob_idx, (_, _, gt) in enumerate(MATH_MINI_BENCH):
        group_txts = all_texts[prob_idx * n_samples : (prob_idx + 1) * n_samples]
        correct = 0
        for t in group_txts:
            fmt_vals.append(verify_format_tags(t))
            if verify_math_answer(t, gt) >= 0.99:
                correct += 1
        pass1_vals.append(compute_pass_at_k(n_samples, correct, 1))
        pass4_vals.append(compute_pass_at_k(n_samples, correct, n_samples))

    tokenizer.padding_side = orig_pad_side
    if was_training:
        model.train()

    return {
        "step": step,
        "pass1": round(sum(pass1_vals) / len(pass1_vals) * 100.0, 2),
        "pass4": round(sum(pass4_vals) / len(pass4_vals) * 100.0, 2),
        "format_ok": round(sum(fmt_vals) / len(fmt_vals) * 100.0, 2),
        "avg_tokens": round(sum(all_tok_lens) / max(1, len(all_tok_lens)), 1),
        "samples": showcase_cards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-Visualized SFT Cold-Start Trainer")
    parser.add_argument(
        "--model",
        type=str,
        default=f"/scratch/{os.environ.get('USER', 'ziyi_tang')}/models/Qwen3-1.7B-Base",
    )
    parser.add_argument("--data-jsonl", type=Path, default=Path("data/sft_math_1500.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1280)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dashboard-port", type=int, default=6006)
    parser.add_argument("--state-file", type=Path, default=Path("outputs/live_train_state.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live SFT training.")

    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_gb = free_bytes / (1024**3)
    if free_gb < 25.0:
        raise RuntimeError(
            f"Only {free_gb:.1f} GiB GPU memory is free (total {total_bytes/(1024**3):.1f} GiB)! "
            f"Please run `bash eval/serve_models.sh stop` first to release vLLM memory."
        )

    if not args.data_jsonl.exists():
        raise FileNotFoundError(
            f"{args.data_jsonl} not found. Run `python tracks/01_sft_and_rft/prepare_sft_data.py` first."
        )

    ensure_dashboard_running(args.dashboard_port, args.state_file)

    model_short = Path(args.model).name
    out_dir = args.output_dir or Path(f"checkpoints/01_sft_{model_short}")

    state: dict = {
        "model": args.model,
        "model_short": model_short,
        "step": 0,
        "total_steps": args.steps,
        "status": "loading",
        "status_text": "正在加载模型与分词器...",
        "lr": args.lr,
        "vram_gb": 0.0,
        "elapsed_s": 0.0,
        "eta_text": "准备随堂摸底考...",
        "train_history": [],
        "eval_history": [],
    }
    write_state_atomic(args.state_file, state)

    print(f"[Init] Loading tokenizer & BF16 model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.gradient_checkpointing_enable()

    dataset = load_tokenized_dataset(args.data_jsonl, tokenizer, args.max_seq_len)
    rng = random.Random(42)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    warmup_steps = max(5, int(0.1 * args.steps))

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return args.lr * float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, args.steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    t0 = time.time()

    # Step 0 pre-training baseline evaluation
    print("\n[Eval @ Step 0] Running pre-training baseline exam (10 math problems x 4 rollouts)...")
    state["status_text"] = "正在进行 Step 0 训前摸底测验..."
    write_state_atomic(args.state_file, state)
    ev0 = run_live_eval(model, tokenizer, device, step=0)
    state["eval_history"].append(ev0)
    state["vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
    state["elapsed_s"] = time.time() - t0
    write_state_atomic(args.state_file, state)
    print(
        f"  -> [Step   0] Pass@1={ev0['pass1']:5.1f}% | Pass@4={ev0['pass4']:5.1f}% | "
        f"Format={ev0['format_ok']:5.1f}% | AvgTok={ev0['avg_tokens']:5.1f}"
    )

    model.train()
    cursor = 0
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    train_step_start = time.time()

    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_toks = 0.0

        for _ in range(args.grad_accum):
            if cursor + args.micro_batch_size > len(indices):
                rng.shuffle(indices)
                cursor = 0
            batch_items = [dataset[i] for i in indices[cursor : cursor + args.micro_batch_size]]
            cursor += args.micro_batch_size

            inp, attn, lbl = collate_sft_batch(batch_items, tokenizer.pad_token_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                loss, metrics = compute_sft_loss(out.logits, lbl, reduction="token_mean")
            (loss / args.grad_accum).backward()
            accum_loss += metrics["sft/loss"] / args.grad_accum
            accum_toks += metrics["sft/valid_tokens"]

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        elapsed = time.time() - t0
        avg_sec_per_step = (time.time() - train_step_start) / step
        rem_s = max(0.0, (args.steps - step) * avg_sec_per_step)

        state["step"] = step
        state["lr"] = cur_lr
        state["status"] = "training"
        state["status_text"] = f"正在训练中 (Step {step}/{args.steps})"
        state["vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        state["elapsed_s"] = elapsed
        state["eta_text"] = f"预计剩余约 {int(rem_s // 60)}分{int(rem_s % 60):02d}秒"
        state["train_history"].append(
            {
                "step": step,
                "loss": round(accum_loss, 4),
                "grad_norm": round(grad_norm, 3),
                "tokens": int(accum_toks),
            }
        )
        write_state_atomic(args.state_file, state)

        if step % 5 == 0 or step == 1:
            print(
                f"[Train Step {step:3d}/{args.steps}] loss={accum_loss:.4f} | "
                f"grad_norm={grad_norm:.2f} | lr={cur_lr:.2e} | VRAM={state['vram_gb']:.1f}GB"
            )

        if step % args.eval_every == 0 or step == args.steps:
            print(f"\n[Eval @ Step {step}] Running live checkpoint exam...")
            state["status_text"] = f"正在随堂测验 (Step {step}/{args.steps})..."
            write_state_atomic(args.state_file, state)
            ev = run_live_eval(model, tokenizer, device, step=step)
            state["eval_history"].append(ev)
            state["elapsed_s"] = time.time() - t0
            write_state_atomic(args.state_file, state)
            print(
                f"  -> [Step {step:3d}] Pass@1={ev['pass1']:5.1f}% | Pass@4={ev['pass4']:5.1f}% | "
                f"Format={ev['format_ok']:5.1f}% | AvgTok={ev['avg_tokens']:5.1f}\n"
            )

    print(f"[Save] Saving SFT checkpoint & tokenizer to {out_dir} ...")
    state["status_text"] = "正在保存训练好的模型权重..."
    write_state_atomic(args.state_file, state)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    state["status"] = "completed"
    state["status_text"] = f"训练完成！权重已存至 {out_dir}"
    state["eta_text"] = f"总耗时 {int((time.time() - t0) // 60)}分{int((time.time() - t0) % 60):02d}秒"
    write_state_atomic(args.state_file, state)
    print(
        f"\n[DONE] Route 01 SFT completed in {time.time() - t0:.1f}s! "
        f"View full curves & generation diffs at http://localhost:{args.dashboard_port}"
    )


if __name__ == "__main__":
    main()
