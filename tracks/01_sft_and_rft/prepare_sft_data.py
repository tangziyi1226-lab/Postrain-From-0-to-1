"""Stream & format 1,000 GSM8K + 500 OpenThoughts math solutions into R1 <think>/<answer> SFT data.

Usage:
    python tracks/01_sft_and_rft/prepare_sft_data.py \
        --gsm8k-count 1000 \
        --openthoughts-count 500 \
        --out data/sft_math_1500.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from posttrain_compass.verifiers.rewards import extract_boxed_answer

SYSTEM_INSTRUCTION = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves "
    "it. The assistant first thinks about the reasoning process in the mind and then provides the "
    "user with the answer. The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. Put your final mathematical value inside \\boxed{}."
)

_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")


def build_prompt(question: str) -> str:
    return f"{SYSTEM_INSTRUCTION}\nUser: {question.strip()}\nAssistant:\n"


def build_response(reasoning: str, final_ans: str) -> str:
    clean_think = reasoning.strip()
    clean_ans = final_ans.strip()
    return f"<think>\n{clean_think}\n</think>\n<answer>\\boxed{{{clean_ans}}}</answer>"


def collect_gsm8k(target_count: int) -> list[dict]:
    from datasets import load_dataset

    print(f"[1/2] Streaming {target_count} concise math solutions from openai/gsm8k...")
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    items: list[dict] = []
    for idx, row in enumerate(ds):
        raw_ans: str = row["answer"]
        if "####" not in raw_ans:
            continue
        cot_part, final_part = raw_ans.rsplit("####", 1)
        cot_clean = _CALC_TAG_RE.sub("", cot_part).strip()
        ans_clean = final_part.strip().replace(",", "")
        if not cot_clean or not ans_clean:
            continue
        items.append(
            {
                "id": f"gsm8k_{idx:05d}",
                "source": "gsm8k",
                "prompt": build_prompt(row["question"]),
                "response": build_response(cot_clean, ans_clean),
                "ground_truth": ans_clean,
            }
        )
        if len(items) >= target_count:
            break
    print(f"      Collected {len(items)} GSM8K examples.")
    return items


def collect_openthoughts(target_count: int, max_reasoning_chars: int = 3200) -> list[dict]:
    from datasets import load_dataset

    print(
        f"[2/2] Streaming {target_count} reflective CoT solutions from "
        f"open-thoughts/OpenThoughts-114k (filtered <= {max_reasoning_chars} chars)..."
    )
    ds = load_dataset("open-thoughts/OpenThoughts-114k", "metadata", split="train", streaming=True)
    items: list[dict] = []
    for idx, row in enumerate(ds):
        if row.get("domain") != "math":
            continue
        reasoning = (row.get("deepseek_reasoning") or "").strip()
        if not reasoning or len(reasoning) > max_reasoning_chars:
            continue
        sol_text = (row.get("deepseek_solution") or "") + "\n" + (row.get("ground_truth_solution") or "")
        boxed = extract_boxed_answer(sol_text)
        if not boxed or len(boxed) > 48:
            continue
        question = (row.get("problem") or "").strip()
        if not question:
            continue
        items.append(
            {
                "id": f"openthoughts_{idx:06d}",
                "source": "openthoughts",
                "prompt": build_prompt(question),
                "response": build_response(reasoning, boxed),
                "ground_truth": boxed,
            }
        )
        if len(items) >= target_count:
            break
    print(f"      Collected {len(items)} OpenThoughts reflective examples.")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare R1-formatted SFT dataset")
    parser.add_argument("--gsm8k-count", type=int, default=1000)
    parser.add_argument("--openthoughts-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/sft_math_1500.jsonl"))
    args = parser.parse_args()

    records = collect_gsm8k(args.gsm8k_count)
    if args.openthoughts_count > 0:
        records.extend(collect_openthoughts(args.openthoughts_count))

    rng = random.Random(args.seed)
    rng.shuffle(records)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[OK] Saved {len(records)} SFT examples to {args.out}")
    if records:
        sample = records[0]
        print("--- Sample Record Preview ---")
        print(f"Source : {sample['source']} | ID: {sample['id']}")
        print(f"Prompt : ...{sample['prompt'][-140:]!r}")
        print(f"Target : {sample['response'][:240]!r}...")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
