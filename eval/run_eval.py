"""Unified Phase-0 Evaluation Harness (vLLM + Unbiased Pass@1 / Pass@k + Leaderboard Writer).

Why run this BEFORE writing any training code?
    In post-training, minor prompt template mismatches or greedy vs temperature=0.6 decoding bugs
    easily cause 5-15% swings. Every checkpoint across SFT, DPO, PPO, GRPO, DAPO, GSPO, CISPO, and
    OPD MUST pass through this exact same evaluator!
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from posttrain_compass.verifiers.rewards import (
    compute_pass_at_k,
    verify_countdown,
    verify_format_tags,
    verify_math_answer,
)

R1_ZERO_SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves "
    "it. The assistant first thinks about the reasoning process in the mind and then provides the "
    "user with the answer. The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. Put your final mathematical value inside \\boxed{}."
)


def evaluate_predictions(
    records: list[dict],
    task: str = "math",
    ks: tuple[int, ...] = (1, 8, 16),
) -> dict[str, float]:
    """Aggregate Pass@k, format compliance, and average generation length over JSONL rollouts.

    Expected record format:
        {
          "id": "0",
          "responses": ["<think>...</think><answer>\\boxed{42}</answer>", ...],
          "token_lengths": [512, ...],
          "ground_truth": "42",           # for task="math"
          "target": 56, "numbers": [25,3,2]  # for task="countdown"
        }
    """
    pass_at_k_Lists: dict[int, list[float]] = {k: [] for k in ks}
    format_rates: list[float] = []
    lengths: list[int] = []

    for item in records:
        resps: list[str] = item["responses"]
        n = len(resps)
        correct = 0
        for r in resps:
            format_rates.append(verify_format_tags(r))
            if task == "countdown":
                score = verify_countdown(
                    r, target=int(item["target"]), numbers=list(item["numbers"]), format_bonus=0.0
                )
            else:
                score = verify_math_answer(r, str(item["ground_truth"]))
            if score >= 0.99:
                correct += 1

        lengths.extend(item.get("token_lengths", [len(r.split()) for r in resps]))
        for k in ks:
            if k <= n:
                pass_at_k_Lists[k].append(compute_pass_at_k(n, correct, k))

    summary: dict[str, float] = {
        f"pass@{k}": float(np.mean(vals)) * 100.0
        for k, vals in pass_at_k_Lists.items()
        if vals
    }
    summary["format_ok_%"] = float(np.mean(format_rates)) * 100.0 if format_rates else 0.0
    summary["avg_tokens"] = float(np.mean(lengths)) if lengths else 0.0
    return summary


def append_to_leaderboard(
    leaderboard_path: Path,
    run_name: str,
    base_model: str,
    algo: str,
    benchmark: str,
    metrics: dict[str, float],
    gpu_hours: str = "-",
) -> None:
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    if not leaderboard_path.exists():
        header = (
            "| Date | Run Name | Base Model | Method | Benchmark | Pass@1 (%) | Pass@16 (%) "
            "| Avg Tokens | Format (%) | GPU Hours |\n"
            "|---|---|---|---|---|---:|---:|---:|---:|---:|\n"
        )
        leaderboard_path.write_text(header, encoding="utf-8")

    row = (
        f"| {datetime.now().strftime('%Y-%m-%d')} | `{run_name}` | `{base_model}` | **{algo}** "
        f"| {benchmark} | {metrics.get('pass@1', 0.0):.2f} | {metrics.get('pass@16', 0.0):.2f} "
        f"| {metrics.get('avg_tokens', 0.0):.0f} | {metrics.get('format_ok_%', 0.0):.1f} "
        f"| {gpu_hours} |\n"
    )
    with leaderboard_path.open("a", encoding="utf-8") as f:
        f.write(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="PostTrain-Compass Unified Evaluator")
    parser.add_argument("--rollout-jsonl", type=Path, required=True)
    parser.add_argument("--task", choices=["math", "countdown"], default="math")
    parser.add_argument("--benchmark-name", type=str, default="MATH-500")
    parser.add_argument("--run-name", type=str, default="qwen3-8b-base-zero")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--algo", type=str, default="Base")
    parser.add_argument("--gpu-hours", type=str, default="0.0")
    parser.add_argument("--leaderboard", type=Path, default=Path("results/leaderboard.md"))
    parser.add_argument(
        "--no-write-leaderboard",
        action="store_true",
        help="Print metrics JSON only without appending a row to results/leaderboard.md",
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.rollout_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metrics = evaluate_predictions(records, task=args.task, ks=(1, 8, 16))
    print(json.dumps(metrics, indent=2))
    if not args.no_write_leaderboard:
        append_to_leaderboard(
            args.leaderboard,
            run_name=args.run_name,
            base_model=args.base_model,
            algo=args.algo,
            benchmark=args.benchmark_name,
            metrics=metrics,
            gpu_hours=args.gpu_hours,
        )


if __name__ == "__main__":
    main()
