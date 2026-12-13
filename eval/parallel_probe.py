"""Concurrent multi-endpoint model probe & mini-benchmark for PostTrain-Compass.

Fires qualitative prompts (R1-Zero CoT, Problem/Solution math, Chinese 1-shot QA, Python code)
and a 10-problem x 8-rollout quantitative math suite in parallel across active vLLM ports.

Usage:
    # Probe all 3 co-hosted dense models in parallel!
    python eval/parallel_probe.py --ports 8001,8002,8003 --out outputs/probe_dense.json

    # Probe solo 30B-A3B MoE or 32B Teacher
    python eval/parallel_probe.py --ports 8004 --out outputs/probe_moe.json
    python eval/parallel_probe.py --ports 8005 --out outputs/probe_teacher.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from posttrain_compass.verifiers.rewards import (
    compute_pass_at_k,
    verify_format_tags,
    verify_math_answer,
)

R1_PROMPT_TPL = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves "
    "it. The assistant first thinks about the reasoning process in the mind and then provides the "
    "user with the answer. The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. Put your final mathematical value inside \\boxed{{}}.\n"
    "User: {question}\n"
    "Assistant: <think>"
)

QUALITATIVE_PROBES = [
    {
        "id": "r1_speed",
        "title": "R1-Zero 思维链引导（平均速度陷阱题）",
        "prompt": R1_PROMPT_TPL.format(
            question="A train travels 120 km in 1.5 hours, then 80 km in 30 minutes. What is its average speed in km/h?"
        ),
        "prepend": "<think>",
        "append_on_stop": "</answer>",
        "stop": ["</answer>", "\nUser:"],
        "max_tokens": 1024,
        "gt": "100",
    },
    {
        "id": "prob_sol_vieta",
        "title": "标准 Problem/Solution 续写（韦达定理三次方和）",
        "prompt": (
            "Problem: Let r and s be the roots of x^2 - 7x + 9 = 0. "
            "Compute r^3 + s^3 and put your final value in \\boxed{}.\nSolution:"
        ),
        "prepend": "",
        "append_on_stop": "",
        "stop": ["\nProblem:"],
        "max_tokens": 384,
        "gt": "154",
    },
    {
        "id": "zh_1shot_dpo",
        "title": "中文 1-Shot 问答（后训练显存机制理解）",
        "prompt": (
            "问题：法国的首都是哪里？\n回答：巴黎。\n\n"
            "问题：在大模型后训练中，为什么 DPO 通常比 PPO 更节省显存？请简要说明核心原因。\n回答："
        ),
        "prepend": "",
        "append_on_stop": "",
        "stop": ["\n\n问题：", "\n问题："],
        "max_tokens": 220,
        "gt": None,
    },
    {
        "id": "code_lis",
        "title": "Python 算法代码续写（O(n log n) 最长递增子序列）",
        "prompt": (
            "import bisect\n\n"
            "def longest_increasing_subsequence(nums: list[int]) -> int:\n"
            '    """Return the length of the longest strictly increasing subsequence in O(n log n)."""\n'
        ),
        "prepend": "",
        "append_on_stop": "",
        "stop": ["\ndef ", "\nif __name__", "\n# Test"],
        "max_tokens": 200,
        "gt": None,
    },
]

MATH_MINI_BENCH = [
    ("m01", "Solve 3x + 7 = 22 for x.", "5"),
    ("m02", "A train travels 120 km in 1.5 hours, and then 80 km in 30 minutes. What is its average speed in km/h for the entire trip?", "100"),
    ("m03", "In a class of 40 students, 26 play basketball, 21 play soccer, and 5 play neither. How many students play both basketball and soccer?", "12"),
    ("m04", "What is the remainder when 2^100 is divided by 7?", "2"),
    ("m05", "How many ways can 5 distinct books be arranged on a shelf if 2 specific books must NOT be adjacent?", "72"),
    ("m06", "Find the sum of all positive integer divisors of 72.", "195"),
    ("m07", "Let r and s be the roots of x^2 - 7x + 9 = 0. Compute r^3 + s^3.", "154"),
    ("m08", "A right triangle has legs of length 8 and 15. What is the radius of its inscribed circle?", "3"),
    ("m09", "Two fair six-sided dice are rolled. What is the probability that the sum is at least 10? Express as a simplified fraction.", "1/6"),
    ("m10", "Find the positive integer n such that 1 + 2 + ... + n = 210.", "20"),
]


def _post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model_id(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def probe_single_port(port: int, n_samples: int = 8) -> dict:
    base_url = f"http://127.0.0.1:{port}/v1"
    model = get_model_id(port)
    t_start = time.time()

    qual_results = {}
    for p in QUALITATIVE_PROBES:
        t0 = time.time()
        out = _post_json(
            f"{base_url}/completions",
            {
                "model": model,
                "prompt": p["prompt"],
                "max_tokens": p["max_tokens"],
                "temperature": 0.0,
                "stop": p["stop"],
            },
        )
        dt = time.time() - t0
        ch = out["choices"][0]
        raw_text = ch["text"]
        full_text = p["prepend"] + raw_text
        if p["append_on_stop"] and ch.get("finish_reason") == "stop" and not raw_text.rstrip().endswith("</answer>"):
            # Only append </answer> if the model actually opened <answer> inside its completion!
            if "<answer>" in raw_text:
                full_text += p["append_on_stop"]

        toks = out.get("usage", {}).get("completion_tokens", 0)
        entry = {
            "text": full_text.strip(),
            "tokens": toks,
            "finish_reason": ch.get("finish_reason"),
            "latency_s": round(dt, 2),
            "tok_per_s": round(toks / max(dt, 1e-3), 1),
        }
        if p["gt"] is not None:
            entry["math_correct"] = verify_math_answer(full_text, p["gt"]) == 1.0
            entry["r1_format_ok"] = verify_format_tags(full_text) == 1.0
        qual_results[p["id"]] = entry

    # Quantitative 10-problem x n_samples R1-Zero math suite (concurrent continuous batching!)
    pass1_list, passk_list, fmt_list, tok_lens = [], [], [], []
    t_bench0 = time.time()

    def _eval_one_math(item: tuple[str, str, str]) -> tuple[float, float, list[float], float]:
        _, question, gt = item
        prompt = R1_PROMPT_TPL.format(question=question)
        out = _post_json(
            f"{base_url}/completions",
            {
                "model": model,
                "prompt": prompt,
                "n": n_samples,
                "max_tokens": 1536,
                "temperature": 0.6,
                "stop": ["</answer>", "\nUser:"],
            },
            timeout=300,
        )
        correct = 0
        local_fmts: list[float] = []
        for ch in out["choices"]:
            txt = "<think>" + ch["text"]
            if ch.get("finish_reason") == "stop" and "<answer>" in ch["text"]:
                txt += "</answer>"
            local_fmts.append(verify_format_tags(txt))
            sc = verify_math_answer(txt, gt)
            if sc >= 0.99:
                correct += 1
        total_comp_toks = out.get("usage", {}).get("completion_tokens", 0)
        return (
            compute_pass_at_k(n_samples, correct, 1),
            compute_pass_at_k(n_samples, correct, n_samples),
            local_fmts,
            total_comp_toks / n_samples,
        )

    with ThreadPoolExecutor(max_workers=len(MATH_MINI_BENCH)) as math_pool:
        for p1, pk, fmts, avg_t in math_pool.map(_eval_one_math, MATH_MINI_BENCH):
            pass1_list.append(p1)
            passk_list.append(pk)
            fmt_list.extend(fmts)
            tok_lens.append(avg_t)

    bench_dt = time.time() - t_bench0
    total_bench_toks = sum(tok_lens) * n_samples
    summary = {
        "port": port,
        "model": model,
        "elapsed_total_s": round(time.time() - t_start, 2),
        "mini_bench_10x8": {
            "pass@1_%": round(sum(pass1_list) / len(pass1_list) * 100.0, 2),
            f"pass@{n_samples}_%": round(sum(passk_list) / len(passk_list) * 100.0, 2),
            "r1_format_ok_%": round(sum(fmt_list) / len(fmt_list) * 100.0, 2),
            "avg_tokens": round(sum(tok_lens) / len(tok_lens), 1),
            "throughput_tok_s": round(total_bench_toks / max(bench_dt, 1e-3), 1),
        },
        "qualitative": qual_results,
    }
    print(
        f"[DONE Port {port} | {model:24s}] "
        f"Pass@1={summary['mini_bench_10x8']['pass@1_%']:5.1f}% | "
        f"Pass@{n_samples}={summary['mini_bench_10x8'][f'pass@{n_samples}_%']:5.1f}% | "
        f"Format={summary['mini_bench_10x8']['r1_format_ok_%']:5.1f}% | "
        f"AvgTok={summary['mini_bench_10x8']['avg_tokens']:5.1f} | "
        f"Tok/s={summary['mini_bench_10x8']['throughput_tok_s']:6.1f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Multi-Model Probe & Mini-Bench")
    parser.add_argument("--ports", type=str, default="8001,8002,8003", help="Comma-separated ports")
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("outputs/parallel_probe.json"))
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    print(f"Launching parallel probes across ports {ports} (n={args.n_samples} rollouts/math item)...")

    results = {}
    with ThreadPoolExecutor(max_workers=len(ports)) as pool:
        fut_map = {pool.submit(probe_single_port, p, args.n_samples): p for p in ports}
        for fut in as_completed(fut_map):
            p = fut_map[fut]
            results[str(p)] = fut.result()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ordered = {str(p): results[str(p)] for p in ports}
    args.out.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {args.out}")


if __name__ == "__main__":
    main()
