"""Pure Python + NumPy unit tests for RLVR verifiers, DAPO overlong penalty, and unbiased Pass@k."""

from __future__ import annotations

import math
from pathlib import Path

from eval.run_eval import evaluate_predictions
from posttrain_compass.verifiers import (
    compute_pass_at_k,
    extract_boxed_answer,
    soft_overlong_penalty,
    verify_countdown,
    verify_format_tags,
    verify_math_answer,
)


def test_extract_nested_boxed_and_gsm8k_hash() -> None:
    text = "Step 1... Therefore \\boxed{\\frac{14}{28}} is final."
    assert extract_boxed_answer(text) == "\\frac{14}{28}"
    assert verify_math_answer(text, "0.5") == 1.0
    assert verify_math_answer("Reasoning...\n#### 1,250", "1250") == 1.0
    assert verify_math_answer("No answer box here", "42") == 0.0


def test_format_tags_and_countdown_verifier() -> None:
    good = "<think>We need 56 from 25, 3, 2. (25 + 3) * 2 = 56.</think><answer>(25 + 3) * 2</answer>"
    cheating_nums = "<think>28 * 2 = 56</think><answer>28 * 2</answer>"
    bad_format = "(25 + 3) * 2"

    assert verify_format_tags(good) == 1.0
    assert verify_format_tags(bad_format) == 0.0
    assert verify_countdown(good, target=56, numbers=[25, 3, 2]) == 1.0
    # Uses wrong multiset of numbers -> gets only format_bonus (0.1)
    assert math.isclose(verify_countdown(cheating_nums, target=56, numbers=[25, 3, 2]), 0.1)
    # Correct arithmetic even without <think> tags if inside <answer> or \boxed{}
    assert verify_countdown("\\boxed{(25 + 3) * 2}", target=56, numbers=[25, 3, 2]) == 1.0


def test_soft_overlong_penalty() -> None:
    assert soft_overlong_penalty(3000, max_len=4096, cache_buffer=1024) == 0.0
    assert math.isclose(soft_overlong_penalty(3584, max_len=4096, cache_buffer=1024), -0.5)
    assert soft_overlong_penalty(5000, max_len=4096, cache_buffer=1024) == -1.0


def test_unbiased_pass_at_k_and_eval_harness() -> None:
    # If n=4, c=1: Pass@1 = 1/4 = 0.25, Pass@2 = 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5
    assert math.isclose(compute_pass_at_k(4, 1, 1), 0.25)
    assert math.isclose(compute_pass_at_k(4, 1, 2), 0.50)
    assert math.isclose(compute_pass_at_k(4, 0, 4), 0.0)
    assert math.isclose(compute_pass_at_k(4, 2, 3), 1.0)

    records = [
        {
            "id": "q1",
            "responses": [
                "<think>ok</think><answer>\\boxed{1/2}</answer>",
                "<think>wrong</think><answer>\\boxed{3}</answer>",
            ],
            "token_lengths": [100, 200],
            "ground_truth": "0.5",
        }
    ]
    metrics = evaluate_predictions(records, task="math", ks=(1, 2))
    assert math.isclose(metrics["pass@1"], 50.0)
    assert math.isclose(metrics["pass@2"], 100.0)
    assert math.isclose(metrics["format_ok_%"], 100.0)
    assert math.isclose(metrics["avg_tokens"], 150.0)
