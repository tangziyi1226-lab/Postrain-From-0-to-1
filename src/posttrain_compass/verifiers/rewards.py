"""Rule-based Verifiable Rewards (RLVR) & Unbiased Pass@k Evaluators.

Zero external dependencies beyond Python stdlib + NumPy so verifiers run fast inside Ray workers.
"""

from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

import numpy as np

_THINK_ANSWER_RE = re.compile(
    r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL
)
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def extract_boxed_answer(text: str) -> str | None:
    """Extract innermost/balanced \\boxed{...} or GSM8K #### final answer."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()

    match = _HASH_ANSWER_RE.search(text)
    if match:
        return match.group(1).strip()
    return None


def _normalize_math_str(ans: str) -> str:
    s = ans.strip()
    s = s.replace("$", "").replace(",", "").replace("\\!", "").replace(" ", "")
    # Convert simple \frac{a}{b} -> a/b
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    if s.endswith("."):
        s = s[:-1]
    return s


def _try_parse_rational_or_float(s: str) -> float | None:
    s_clean = s.strip("()")
    try:
        return float(Fraction(s_clean))
    except (ValueError, ZeroDivisionError):
        pass
    m = re.fullmatch(r"\((-?\d+)\)/\((-?\d+)\)", s)
    if m:
        denom = int(m.group(2))
        return int(m.group(1)) / denom if denom != 0 else None
    return None


def verify_math_answer(prediction_text: str, ground_truth: str, tol: float = 1e-6) -> float:
    """Return 1.0 if extracted answer matches ground_truth symbolically/numerically, else 0.0."""
    pred = extract_boxed_answer(prediction_text)
    if pred is None:
        tag_match = _THINK_ANSWER_RE.match(prediction_text)
        if tag_match:
            pred = tag_match.group(2).strip()
        else:
            return 0.0

    norm_pred = _normalize_math_str(pred)
    norm_gt = _normalize_math_str(extract_boxed_answer(ground_truth) or ground_truth)
    if norm_pred == norm_gt:
        return 1.0

    v_pred = _try_parse_rational_or_float(norm_pred)
    v_gt = _try_parse_rational_or_float(norm_gt)
    if v_pred is not None and v_gt is not None and abs(v_pred - v_gt) <= tol:
        return 1.0
    return 0.0


def verify_format_tags(prediction_text: str) -> float:
    """Verify strict R1-Zero style `<think>...</think><answer>...</answer>` structure."""
    match = _THINK_ANSWER_RE.match(prediction_text)
    if not match:
        return 0.0
    think_body, ans_body = match.group(1).strip(), match.group(2).strip()
    if not think_body or not ans_body:
        return 0.0
    if "<think>" in think_body or "</think>" in ans_body:
        return 0.0
    return 1.0


def _eval_countdown_ast(node: ast.AST, used_numbers: list[int]) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used_numbers.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_countdown_ast(node.left, used_numbers)
        right = _eval_countdown_ast(node.right, used_numbers)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero in Countdown.")
        return _SAFE_OPS[type(node.op)](left, right)
    raise ValueError("Disallowed AST node in Countdown expression.")


def verify_countdown(
    prediction_text: str,
    target: int,
    numbers: list[int],
    format_bonus: float = 0.1,
) -> float:
    """TinyZero / R1-Zero Countdown arithmetic verifier.

    Checks whether the expression inside `<answer>...</answer>` (or `\\boxed{...}`) uses a
    valid multiset match of `numbers` with `{+, -, *, /}` to reach `target`.
      - 0.0         : Invalid format and wrong expression
      - format_bonus: Valid `<think>...</think><answer>...</answer>` format, wrong math
      - 1.0         : Exact valid solution using the exact numbers!
    """
    has_format = verify_format_tags(prediction_text) > 0.5
    expr = extract_boxed_answer(prediction_text)
    if expr is None:
        m = re.search(r"<answer>(.+?)</answer>", prediction_text, re.DOTALL)
        expr = m.group(1).strip() if m else None
    if not expr:
        return 0.0

    # Strip trailing '= target' if model wrote e.g. "(25 + 3) * 2 = 56"
    expr = expr.split("=")[0].strip()
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        return format_bonus if has_format else 0.0

    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_countdown_ast(tree.body, used)
    except Exception:
        return format_bonus if has_format else 0.0

    if sorted(used) == sorted(numbers) and val == Fraction(target):
        return 1.0
    return format_bonus if has_format else 0.0


def soft_overlong_penalty(
    response_len: int, max_len: int = 16384, cache_buffer: int = 4096
) -> float:
    """DAPO Soft Overlong Punishment (prevents reward noise when truncating long CoTs).

    Returns:
        - 0.0                              if response_len <= max_len - cache_buffer
        - linear penalty in (-1.0, 0.0)    in the warning zone (max_len - cache_buffer, max_len]
        - -1.0                             if response_len > max_len
    """
    safe_limit = max_len - cache_buffer
    if response_len <= safe_limit:
        return 0.0
    if response_len >= max_len:
        return -1.0
    return -float(response_len - safe_limit) / float(cache_buffer)


def compute_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Unbiased Pass@k estimator: 1 - C(n - c, k) / C(n, k) (Chen et al., Codex).

    Essential for testing the central research question of RLVR:
    Does RL genuinely expand reasoning capability (Pass@16/32 rises) or mainly sharpen
    sampling probability mass (Pass@1 rises while Pass@32 stays flat or drops)?
    """
    if k <= 0 or k > num_samples:
        raise ValueError(f"Invalid k={k} for num_samples={num_samples}.")
    if num_samples - num_correct < k:
        return 1.0
    # Compute product_{i=0}^{k-1} (n - c - i) / (n - i) stably in float64
    i = np.arange(k, dtype=np.float64)
    fail_prob = float(np.prod(1.0 - num_correct / (num_samples - i)))
    return 1.0 - fail_prob
