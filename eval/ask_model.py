"""Lightweight CLI & interactive tester for deployed vLLM OpenAI-compatible endpoints.

Examples:
    # 1) Direct raw completion on Base model (auto-detects model on port!)
    python eval/ask_model.py -p 8004 "Problem: Solve 3x + 7 = 22.\nSolution:"

    # 2) Wrap question in R1-Zero <think>...</think><answer>\boxed{...}</answer> template
    python eval/ask_model.py -p 8004 --r1 "If 5 notebooks cost $4 each and 6 pens cost $1.5 each, find total cost."

    # 3) Interactive loop (type prompt and hit Enter!)
    python eval/ask_model.py -p 8004 -i
"""

from __future__ import annotations

import argparse
import json
import urllib.request

R1_TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves "
    "it. The assistant first thinks about the reasoning process in the mind and then provides the "
    "user with the answer. The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively.\n"
    "User: {question} Put your final answer inside \\boxed{{}}.\n"
    "Assistant: <think>"
)


def get_served_model(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def query_once(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    use_r1: bool = False,
) -> None:
    prompt_expanded = prompt.replace("\\n", "\n")
    full_prompt = R1_TEMPLATE.format(question=prompt_expanded) if use_r1 else prompt_expanded
    stops = ["</answer>", "\nUser:"] if use_r1 else ["\nProblem:", "\nUser:", "\n问题："]

    payload = json.dumps(
        {
            "model": model,
            "prompt": full_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stops,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = json.loads(resp.read().decode("utf-8"))

    choice = out["choices"][0]
    text = choice["text"]
    if use_r1:
        text = f"<think>{text}</answer>"
    usage = out.get("usage", {})
    print(f"\n--- [{model}] ({usage.get('completion_tokens', '?')} tokens, stop={choice.get('finish_reason')}) ---")
    print(text.strip())
    print("-" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt tester for vLLM endpoints")
    parser.add_argument("prompt", nargs="?", default=None, help="Prompt or question text")
    parser.add_argument("-p", "--port", type=int, default=8004, help="vLLM port (8001..8005)")
    parser.add_argument("-m", "--max-tokens", type=int, default=256)
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    parser.add_argument("--r1", action="store_true", help="Wrap input in R1-Zero <think>/<answer> prompt")
    parser.add_argument("-i", "--interactive", action="store_true", help="Interactive REPL mode")
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}/v1"
    model = get_served_model(base_url)

    if args.interactive or args.prompt is None:
        mode_tag = "R1-Zero <think>" if args.r1 else "Raw Completion"
        print(f"Connected to [{model}] on port {args.port} ({mode_tag}). Type 'q' to quit.")
        while True:
            try:
                user_in = input("\nPrompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in or user_in.lower() in {"q", "quit", "exit"}:
                break
            query_once(base_url, model, user_in, args.max_tokens, args.temperature, args.r1)
    else:
        query_once(base_url, model, args.prompt, args.max_tokens, args.temperature, args.r1)


if __name__ == "__main__":
    main()
