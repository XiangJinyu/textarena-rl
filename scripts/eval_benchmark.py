"""Benchmark evaluation script for GSM8K and MATH500.

Usage:
    # Quick test with Gemini (verify pipeline works)
    python scripts/eval_benchmark.py --model gemini --benchmark gsm8k --n 10

    # Full eval with local vLLM model
    python scripts/eval_benchmark.py --model /path/to/model --benchmark math500 --n 100

    # Eval a LoRA checkpoint
    python scripts/eval_benchmark.py --model Qwen/Qwen3-1.7B-Base --lora /path/to/lora --benchmark gsm8k --n 100

Supports: gsm8k, math500
Output: JSON results file with per-problem accuracy.
"""

import argparse, json, os, re, time, random
from pathlib import Path


# ── Dataset loading ─────────────────────────────────────────────────


def load_gsm8k(n=None, seed=42):
    """Load GSM8K test set from HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [
        {"question": r["question"], "answer": extract_gsm8k_answer(r["answer"])}
        for r in ds
    ]
    if n and n < len(items):
        random.Random(seed).shuffle(items)
        items = items[:n]
    return items


def load_math500(n=None, seed=42):
    """Load MATH500 from HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [{"question": r["problem"], "answer": r["answer"]} for r in ds]
    if n and n < len(items):
        random.Random(seed).shuffle(items)
        items = items[:n]
    return items


def extract_gsm8k_answer(solution_text):
    """Extract the final numeric answer from GSM8K solution."""
    match = re.search(r"####\s*(.+)", solution_text)
    if match:
        return match.group(1).strip().replace(",", "")
    return solution_text.strip()


# ── Answer extraction and comparison ────────────────────────────────


def extract_boxed(text):
    """Extract content from \\boxed{...}, handling nested braces."""
    # Find the last \boxed occurrence
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def normalize_answer(ans):
    """Normalize an answer string for comparison."""
    if ans is None:
        return ""
    ans = str(ans).strip()
    ans = ans.replace(",", "").replace(" ", "")
    ans = ans.replace("\\$", "").replace("$", "")
    ans = ans.replace("\\%", "").replace("%", "")
    ans = ans.replace("\\text{", "").replace("\\mathrm{", "")
    ans = ans.rstrip("}")
    # Try to parse as float for numeric comparison
    try:
        return str(float(ans))
    except:
        return ans.lower()


def check_answer(predicted, gold):
    """Check if predicted answer matches gold answer."""
    pred = normalize_answer(predicted)
    gold = normalize_answer(gold)
    if not pred:
        return False
    return pred == gold


# ── Model backends ──────────────────────────────────────────────────


def make_prompt(question, benchmark):
    """Create evaluation prompt."""
    if benchmark == "gsm8k":
        return (
            "Solve the following math problem step by step. "
            "Put your final numeric answer inside \\boxed{}.\n\n"
            "Problem: %s\n\nSolution:" % question
        )
    else:  # math500
        return (
            "Solve the following math problem. Show your reasoning step by step. "
            "Put your final answer inside \\boxed{}.\n\n"
            "Problem: %s\n\nSolution:" % question
        )


class GeminiBackend:
    """Use Gemini via OpenRouter for quick pipeline testing."""

    def __init__(self, model="google/gemini-2.0-flash-lite-001"):
        import openai

        self.client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        )
        self.model = model

    def generate(self, prompt):
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.0,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print("  Gemini error: %s" % e)
            return ""


class VLLMBackend:
    """Use local vLLM for actual model evaluation."""

    def __init__(self, model, lora=None, gpu_mem=0.6):
        from vllm import LLM, SamplingParams

        kwargs = {
            "model": model,
            "max_model_len": 4096,
            "gpu_memory_utilization": gpu_mem,
        }
        if lora:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = 32
        self.llm = LLM(**kwargs)
        self.params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2048)
        self.lora = lora

    def generate(self, prompt):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("eval", 1, self.lora) if self.lora else None
        outputs = self.llm.generate([prompt], self.params, lora_request=lora_req)
        return outputs[0].outputs[0].text


# ── Main evaluation loop ───────────────────────────────────────────


def evaluate(backend, items, benchmark, verbose=False):
    correct = 0
    total = len(items)
    results = []

    for i, item in enumerate(items):
        prompt = make_prompt(item["question"], benchmark)
        response = backend.generate(prompt)
        predicted = extract_boxed(response)
        is_correct = check_answer(predicted, item["answer"])
        if is_correct:
            correct += 1

        results.append(
            {
                "idx": i,
                "question": item["question"][:200],
                "gold": item["answer"],
                "predicted": predicted,
                "correct": is_correct,
            }
        )

        if verbose or (i + 1) % 10 == 0:
            acc = correct / (i + 1) * 100
            print(
                "  [%d/%d] acc=%.1f%% | gold=%s pred=%s %s"
                % (
                    i + 1,
                    total,
                    acc,
                    item["answer"],
                    predicted,
                    "OK" if is_correct else "X",
                )
            )

    accuracy = correct / total * 100
    return accuracy, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="'gemini' or model path")
    parser.add_argument("--lora", default=None, help="LoRA checkpoint path")
    parser.add_argument("--benchmark", required=True, choices=["gsm8k", "math500"])
    parser.add_argument(
        "--n", type=int, default=None, help="Number of samples (None=all)"
    )
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Load dataset
    print("Loading %s (n=%s)..." % (args.benchmark, args.n or "all"))
    if args.benchmark == "gsm8k":
        items = load_gsm8k(n=args.n)
    else:
        items = load_math500(n=args.n)
    print("Loaded %d problems" % len(items))

    # Create backend
    if args.model == "gemini":
        backend = GeminiBackend()
    else:
        backend = VLLMBackend(args.model, lora=args.lora)

    # Evaluate
    print("Evaluating on %s..." % args.benchmark)
    accuracy, results = evaluate(backend, items, args.benchmark, verbose=args.verbose)
    print(
        "\n%s accuracy: %.1f%% (%d/%d)"
        % (
            args.benchmark.upper(),
            accuracy,
            sum(r["correct"] for r in results),
            len(results),
        )
    )

    # Save results
    output = args.output or "data/benchmark_%s_%s.json" % (
        args.benchmark,
        args.model.replace("/", "_"),
    )
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        json.dump(
            {
                "benchmark": args.benchmark,
                "model": args.model,
                "lora": args.lora,
                "n": len(items),
                "accuracy": round(accuracy, 2),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "results": results,
            },
            f,
            indent=2,
        )
    print("Saved to %s" % output)
