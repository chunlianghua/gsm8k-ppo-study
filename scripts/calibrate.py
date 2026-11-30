"""Score the frozen Qwen model's sampled final answers on GSM8K train only."""

import argparse
import itertools
import json
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from inputs import read_split


SAMPLES = 16
PROMPTS_PER_BATCH = 64
NUMBER = r"[+\-−]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
VALUE = rf"({NUMBER}(?:\s*/\s*{NUMBER})?)"
DOLLAR = r"(?:\\?\$\s*)?"
FRACTION = rf"\\(?:dfrac|tfrac|frac)\s*\{{\s*({NUMBER})\s*\}}\s*\{{\s*({NUMBER})\s*\}}"
STRICT = re.compile(r"#### (-?[0-9.,]+)")
TAGGED = re.compile(rf"####\s*{DOLLAR}{VALUE}")
BOXED = re.compile(rf"\\boxed\s*\{{\s*{DOLLAR}{VALUE}\s*\}}")
BOXED_FRAC = re.compile(rf"\\boxed\s*\{{\s*{FRACTION}\s*\}}")
LAST_NUMBER = re.compile(VALUE)
ANSWER_PHRASE = re.compile(r"\b(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|[:=])|(?:therefore|thus)\s*[,:])", re.I)


def number(raw):
    try:
        if "/" in raw:
            left, right = raw.split("/", 1)
            return number(left) / number(right)
        return Fraction(raw.replace(",", "").replace("−", "-").strip())
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def extract(text, finish_reason):
    """Prefer a marked final answer, otherwise use a number in the ending."""
    tail = text[-500:].strip()
    primary = list(TAGGED.finditer(tail))
    if primary:
        return number(primary[-1][1]), "marker"
    boxes = [(m.end(), number(m[1])) for m in BOXED.finditer(tail)]
    boxes += [(m.end(), number(f"{m[1]}/{m[2]}")) for m in BOXED_FRAC.finditer(tail)]
    if boxes:
        return max(boxes, key=lambda x: x[0])[1], "boxed"
    phrases = list(ANSWER_PHRASE.finditer(tail))
    if phrases:
        ending = tail[phrases[-1].end():].split("\n", 1)[0]
        values = LAST_NUMBER.findall(ending)
        if values:
            return number(values[-1]), "conclusion"
    if finish_reason == "length":
        return None, "truncated"
    for line in reversed([line.strip() for line in tail.splitlines() if line.strip()][-2:]):
        values = LAST_NUMBER.findall(line)
        if values:
            return number(values[-1]), "ending"
    return None, "missing"


def finalize(results, run, split, fixed_buckets):
    histogram = Counter(x["correct"] for x in results.values())
    total = len(results)
    if fixed_buckets is not None:
        names = ("easy", "medium", "hard", "very_hard")
        groups = len(names)
        cuts = tuple(fixed_buckets[name]["correct_count_range"][1] for name in names[:0:-1])
    else:
        # Pick quartile-like cuts without separating questions with equal scores.
        observed = sorted(histogram)
        candidates = itertools.combinations(observed[:-1], min(3, len(observed) - 1))
        groups = min(4, len(observed))
        cuts = min(candidates, key=lambda edges: sum(
            (groups * sum(count for score, count in histogram.items() if score <= edge) - i * total) ** 2
            for i, edge in enumerate(edges, 1)
        ))
        names = ("easy", "medium", "hard", "very_hard") if groups == 4 else tuple(f"difficulty_{i}" for i in range(groups))
    sizes = Counter()
    with (run / "difficulty-labels.jsonl").open("w", encoding="utf-8") as f:
        for idx, row in sorted(results.items()):
            label = names[groups - 1 - sum(row["correct"] > edge for edge in cuts)]
            sizes[label] += 1
            label_row = {"index": idx, "correct": row["correct"], "sample_count": SAMPLES, "difficulty": label}
            f.write(json.dumps(label_row) + "\n")
    ranges = list(zip((0, *(i + 1 for i in cuts)), (*cuts, SAMPLES), strict=True))
    report = {
        "split": split,
        "questions": total,
        "sample_count_per_question": SAMPLES,
        "total_completions": total * SAMPLES,
        "correct_rate": sum(row["correct"] for row in results.values()) / (total * SAMPLES),
        "histogram_of_correct_counts": dict(sorted(histogram.items())),
        "buckets": {name: {"correct_count_range": bounds, "questions": sizes[name]}
                    for name, bounds in zip(names, reversed(ranges), strict=True)},
    }
    (run / "difficulty-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    split, run, model = args.split, args.out, args.model
    fixed_buckets = None
    if args.boundaries is not None:
        train_report = json.loads(args.boundaries.read_text())
        assert train_report["sample_count_per_question"] == SAMPLES
        fixed_buckets = train_report["buckets"]
    if split == "test" and fixed_buckets is None:
        raise ValueError("Pass training-derived --boundaries when calibrating the test split")
    data = read_split(args.data_dir, split).to_pylist()
    if args.smoke:
        data = data[:8]
    assert all(number(row["reward_model"]["ground_truth"]) is not None for row in data)
    assert extract("We add 20 and 22. The answer is **42**.", "stop")[0] == 42
    assert extract(r"Therefore, \( \boxed{\frac{1}{2}} \).", "stop")[0] == Fraction(1, 2)
    assert extract("The answer is 40.\n#### 42", "stop")[0] == 42
    assert extract("We have 900 and must now subtract", "length")[0] is None

    scores_path = run / "scores.jsonl"
    results = {}
    if scores_path.exists():
        with scores_path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                assert row["sample_count"] == SAMPLES
                results[row["index"]] = row
    pending = [row for row in data if row["extra_info"]["index"] not in results]
    if not pending:
        finalize(results, run, split, fixed_buckets)
        return

    metadata = {
        "split": split, "model": str(model), "samples_per_question": SAMPLES, "smoke": args.smoke,
        "temperature": 1.0, "top_p": 1.0, "max_new_tokens": 512,
        "seed_rule": "42 + training question index", "questions_per_batch": PROMPTS_PER_BATCH,
        "max_concurrent_sequences": 512, "strict_format_required_for_difficulty": False,
        "sampler": "vllm native (FlashInfer sampler disabled)",
    }
    (run / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(
        model=str(model), dtype="bfloat16", tensor_parallel_size=1, seed=42,
        max_model_len=1536, max_num_seqs=512, max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85, enable_prefix_caching=True,
        enable_chunked_prefill=True, enforce_eager=False,
    )
    print(f"Engine ready: {len(pending)} questions, {SAMPLES} completions/question", flush=True)
    started, tokens, processed = time.monotonic(), 0, 0
    with scores_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(pending), PROMPTS_PER_BATCH):
            batch = pending[start : start + PROMPTS_PER_BATCH]
            ids = [row["extra_info"]["index"] for row in batch]
            requests = []
            for row in batch:
                chat = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
                input_ids = tokenizer(chat, add_special_tokens=False).input_ids
                assert len(input_ids) <= 1024
                requests.append({"prompt_token_ids": input_ids})
            params = [SamplingParams(n=SAMPLES, temperature=1.0, top_p=1.0, max_tokens=512, seed=42 + idx)
                      for idx in ids]
            outputs = llm.generate(requests, params, use_tqdm=False)
            for idx, data_row, output in zip(ids, batch, outputs, strict=True):
                assert len(output.outputs) == SAMPLES
                gt_raw = data_row["reward_model"]["ground_truth"]
                gt = number(gt_raw)
                answers, sources, strict = [], [], 0
                for item in sorted(output.outputs, key=lambda x: x.index):
                    ans, category = extract(item.text, item.finish_reason)
                    answers.append(ans)
                    sources.append(category)
                    matches = STRICT.findall(item.text[-300:])
                    strict += bool(matches and matches[-1].replace(",", "") == gt_raw)
                    tokens += len(item.token_ids)
                score_row = {
                    "index": idx, "correct": sum(a == gt for a in answers), "strict_correct": strict,
                    "sample_count": SAMPLES, "answers": [str(a) if a is not None else None for a in answers],
                    "extraction": sources, "length_stops": sum(x.finish_reason == "length" for x in output.outputs),
                }
                results[idx] = score_row
                f.write(json.dumps(score_row) + "\n")
            f.flush()
            processed += len(batch)
            elapsed = time.monotonic() - started
            print(f"questions={len(results)}/{len(data)} completions={len(results) * SAMPLES} "
                  f"output_tps={tokens / elapsed:.1f} completions_per_sec={processed * SAMPLES / elapsed:.2f}", flush=True)
    finalize(results, run, split, fixed_buckets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("train", "test"))
    cli.add_argument("--data-dir", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--boundaries", type=Path)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
