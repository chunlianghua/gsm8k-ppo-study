"""Compare step 435 on the same complete GSM8K test set."""

import argparse
import json
import statistics
from pathlib import Path

from inputs import ROOT, read_split
from step_match import matched_events, reference_points
from verl.utils.reward_score.gsm8k import compute_score


def prompt_key(row):
    prompt = row["input"].partition("\nuser\n")[2].rpartition("\nassistant\n")[0]
    return prompt, row["gts"]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--runs", type=Path, required=True)
parser.add_argument("--test-labels", type=Path, default=ROOT / "manifests/difficulty-test.jsonl")
args = parser.parse_args()
test = read_split(args.data_dir, "test").to_pylist()
refs = {(r["prompt"][0]["content"], r["reward_model"]["ground_truth"]): r["extra_info"] for r in test}
assert len(refs) == len(test)
labels = {r["index"]: r for r in map(json.loads, args.test_labels.read_text().splitlines())}
assert set(labels) == set(range(len(test))) and all(r["sample_count"] == 16 for r in labels.values())
records = {}
for name in ("baseline", "e2h-g", "step-reward"):
    path = args.runs / name / "validation/435.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing final validation: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(refs) and {prompt_key(row) for row in rows} == set(refs)
    scores = {}
    for row in rows:
        key = prompt_key(row)
        ref = refs[key]
        gt = key[1]
        score = compute_score(row["output"], gt)
        assert score == row["score"]
        points = reference_points(ref["answer"], gt)
        events = matched_events(row["output"], ref["answer"], gt)
        scores[ref["index"]] = score, len(points), len(events), sum(e[1] for e in events)
    records[name] = scores

baseline = sum(x[0] for x in records["baseline"].values())
n = len(test)
print("| Run | Correct | Final accuracy | Change vs baseline | Reference steps hit | Mean intermediate reward |")
print("|---|---:|---:|---:|---:|---:|")
for name, rows in records.items():
    total, points, hits = [sum(r[i] for r in rows.values()) for i in range(3)]
    bonus = statistics.mean(r[3] for r in rows.values())
    print(f"| {name} | {total:g}/{n} | {100*total/n:.2f}% | {100*(total-baseline)/n:+.2f} pp | {hits}/{points} | {bonus:.3f} |")
print()
print("| Difficulty | Questions | Baseline | E2H-G | Step reward |")
print("|---|---:|---:|---:|---:|")
for label in ("easy", "medium", "hard", "very_hard"):
    ids = [i for i, x in labels.items() if x["difficulty"] == label]
    scores = [100 * statistics.mean(r[i][0] for i in ids) for r in records.values()]
    print(f"| {label} | {len(ids)} | " + " | ".join(f"{v:.2f}%" for v in scores) + " |")
