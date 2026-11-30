"""Build a Gaussian curriculum with the historical random run's prompt multiset."""

import argparse
from collections import Counter
from pathlib import Path
import csv
import hashlib
import heapq
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from inputs import ROOT, read_split

BATCH = 256
STEPS = 435
LABELS = ("easy", "medium", "hard", "very_hard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "e2h-g", "step-reward"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run = args.out
    data = read_split(args.data_dir, "train")
    read_split(args.data_dir, "test")
    manifest = ROOT / "manifests/baseline-order.txt"
    base_order = [int(i) for i in manifest.read_text().splitlines()]
    assert len(base_order) == STEPS * BATCH and set(base_order) == set(range(len(data)))
    if args.mode != "e2h-g":
        order = base_order[:8] if args.smoke else base_order
        pq.write_table(data.take(pa.array(order, type=pa.int64())), run / "train.parquet")
        print(f"{args.mode}: replaying {len(order)} prompts in the recorded random order.")
        return

    calibration = args.labels
    labels = LABELS
    records = [json.loads(line) for line in calibration.read_text().splitlines()]
    by_index = {row["index"]: row for row in records}
    assert len(records) == len(by_index) == len(data)
    assert set(by_index) == set(range(len(data)))
    assert all(row["sample_count"] == 16 and 0 <= row["correct"] <= 16 for row in records)
    groups = [labels.index(by_index[i]["difficulty"]) for i in range(len(data))]
    method = {
        "type": "empirical_final_answer_accuracy",
        "labels_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        "samples_per_question": 16,
    }

    k = len(labels)
    mu = (k - 1) * np.sqrt(np.linspace(0, 1, STEPS))
    weights = np.exp(-0.5 * ((np.arange(k) - mu[:, None]) / 0.5) ** 2)
    # Reserve a small minimum for every difficulty, then balance the remaining
    # Gaussian quotas so each difficulty's total exposure is unchanged.
    minimum = int(BATCH * 2 / (k * (k + 1)))
    freq = Counter(base_order)
    totals = np.bincount([groups[i] for i in base_order], minlength=k)
    left_rows = np.full(STEPS, BATCH - k * minimum)
    left_cols = totals - STEPS * minimum
    assert (left_cols > 0).all()
    for _ in range(3000):
        weights *= (left_rows / weights.sum(axis=1))[:, None]
        weights *= left_cols / weights.sum(axis=0)
        if np.max(np.abs(weights.sum(axis=1) - left_rows)) < 1e-8:
            break
    else:
        raise ValueError("Gaussian quotas failed to converge")
    quotas = np.floor(weights).astype(int)
    rem_r, rem_c = left_rows - quotas.sum(axis=1), left_cols - quotas.sum(axis=0)
    for _ in range(int(rem_r.sum())):
        available = (rem_r[:, None] > 0) & (rem_c > 0)
        i, j = np.unravel_index(np.argmax(np.where(available, weights - quotas, -np.inf)), quotas.shape)
        quotas[i, j] += 1
        rem_r[i] -= 1
        rem_c[j] -= 1
    quotas += minimum
    assert (quotas.sum(axis=1) == BATCH).all() and (quotas.sum(axis=0) == totals).all()

    rand = np.random.default_rng(42)
    bins = [[] for _ in labels]
    for i, count in freq.items():
        heapq.heappush(bins[groups[i]], (-count, rand.random(), i))
    order = []
    for q in quotas:
        batch = []
        for pool, amount in zip(bins, q):
            used = [heapq.heappop(pool) for _ in range(int(amount))]
            for remaining, _, i in used:
                batch.append(i)
                if remaining < -1:
                    heapq.heappush(pool, (remaining + 1, rand.random(), i))
        assert len(batch) == BATCH and len(set(batch)) == BATCH
        rand.shuffle(batch)
        order.extend(batch)
    assert Counter(order) == freq and not any(bins)
    assert quotas[:25, 0].sum() > quotas[-25:, 0].sum()
    assert quotas[-25:, -1].sum() > quotas[:25, -1].sum()

    summary = {
        "steps": STEPS,
        "global_batch": BATCH,
        "difficulty_labels": labels,
        "difficulty_method": method,
        "train_bucket_counts": np.bincount(groups, minlength=k).tolist(),
        "matched_exposures_by_bucket": totals.tolist(),
        "unique_questions": len(freq),
        "order_sha256": hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest(),
        "mean_exposures_per_batch_by_quarter": [
            np.round(q.mean(axis=0), 2).tolist() for q in np.array_split(quotas, 4)
        ],
        "gaussian": {"mean_exponent": 0.5, "sigma": 0.5, "minimum_per_bucket": minimum},
    }
    if args.smoke:
        order = order[:8]
    pq.write_table(data.take(pa.array(order, type=pa.int64())), run / "train.parquet")
    with (run / "difficulty-plan.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *labels])
        writer.writerows([i, *q.tolist()] for i, q in enumerate(quotas, start=1))
    (run / "difficulty-plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
