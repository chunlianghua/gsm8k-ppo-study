"""Validate that prepared GSM8K splits match the recorded question indices."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SIZES = {"train": 7473, "test": 1319}


def fingerprint(table, split):
    digest = hashlib.sha256()
    if len(table) != SIZES[split]:
        raise ValueError(f"Unexpected {split} split size: {len(table)}")
    for index, row in enumerate(table.to_pylist()):
        info = row["extra_info"]
        if info["index"] != index or info["split"] != split:
            raise ValueError(f"Unexpected GSM8K {split} index at row {index}")
        value = [info["index"], row["prompt"], info["answer"], row["reward_model"]]
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest.update((payload + "\n").encode("utf-8"))
    return digest.hexdigest()


def read_split(data_dir, split):
    table = pq.read_table(data_dir / f"{split}.parquet")
    expected = json.loads((ROOT / "manifests/datasets.json").read_text())[split]["sha256"]
    actual = fingerprint(table, split)
    if actual != expected:
        raise ValueError(f"Prepared GSM8K {split} data differs from the study: {actual}")
    return table
