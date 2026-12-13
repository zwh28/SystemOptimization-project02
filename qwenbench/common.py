from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def describe(values):
    values = list(values)
    if not values:
        return {"n": 0, "mean": None, "std": None}
    return {"n": len(values), "mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def select_batch(rows, repeats):
    """Conservative one-standard-deviation tie rule; never select on formal data."""
    groups = {}
    for row in rows:
        if row.get("split") != "calibration":
            raise ValueError("Batch selection must use calibration data only")
        groups.setdefault(row["batch_size"], []).append(row)
    candidates = {}
    for batch, entries in groups.items():
        if len(entries) == repeats and all(r["status"] == "ok" for r in entries):
            candidates[batch] = describe(r["tokens_per_s"] for r in entries)
    if not candidates:
        raise RuntimeError("No batch size completed every calibration repeat")
    best = max(candidates, key=lambda b: candidates[b]["mean"])
    lower = candidates[best]["mean"] - candidates[best]["std"]
    return min(b for b, s in candidates.items() if s["mean"] + s["std"] >= lower)
