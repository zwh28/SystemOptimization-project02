"""Independent consistency checks on frozen data and measured artifacts."""
from __future__ import annotations

import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .common import percentile, read_json, read_jsonl, sha256, write_json
from .data import score


def audit_data(root="data"):
    root = Path(root)
    issues, identifiers = [], set()
    counts = {}
    for split, expected_count in [("calibration", 24), ("formal", 120)]:
        rows = read_jsonl(root / f"{split}.jsonl")
        prepared = {r["id"]: r for r in read_jsonl(root / f"{split}.prepared.jsonl")}
        counts[split] = len(rows)
        if len(rows) != expected_count:
            issues.append(f"{split}: expected {expected_count} source rows")
        for row in rows:
            ident, body, answer = row["id"], row["body"], row["answer"]
            if ident in identifiers:
                issues.append(f"{ident}: duplicated ID")
            identifiers.add(ident)
            match = re.search(r"现象：(.*?)。紧急程度：", body)
            if not match or match.group(1) != answer["问题现象"]:
                issues.append(f"{ident}: phenomenon does not match literal facts")
            if "想了解" in body:
                category = "咨询"
            elif any(word in body for word in ["两次款", "退货退款"]):
                category = "退款"
            elif any(word in body for word in ["无法启动", "断开连接"]):
                category = "故障"
            else:
                category = None
            if category != answer["类别"]:
                issues.append(f"{ident}: category rule mismatch")
            if answer["产品"] is None:
                if "产品未知" not in body:
                    issues.append(f"{ident}: unknown product not stated")
            elif answer["产品"] not in body:
                issues.append(f"{ident}: product absent")
            urgency = "高" if "紧急程度：高" in body else "普通"
            if urgency != answer["紧急程度"]:
                issues.append(f"{ident}: urgency mismatch")
            item = prepared.get(ident)
            if item is None or not item["controlled_text"].startswith(body):
                issues.append(f"{ident}: missing or truncated fact-bearing prompt")
            elif not len(item["controlled_ids"]) <= row["target_tokens"]:
                issues.append(f"{ident}: length target exceeded")
        if split == "formal":
            for target in [128, 512, 1024]:
                if sum(r["target_tokens"] == target for r in rows) != 40:
                    issues.append(f"formal: incorrect stratum count for {target}")
    return {"status": "ok" if not issues else "failed", "counts": counts, "issues": issues,
            "human_review": "not substituted; this is rule-based source consistency verification"}


def audit_suite(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    rows = read_jsonl(path / "summary.jsonl")
    issues, groups = [], defaultdict(list)
    data_root = Path(manifest["config"].get("data_root", "data"))
    source = read_jsonl(data_root / f"{manifest['split']}.prepared.jsonl")
    if manifest.get("target"):
        source = [r for r in source if r["target_tokens"] == manifest["target"]]
    if manifest.get("limit"):
        source = source[:manifest["limit"]]
    expected = {r["id"]: r for r in source}
    for row in rows:
        groups[row["name"]].append(row)
        if row["status"] != "ok":
            issues.append(f"{row['name']}/{row['repeat']}: {row['status']}")
            continue
        artifact = Path(row["artifact"])
        requests = read_jsonl(artifact / "requests.jsonl")
        if len(requests) != len(expected) or {r["id"] for r in requests} != set(expected):
            issues.append(f"{artifact}: request identity/count mismatch")
        generated = sum(r["output_tokens"] for r in requests)
        if generated != row["output_tokens"]:
            issues.append(f"{artifact}: inconsistent generated token count")
        if not math.isclose(generated / row["elapsed_s"], row["tokens_per_s"], rel_tol=1e-9):
            issues.append(f"{artifact}: throughput arithmetic mismatch")
        if row["peak_allocated_bytes"] > row["peak_reserved_bytes"]:
            issues.append(f"{artifact}: impossible allocator peaks")
        for q in [.5, .95]:
            value = percentile([r["completion_s"] for r in requests], q)
            recorded = row["request_p50_s" if q == .5 else "request_p95_s"]
            if not math.isclose(value, recorded, rel_tol=1e-9):
                issues.append(f"{artifact}: request percentile mismatch")
        for request in requests:
            if len(request["output_ids"]) != request["output_tokens"]:
                issues.append(f"{artifact}: output-ID count mismatch")
            if manifest["mode"] == "performance" and request["output_tokens"] != manifest["config"]["performance_tokens"]:
                issues.append(f"{artifact}: controlled output length changed")
            if manifest["mode"] == "quality" and request["score"] != score(request["text"], expected[request["id"]]["answer"]):
                issues.append(f"{artifact}: quality score mismatch")
    for spec in manifest["specs"]:
        entries = groups[spec["name"]]
        if len(entries) != manifest["repeats"] or len({r["repeat"] for r in entries}) != manifest["repeats"]:
            issues.append(f"{spec['name']}: incomplete or duplicate repeats")
    return {"suite": str(path), "status": "ok" if not issues else "failed", "issues": issues,
            "runs": len(rows), "requests_per_run": len(expected), "mode": manifest["mode"],
            "summary_sha256": sha256(path / "summary.jsonl")}


def paired_speedup(summary, before, after):
    rows = read_jsonl(summary)
    groups = {name: {r["repeat"]: r for r in rows if r["name"] == name and r["status"] == "ok"} for name in [before, after]}
    repeats = sorted(set(groups[before]) & set(groups[after]))
    ratios = [groups[after][r]["tokens_per_s"] / groups[before][r]["tokens_per_s"] for r in repeats]
    if not ratios:
        return {"status": "missing"}
    logs = [math.log(v) for v in ratios]
    rng = random.Random(20261110)
    boot = [math.exp(statistics.mean(rng.choices(logs, k=len(logs)))) for _ in range(5000)]
    return {"before": before, "after": after, "paired_repeats": len(repeats), "ratios": ratios,
            "geometric_mean": math.exp(statistics.mean(logs)), "bootstrap95": [percentile(boot, .025), percentile(boot, .975)],
            "interpretation": "Five-repeat paired bootstrap describes measured variability, not universal hardware performance."}


def paired_quality(summary, before, after):
    rows = read_jsonl(summary)
    values = {name: defaultdict(list) for name in [before, after]}
    for row in rows:
        if row["name"] not in values or row["status"] != "ok":
            continue
        for request in read_jsonl(Path(row["artifact"]) / "requests.jsonl"):
            values[row["name"]][request["id"]].append(request["score"])
    ids = sorted(set(values[before]) & set(values[after]))
    result = {"before": before, "after": after, "matched_requests": len(ids), "metrics": {}}
    rng = random.Random(20261110)
    for metric in ["correct_fields", "parse_ok", "exact"]:
        divisor = 4 if metric == "correct_fields" else 1
        deltas = [statistics.mean(s[metric] / divisor for s in values[after][ident]) -
                  statistics.mean(s[metric] / divisor for s in values[before][ident]) for ident in ids]
        if not deltas:
            continue
        boot = [statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(3000)]
        result["metrics"][metric] = {"mean_delta": statistics.mean(deltas),
                                       "bootstrap95": [percentile(boot, .025), percentile(boot, .975)]}
    result["interpretation"] = "Paired by request, averaging seeds within request. Synthetic template correlation limits generalization; not proof of equivalence."
    return result
