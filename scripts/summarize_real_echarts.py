"""Audit real-issue results and preserve paired performance effects."""
import argparse
from pathlib import Path

from qwenbench.audit import audit_suite, paired_speedup
from qwenbench.common import describe, read_jsonl, write_json

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
out = parser.parse_args().out
audits = [audit_suite(out / mode) for mode in ("performance", "quality")]
assert all(audit["status"] == "ok" for audit in audits), audits
summary = {"audits": audits, "effects": [], "performance": {}, "quality": {}}
perf = out / "performance/summary.jsonl"
for before, after in (
    ("cross-base", "cross-app"), ("cross-base", "cross-kernel"),
    ("cross-app", "V3"), ("cross-base", "V3"),
):
    summary["effects"].append(paired_speedup(perf, before, after))
for mode in ("performance", "quality"):
    rows = read_jsonl(out / mode / "summary.jsonl")
    for name in ("cross-base", "cross-app", "cross-kernel", "V3"):
        trials = [row for row in rows if row["name"] == name]
        stats = {key: describe(t[key] for t in trials) for key in (
            "tokens_per_s", "requests_per_s", "elapsed_s", "request_p95_s",
            "padding_ratio", "peak_allocated_bytes", "peak_reserved_bytes")}
        if mode == "quality":
            trials_requests = [request for trial in trials for request in
                               read_jsonl(Path(trial["artifact"]) / "requests.jsonl")]
            stats.update({key: describe(t["quality"][key] for t in trials)
                          for key in ("json_parse_rate", "field_accuracy", "exact_match")})
            stats["by_category"] = {}
            for label in ("bug", "feature"):
                ids = {r["id"] for r in read_jsonl(out / "data/formal.jsonl")
                       if r["answer"]["category"] == label}
                selected = [r for r in trials_requests if r["id"] in ids]
                stats["by_category"][label] = sum(r["score"]["correct_fields"] for r in selected) / len(selected)
        summary[mode][name] = stats
write_json(out / "audit-and-effects.json", summary)
print("Audited both real workload suites.")
