"""Run only after a study's measurements finish; no invented missing observations."""
import sys
from pathlib import Path

from qwenbench.audit import audit_data, audit_suite, paired_quality, paired_speedup
from qwenbench.common import write_json

root = Path(sys.argv[1])
suites = [p.parent for p in root.rglob("summary.jsonl") if (p.parent / "manifest.json").exists()]
calibration = Path(sys.argv[2] if len(sys.argv)>2 else 'results/calibration-v2-01')
if (calibration/'summary.jsonl').exists():
    suites.append(calibration)
result = {"data": audit_data(), "suites": [audit_suite(p) for p in suites]}
if (root / "cross-performance/summary.jsonl").exists():
    result["effects"] = [paired_speedup(root / "cross-performance/summary.jsonl", a, b) for a, b in
                         [("cross-base", "cross-app"), ("cross-base", "cross-kernel"), ("cross-app", "V3"), ("cross-base", "V3")]]
if (root / "cross-quality/summary.jsonl").exists():
    result["quality"] = paired_quality(root / "cross-quality/summary.jsonl", "cross-app", "V3")
write_json(root / "audit.json", result)
print(result["data"]["status"], "suites", len(suites), "failures", sum(s["status"] != "ok" for s in result["suites"]))
if result["data"]["status"] != "ok" or any(s["status"] != "ok" for s in result["suites"]):
    raise SystemExit(1)
