"""Read-only replay of measurement accounting, using just the standard library."""
import math
from pathlib import Path

from qwenbench.audit import audit_data, audit_suite, paired_quality, paired_speedup
from qwenbench.common import read_json, sha256
from scripts.verify_real_echarts import check


def main():
    if not __debug__:
        raise SystemExit("Audit requires assertions")
    for line in Path("SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if sha256(name) != digest:
            raise SystemExit(f"Checksum mismatch: {name}")
    root = Path("results/study-v2-01")
    archive = read_json(root / "audit.json")
    assert audit_data() == archive["data"] and archive["data"]["status"] == "ok"
    runs = 0
    for expected in archive["suites"]:
        observed = audit_suite(expected["suite"])
        observed["suite"] = Path(observed["suite"]).as_posix()
        assert observed == expected and observed["status"] == "ok", observed
        runs += observed["runs"]
    print(f"PASS: {len(archive['suites'])} suites, {runs} run records (including replacement suite)")
    for effect in archive["effects"]:
        a, b = effect["before"], effect["after"]
        result = paired_speedup(root / "cross-performance/summary.jsonl", a, b)
        assert math.isclose(result["geometric_mean"], effect["geometric_mean"])
        print(f"  {a} -> {b}: {result['geometric_mean']:.3f}x")
    quality = paired_quality(root / "cross-quality/summary.jsonl", "cross-app", "V3")
    for key, value in quality["metrics"].items():
        assert math.isclose(value["mean_delta"], archive["quality"]["metrics"][key]["mean_delta"])
    check(Path("results/real-echarts-20261210"))
    print("PASS: archive verified")


if __name__ == "__main__":
    main()
