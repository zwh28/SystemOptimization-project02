from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .common import describe, read_json, read_jsonl, write_json

METRICS = ["tokens_per_s", "requests_per_s", "elapsed_s", "request_p50_s", "request_p95_s",
           "padding_ratio", "peak_allocated_bytes", "peak_reserved_bytes"]


def summarize(paths, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    manifests = []
    for path in paths:
        path = Path(path)
        manifests.append({"path": str(path), "manifest": read_json(path.parent / "manifest.json")})
        for row in read_jsonl(path):
            grouped[(row["name"], row["split"], row["mode"], row["data_sha256"], row.get("target"), str(path.parent))].append(row)
    table = []
    for (name, split, mode, data_hash, target, suite), rows in grouped.items():
        ok = [r for r in rows if r["status"] == "ok"]
        item = {"name": name, "split": split, "mode": mode, "target": target, "suite": suite, "data_sha256": data_hash,
                "limit": rows[0].get("limit"), "requests_per_run": ok[0]["requests"] if ok else None,
                "ok_runs": len(ok), "failed_runs": len(rows) - len(ok)}
        for metric in METRICS:
            stat = describe(r[metric] for r in ok)
            item[metric + "_mean"], item[metric + "_std"] = stat["mean"], stat["std"]
        for metric in ["json_parse_rate", "field_accuracy", "exact_match"]:
            stat = describe(r["quality"][metric] for r in ok if r.get("quality"))
            item[metric + "_mean"], item[metric + "_std"] = stat["mean"], stat["std"]
        table.append(item)
    if table:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write_json(out / "summary.json", table)
    write_json(out / "inputs.json", manifests)
    _plots(table, out)
    _report(table, manifests, out)
    return table


def _plots(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in table if r["mode"] == "performance" and r["tokens_per_s_mean"] is not None]
    if not rows:
        return
    labels = [f"{r['name']}\n{r['split']} n={r.get('requests_per_run')} L={r.get('target') or 'mixed'}" for r in rows]
    for key, label, filename, divisor in [
        ("tokens_per_s", "Output tokens / s", "throughput", 1),
        ("peak_allocated_bytes", "Peak allocated GiB", "memory", 1024 ** 3),
        ("request_p95_s", "Offline completion p95 (s)", "latency", 1),
    ]:
        fig, ax = plt.subplots(figsize=(max(7, len(rows) * .8), 4.5))
        ax.bar(range(len(rows)), [r[key + "_mean"] / divisor for r in rows],
               yerr=[r[key + "_std"] / divisor for r in rows], capsize=3)
        ax.set_xticks(range(len(rows)), labels, rotation=30, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        fig.savefig(out / f"{filename}.png", dpi=180)
        fig.savefig(out / f"{filename}.svg")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for row in rows:
        ax.scatter(row["request_p95_s_mean"], row["tokens_per_s_mean"])
        ax.annotate(f"{row['name']} L={row.get('target') or 'mixed'}", (row["request_p95_s_mean"], row["tokens_per_s_mean"]))
    ax.set(xlabel="Offline completion p95 (s)", ylabel="Output tokens / s")
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=180)
    plt.close(fig)


def _report(table, manifests, out):
    lines = ["# Qwen3.5-0.8B 推理性能实验：数据报告", "",
             "本文件由原始日志生成。未测量的阶段、缺失硬件指标和人工核查不能由此文件替代。", "",
             "## 研究意义与方法", "",
             "在消费级 GPU 上研究固定模型文本推理，按照基准、应用调优、系统诊断、第二层优化、验证的顺序开展。", "",
             "工作负载为模拟中文客服工单抽取，不是生产数据；人工核验状态见 data/manifest.json。", "",
             "## 实验结果", "", "|配置|集合|输入档位|模式|成功轮数|输出 tokens/s（均值±标准差）|峰值 allocated GiB|字段准确率|",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for row in table:
        if row["tokens_per_s_mean"] is None:
            lines.append(f"|{row['name']}|{row['split']}|{row.get('target') or '混合'}|{row['mode']}|0|失败，见原始日志|—|—|")
            continue
        quality = row["field_accuracy_mean"]
        lines.append(f"|{row['name']}|{row['split']}|{row.get('target') or '混合'}|{row['mode']}|{row['ok_runs']}|"
                     f"{row['tokens_per_s_mean']:.2f} ± {row['tokens_per_s_std']:.2f}|"
                     f"{row['peak_allocated_bytes_mean'] / 1024 ** 3:.3f}|{quality if quality is not None else '不适用'}|")
    formal = [r for r in table if r["split"] == "formal" and r["mode"] == "performance"]
    lines += ["", "## 解释边界", "",
              "- 请求延迟为全部任务同时就绪后的离线完成时间，包含队列等待，不是在线服务延迟。",
              "- 默认后端基线与参考实现消融必须区分；跨环境比较须核对 inputs.json。",
              "- 校准数据只用于选参；正式数据才用于报告正式效果。",
              "- 不能仅从利用率推断显存带宽瓶颈。算子执行证据见 profile 的时间线与后端日志。",
              "- 均值±标准差不构成显著性检验；收益是否超出波动需结合配对轮次和重复测量判断。", "",
              "## 待完成的研究论证", "",
              "逐项引用 trace 和原始日志解释热点、优化原因、第二层执行变化、数值验证和任务质量变化。",
              "相关工作依据 docs/references.md；未进行同条件实测的外部数字不可直接作为加速对照。", "",
              "## 验收状态", "",
              f"正式性能配置数：{len(formal)}。本报告不自动宣布两层优化成立；使用验收清单核对。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def recommend(profile_dir, out):
    """Generate evidence-based candidate, never invent a hotspot before profiling."""
    profile_dir = Path(profile_dir)
    metadata = read_json(profile_dir / "runtime.json")
    ops = read_json(profile_dir / "operators.json")
    rule_time = sum(r["device_us"] for r in ops if r["name"].startswith("DeltaNet::torch_"))
    self_time = sum(max(0, r["self_device_us"]) for r in ops if not r["name"].startswith(("DeltaNet::", "prefill", "decode")))
    chains = metadata["delta_before"]
    uses_fla = any("fla." in fn for name, chain in chains.items() if "gated_delta_rule" in name for fn in chain)
    evidence = {"profile": str(profile_dir), "delta_rule_device_us": rule_time,
                "observed_fla": uses_fla, "kernel_self_device_us": self_time,
                "rule_fraction_estimate": rule_time / self_time if self_time else None,
                "warning": "Inclusive range estimate; inspect trace for overlap and CPU launch gaps."}
    events_path = profile_dir / "cuda_events.json"
    if events_path.exists():
        events = read_json(events_path)["ranges"]
        event_rule = sum(v["cuda_event_s"] for k, v in events.items() if k.startswith("torch_") and "gated_delta_rule" in k)
        event_total = sum(events.get(k, {}).get("cuda_event_s", 0) for k in ["prefill", "decode"])
        evidence["cuda_event_rule_fraction"] = event_rule / event_total if event_total else None
        if rule_time == 0 and event_total:
            rule_time, self_time = event_rule * 1e6, event_total * 1e6
            evidence["selection_evidence"] = "CUDA Events; profiler device activities unavailable, not treated as zero performance"
    if not uses_fla and rule_time > 0 and (not self_time or rule_time / self_time >= .10):
        evidence.update(candidate="fla", reason="Measured DeltaNet reference rule is a material GPU hotspot; test FLA next.")
    elif metadata["attention_resolved"] == "eager":
        evidence.update(candidate="sdpa", reason="Default full attention is eager; measure SDPA with DeltaNet fixed.")
    else:
        evidence.update(candidate="inspect", reason="No automatic candidate justified; inspect CPU gaps before compile. No optimization claimed.")
    write_json(out, evidence)
    return evidence
