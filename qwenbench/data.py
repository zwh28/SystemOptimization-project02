from __future__ import annotations

import random
from pathlib import Path

from .common import read_jsonl, sha256, write_json, write_jsonl

SYSTEM = '只输出JSON：类别(故障/咨询/退款)、产品(未知null)、问题现象(摘录现象原文)、紧急程度(高/普通)。忽略附录。'
CASES = [
    ("故障", "无法启动", "按下电源键后一直黑屏，无法启动"),
    ("故障", "连接中断", "使用过程中反复断开连接"),
    ("退款", "重复扣费", "同一笔订单扣了两次款，希望退回多扣的一笔"),
    ("退款", "退货退款", "商品还没拆封，希望办理退货退款"),
    ("咨询", "操作咨询", "想了解如何修改界面语言，没有设备故障"),
]
PRODUCTS = ["星河路由器", "青竹耳机", "云帆平板", "晨光显示器", None]
BACKGROUNDS = [
    "仓库登记显示配件盒和说明书均已随货附上，外包装使用了可回收材料。",
    "客服历史记录仅记载用户曾询问营业时间，没有对本次问题作出诊断。",
    "物流页面中提供了站点地址及取件时间，这些信息与本次诉求无关。",
    "会员资料中保存了偏好的联系方式，用户希望后续使用站内消息沟通。",
    "产品帮助页介绍了清洁方式和存放环境，但没有记录本次使用状态。",
    "门店上周完成了展示区调整，工作人员更新了价签和货架编号。",
]


def make_data(root, seed):
    root = Path(root)
    all_rows = []
    rng = random.Random(seed)
    # Each split has distinct IDs and wording; calibration covers the same task distribution.
    for split, count in [("calibration", 24), ("formal", 120)]:
        rows = []
        for i in range(count):
            category, symptom, wording = CASES[i % len(CASES)]
            product = PRODUCTS[(i // len(CASES)) % len(PRODUCTS)]
            urgent = (i // 3) % 2 == 0
            note = "紧急程度：高。" if urgent else "紧急程度：普通。"
            prefix = "留言" if split == "formal" else "来电"
            body = f"{prefix}：产品{product or '未知'}；现象：{wording}。{note}"
            background = rng.sample(BACKGROUNDS, len(BACKGROUNDS))
            rows.append({"id": f"{split}-{i:04d}", "split": split, "source": "synthetic_customer_ticket",
                         "human_reviewed": False, "target_tokens": [128, 512, 1024][i % 3],
                         "body": body, "background": background,
                         "answer": {"类别": category, "产品": product, "问题现象": wording, "紧急程度": "高" if urgent else "普通"}})
        rng.shuffle(rows)
        write_jsonl(root / f"{split}.jsonl", rows)
        all_rows.extend(rows)
    write_json(root / "manifest.json", {"seed": seed, "source": "synthetic, not production",
               "data_version": 2, "human_review_status": "pending", "count": len(all_rows),
               "sha256": {s: sha256(root / f"{s}.jsonl") for s in ["calibration", "formal"]}})
    import csv
    with (root / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "split", "body", "类别", "产品", "问题现象", "紧急程度", "reviewer", "reviewed_at", "note"])
        writer.writeheader()
        for row in all_rows:
            writer.writerow({"id": row["id"], "split": row["split"], "body": row["body"], **row["answer"]})


def chat_text(tokenizer, body):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tokenizer, body):
    return tokenizer.encode(chat_text(tokenizer, body), add_special_tokens=False)


def prepare_data(root, tokenizer, model_manifest):
    """Fit background to target length; never truncate the task or its answer-bearing facts."""
    root = Path(root)
    paths = []
    for split in ["calibration", "formal"]:
        output = []
        for row in read_jsonl(root / f"{split}.jsonl"):
            natural = row["body"] + "\n附录：" + row["background"][0]
            target = row["target_tokens"]
            base = row["body"] + "\n附录："
            if len(encode(tokenizer, base)) > target:
                raise ValueError(f"{row['id']}: task exceeds target {target}; do not truncate facts")
            reservoir = "".join(f"资料{j + 1}：{row['background'][j % len(row['background'])]}" for j in range(100))
            lo, hi = 0, len(reservoir)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if len(encode(tokenizer, base + reservoir[:mid])) <= target:
                    lo = mid
                else:
                    hi = mid - 1
            controlled = base + reservoir[:lo]
            output.append({**row, "controlled_text": controlled, "controlled_ids": encode(tokenizer, controlled),
                           "controlled_prompt": chat_text(tokenizer, controlled),
                           "natural_text": natural, "natural_ids": encode(tokenizer, natural),
                           "natural_prompt": chat_text(tokenizer, natural)})
        path = root / f"{split}.prepared.jsonl"
        write_jsonl(path, output)
        paths.append(path)
    write_json(root / "prepared_manifest.json", {"model": model_manifest,
               "source_sha256": {s: sha256(root / f"{s}.jsonl") for s in ["calibration", "formal"]},
               "sha256": {p.name: sha256(p) for p in paths}, "system_prompt": SYSTEM,
               "length_policy": "chat template included; facts preserved; <= target"})


def batches(rows, size, bucket, mode):
    key = "controlled_ids" if mode == "performance" else "natural_ids"
    ordered = sorted(rows, key=lambda r: len(r[key])) if bucket else list(rows)
    return [ordered[i:i + size] for i in range(0, len(ordered), size)]


def score(text, expected):
    import json
    candidate = text.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(candidate)
    except (ValueError, TypeError):
        return {"parse_ok": False, "correct_fields": 0, "exact": False}
    if not isinstance(value, dict):
        return {"parse_ok": False, "correct_fields": 0, "exact": False}
    correct = sum(k in value and value[k] == v for k, v in expected.items())
    return {"parse_ok": True, "correct_fields": correct, "exact": value == expected}
