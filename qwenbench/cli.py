from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import read_json, read_jsonl, select_batch, write_json


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5 evidence-driven inference lab")
    parser.add_argument("--config", default="configs/experiment.json")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data", help="Generate synthetic unreviewed source data")
    data.add_argument("--revise-unreviewed", action="store_true", help="Archive unreviewed pilot data before revising")
    sub.add_parser("download", help="Download exact public checkpoint revision")
    sub.add_parser("prepare", help="Freeze real tokenizer IDs and length-controlled prompts")
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--out", default="results/environment.json")
    doctor.add_argument("--require-gpu", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--specs", required=True)
    run.add_argument("--split", choices=["calibration", "formal"], required=True)
    run.add_argument("--mode", choices=["performance", "quality"], default="performance")
    run.add_argument("--out", required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--repeats", type=int)
    run.add_argument("--resume", action="store_true", help="Preserve completed runs and resume missing work after checking frozen inputs")
    run.add_argument("--target", type=int, choices=[128, 512, 1024], help="Run a controlled input-length stratum separately")
    select = sub.add_parser("select")
    select.add_argument("--summary", required=True)
    select.add_argument("--out", default="configs/selected.json")
    profile = sub.add_parser("profile")
    profile.add_argument("--specs", required=True)
    profile.add_argument("--out", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--specs", required=True, help="JSON list of exactly baseline and candidate")
    verify.add_argument("--out", required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("--inputs", nargs="+", required=True)
    summary.add_argument("--out", required=True)
    rec = sub.add_parser("recommend")
    rec.add_argument("--profile", required=True)
    rec.add_argument("--out", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command == "data":
        from .data import make_data
        if Path("data/formal.jsonl").exists():
            if not args.revise_unreviewed:
                raise FileExistsError("Source data already exists; preserve review and provenance")
            from .common import sha256
            import shutil
            rows = read_jsonl("data/formal.jsonl") + read_jsonl("data/calibration.jsonl")
            if any(r.get("human_reviewed") for r in rows):
                raise RuntimeError("Refusing to replace human-reviewed data")
            archive = Path("data/archive") / sha256("data/formal.jsonl")[:12]
            archive.mkdir(parents=True, exist_ok=False)
            for file in Path("data").iterdir():
                if file.is_file():
                    shutil.copy2(file, archive / file.name)
        make_data("data", config["seed"])
    elif args.command == "doctor":
        from .runtime import environment
        info = environment()
        write_json(args.out, info)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if args.require_gpu and (not info["cuda"]["available"] or not info["cuda"].get("bf16")):
            raise SystemExit("CUDA/BF16 environment not ready")
    elif args.command == "download":
        from .runtime import download_model
        download_model(config)
    elif args.command == "prepare":
        from .runtime import load_tokenizer, model_manifest
        from .data import prepare_data
        prepare_data("data", load_tokenizer(config), model_manifest(config))
    elif args.command == "run":
        from .experiment import run_suite
        specs = read_json(args.specs)
        if not specs or len({s["name"] for s in specs}) != len(specs):
            raise ValueError("Nonempty uniquely named specs required")
        if any(s["batch_size"] not in config["batch_sizes"] for s in specs):
            raise ValueError("Batch size outside preregistered scan")
        run_suite(config, specs, args.split, args.mode, args.out, args.limit, args.repeats, args.target, resume=args.resume)
    elif args.command == "select":
        rows = read_jsonl(args.summary)
        if any(r["mode"] != "performance" or r.get("limit") or r.get("target") for r in rows):
            raise ValueError("Select using full calibration performance runs only")
        if len({json.dumps({k: v for k, v in r["spec"].items() if k not in ["name", "batch_size"]}, sort_keys=True) for r in rows}) != 1:
            raise ValueError("Only vary batch size during batch selection")
        size = select_batch(rows, config["repeats"])
        original = next(r["spec"] for r in rows if r["batch_size"] == size)
        base = {**original, "name": "V0", "batch_size": 1, "bucket": False}
        app = {**original, "name": "V1", "batch_size": size, "bucket": False}
        bucket = {**app, "name": "V2", "bucket": True}
        write_json(args.out, [base, app, bucket])
        print(f"Selected batch={size}; selection source={args.summary}")
    elif args.command == "profile":
        from .experiment import profile
        specs = read_json(args.specs)
        profile(config, specs[-1], args.out)
    elif args.command == "verify":
        from .experiment import verify
        specs = read_json(args.specs)
        if len(specs) != 2:
            raise ValueError("verify needs exactly two specs")
        verify(config, *specs, args.out)
    elif args.command == "summarize":
        from .analysis import summarize
        summarize(args.inputs, args.out)
    elif args.command == "recommend":
        from .analysis import recommend
        print(json.dumps(recommend(args.profile, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
