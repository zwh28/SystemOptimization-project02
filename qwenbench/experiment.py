from __future__ import annotations

import csv
import gc
import itertools
import os
import random
import time
import traceback
from pathlib import Path

from .common import append_jsonl, fingerprint, percentile, read_json, read_jsonl, sha256, write_json, write_jsonl
from .data import batches, encode, score
from .runtime import Runtime, Telemetry, environment, model_manifest


def effective_tokens(ids, eos_ids, pad_id, fixed):
    values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    if fixed:
        return len(values)
    for i, token in enumerate(values):
        if token in eos_ids:
            return i + 1  # EOS is a generated token; subsequent padding is not.
    while values and values[-1] == pad_id:
        values.pop()
    return len(values)


def checked_data(config, split, root="data"):
    manifest = read_json(Path(root) / "prepared_manifest.json")
    expected = model_manifest(config)
    if manifest["model"] != expected:
        raise ValueError("Prepared tokenizer/model revision does not match local model")
    path = Path(root) / f"{split}.prepared.jsonl"
    if sha256(path) != manifest["sha256"][path.name]:
        raise ValueError("Prepared data hash changed; rebuild prepared data")
    if sha256(Path(root) / f"{split}.jsonl") != manifest["source_sha256"][split]:
        raise ValueError("Source data changed after tokenization")
    return read_jsonl(path)


def run_once(runtime, config, rows, spec, mode, repeat, output):
    torch = runtime.torch
    key = "controlled_ids" if mode == "performance" else "natural_ids"
    torch.manual_seed(config["seed"] if mode == "performance" else config["quality_seeds"][repeat % len(config["quality_seeds"])] )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cpu_start = os.times()
    import resource
    usage_start = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    work = batches(rows, spec["batch_size"], spec.get("bucket", False), mode)
    records, batch_records = [], []
    last_progress = start
    real_inputs, padded_inputs, total_outputs = 0, 0, 0
    eos = runtime.model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    for batch_index, batch in enumerate(work):
        begin = time.perf_counter()
        inputs = runtime.inputs(batch, mode)
        real_inputs += sum(len(row[key]) for row in batch)
        padded_inputs += inputs["input_ids"].numel()
        with torch.inference_mode():
            sequences = runtime.generate(inputs, mode, config)
        torch.cuda.synchronize()
        generated = sequences[:, inputs["input_ids"].shape[1]:].cpu()
        texts = runtime.tokenizer.batch_decode(generated, skip_special_tokens=True)
        counts = [effective_tokens(ids, eos_ids, runtime.tokenizer.pad_token_id, mode == "performance") for ids in generated]
        completion = time.perf_counter()
        for row, text, count, ids in zip(batch, texts, counts, generated):
            records.append({"id": row["id"], "batch_index": batch_index, "completion_s": completion - start,
                            "batch_s": completion - begin, "output_tokens": count, "text": text,
                            "output_ids": ids[:count].tolist(), "target_tokens": row["target_tokens"],
                            "score": score(text, row["answer"]) if mode == "quality" else None})
        batch_records.append({"batch_index": batch_index, "size": len(batch), "batch_s": completion - begin})
        total_outputs += sum(counts)
        if completion - last_progress >= 30:
            print(f"progress {spec['name']} repeat={repeat} requests={len(records)}/{len(rows)} elapsed_s={completion-start:.1f}", flush=True)
            last_progress = completion
        del inputs, sequences, generated
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    cpu_end = os.times()
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    scores = [r["score"] for r in records if r["score"] is not None]
    result = {"status": "ok", "elapsed_s": elapsed, "requests": len(rows), "output_tokens": total_outputs,
              "cpu_user_s": cpu_end.user - cpu_start.user, "cpu_system_s": cpu_end.system - cpu_start.system,
              "cpu_util_one_core_percent": 100 * (cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system) / elapsed,
              "voluntary_context_switches": usage_end.ru_nvcsw - usage_start.ru_nvcsw,
              "involuntary_context_switches": usage_end.ru_nivcsw - usage_start.ru_nivcsw,
              "tokens_per_s": total_outputs / elapsed, "requests_per_s": len(rows) / elapsed,
              "request_p50_s": percentile([r["completion_s"] for r in records], .5),
              "request_p95_s": percentile([r["completion_s"] for r in records], .95),
              "padding_ratio": 1 - real_inputs / padded_inputs,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "quality": {"json_parse_rate": sum(s["parse_ok"] for s in scores) / len(scores),
                          "field_accuracy": sum(s["correct_fields"] for s in scores) / sum(len(row["answer"]) for row in rows),
                          "exact_match": sum(s["exact"] for s in scores) / len(scores)} if scores else None}
    # Raw artifact writes are excluded. Sparse console progress (once per 30 s)
    # is included in elapsed_s and uses the same policy for every configuration.
    write_jsonl(output / "requests.jsonl", records)
    write_jsonl(output / "batches.jsonl", batch_records)
    return result


def warmup(runtime, config, rows, spec, mode):
    work = batches(rows, spec["batch_size"], spec.get("bucket", False), mode)
    torch = runtime.torch
    key = "controlled_ids" if mode == "performance" else "natural_ids"
    shapes = {}
    for batch in work:
        shapes.setdefault((len(batch), max(len(r[key]) for r in batch)), batch)
    prepared = list(shapes.values())
    with torch.inference_mode():
        # Compile every input shape before timing, including the final partial batch.
        # At least 3 batches, even when the workload has a single shape.
        for i in range(max(config["warmup_batches"], len(prepared))):
            batch = prepared[i % len(prepared)]
            inputs = runtime.inputs(batch, mode)
            out = runtime.generate(inputs, mode, config)
            del out, inputs
    torch.cuda.synchronize()


def run_suite(config, specs, split, mode, out, limit=None, repeats=None, target=None, resume=False):
    out = Path(out)
    existed=out.exists()
    if existed and not resume:
        raise FileExistsError(f"Refusing to overwrite experiment: {out}")
    out.mkdir(parents=True,exist_ok=resume)
    data_root = Path(config.get("data_root", "data"))
    rows = checked_data(config, split, data_root)
    prepared_sha = sha256(data_root / f"{split}.prepared.jsonl")
    if target is not None:
        rows = [r for r in rows if r["target_tokens"] == target]
    if limit:
        rows = rows[:limit]
    repetitions = repeats if repeats is not None else (config["repeats"] if mode == "performance" else len(config["quality_seeds"]))
    expected={"config":config,"specs":specs,"split":split,"mode":mode,"limit":limit,"target":target,
              "repeats":repetitions,"data_sha256":prepared_sha,"model":model_manifest(config)}
    completed=set()
    if existed:
        previous=read_json(out/'manifest.json')
        if any(previous.get(k)!=v for k,v in expected.items()):
            raise ValueError('Resume refused: frozen workload/model/configuration changed')
        for source in ['qwenbench/runtime.py','qwenbench/data.py','qwenbench/common.py']:
            old_hash=previous.get('source_sha256',{}).get(source)
            if old_hash is not None and old_hash!=sha256(source):
                raise ValueError(f'Resume refused: numerical/data implementation changed: {source}')
        for row in read_jsonl(out/'summary.jsonl') if (out/'summary.jsonl').exists() else []:
            key=(row['name'],row['repeat'])
            if row['status']!='ok' or key in completed or row['name'] not in {s['name'] for s in specs} or row['repeat'] not in range(repetitions):
                raise ValueError('Resume requires unique successful completed records; inspect failures explicitly')
            if not (Path(row['artifact'])/'requests.jsonl').exists():
                raise ValueError('Completed raw requests missing; do not skip this record')
            completed.add(key)
        if len(completed)==len(specs)*repetitions:
            print(f'Already complete, no GPU work: {out}',flush=True)
            return out/'summary.jsonl'
    env = environment()
    if existed:
        for key in ['packages','python']:
            if previous['environment'].get(key)!=env.get(key):
                raise ValueError(f'Resume environment changed: {key}')
        for key in ['name','build','total_memory']:
            if previous['environment'].get('cuda',{}).get(key)!=env.get('cuda',{}).get(key):
                raise ValueError(f'Resume GPU environment changed: {key}')
        append_jsonl(out/'resume-events.jsonl',{'resumed_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'completed_preserved':len(completed),'environment':env,
            'source_sha256':{str(p):sha256(p) for p in sorted(Path('qwenbench').glob('*.py'))}})
    else:
        write_json(out / "manifest.json", {"config": config, "specs": specs, "split": split, "mode": mode,
               "limit": limit, "target": target, "repeats": repetitions, "environment": env, "data_sha256": prepared_sha,
               "model": model_manifest(config), "config_hash": fingerprint(config),
               "source_sha256": {str(p): sha256(p) for p in sorted(Path("qwenbench").glob("*.py"))},
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    failed = set()
    for repeat in range(repetitions):
        order = list(specs)
        random.Random(config["seed"] + repeat).shuffle(order)
        for spec in order:
            name = spec["name"]
            if name in failed or (name,repeat) in completed:
                continue
            dest = out / f"{name}-r{repeat:02d}"
            if dest.exists():
                archive=out/'interrupted'
                archive.mkdir(exist_ok=True)
                dest.rename(archive/f'{dest.name}-{time.time_ns()}')
            dest.mkdir()
            runtime = None
            summary = {"name": name, "repeat": repeat, "split": split, "mode": mode, "batch_size": spec["batch_size"],
                       "bucket": spec.get("bucket", False), "spec": spec, "artifact": str(dest), "limit": limit, "target": target,
                       "data_sha256": prepared_sha}
            try:
                runtime = Runtime(config, spec)
                print(f"start {name} repeat={repeat} split={split} mode={mode} warmup", flush=True)
                warmup_start = time.perf_counter()
                warmup(runtime, config, rows, spec, mode)
                summary["warmup_s"] = time.perf_counter() - warmup_start
                summary["load_s"] = runtime.load_s
                with Telemetry(dest / "gpu.csv", config["telemetry_interval_s"]):
                    summary.update(run_once(runtime, config, rows, spec, mode, repeat, dest))
                write_json(dest / "runtime.json", runtime.metadata())
            except Exception as exc:
                import torch
                is_oom = isinstance(exc, torch.OutOfMemoryError)
                summary.update(status="oom" if is_oom else "error", error=str(exc), traceback=traceback.format_exc())
                # CUDA faults other than OOM may poison the context; do not pretend recovery.
                failed.add(name)
                write_json(dest / "failure.json", summary)
                if not is_oom:
                    append_jsonl(out / "summary.jsonl", summary)
                    raise
            finally:
                if runtime is not None:
                    runtime.close()
                gc.collect()
                import torch
                torch.cuda.empty_cache()
            append_jsonl(out / "summary.jsonl", summary)
            print(f"{name} repeat={repeat} {summary['status']} tokens/s={summary.get('tokens_per_s')}", flush=True)
    return out / "summary.jsonl"


def profile(config, spec, out):
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = checked_data(config, "calibration")
    runtime = Runtime(config, spec)
    try:
        diagnostic_config = {**config, "performance_tokens": config.get("profile_tokens", 16)}
        chosen = sorted(rows, key=lambda r: len(r["controlled_ids"]), reverse=True)[:spec["batch_size"]]
        warmup(runtime, diagnostic_config, chosen, spec, "performance")
        inputs = runtime.inputs(chosen, "performance")
        with torch.inference_mode(), runtime.phase_ranges(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, profile_memory=False, with_stack=False) as prof:
            output = runtime.generate(inputs, "performance", diagnostic_config)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(out / "trace.json"))
        (out / "operators.txt").write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=60), encoding="utf-8")
        operator_rows = [{"name": e.key, "calls": e.count, "self_cpu_us": e.self_cpu_time_total,
                          "self_device_us": e.self_device_time_total, "cpu_us": e.cpu_time_total,
                          "device_us": e.device_time_total} for e in prof.key_averages()]
        write_json(out / "operators.json", operator_rows)
        write_json(out / "cuda_events.json", {"ranges": runtime.event_summary(),
                   "interpretation": "Independent diagnostic CUDA Event ranges include stream/launch waits; no hardware counters or bandwidth claim."})
        phase_metrics = {}
        for phase in ["prefill", "decode"]:
            entry = next((r for r in operator_rows if r["name"] == phase), None)
            if entry:
                phase_metrics[phase] = {"calls": entry["calls"], "cpu_range_s": entry["cpu_us"] / 1e6,
                                        "device_range_s": entry["device_us"] / 1e6 if entry["device_us"] > 0 else None}
                if phase == "decode" and entry["device_us"] > 0:
                    phase_metrics[phase]["diagnostic_device_tokens_per_s"] = entry["calls"] * len(chosen) / (entry["device_us"] / 1e6)
        write_json(out / "phases.json", {"phases": phase_metrics,
                   "interpretation": "Independent profiler ranges, not authoritative wall-clock TTFT or end-to-end throughput."})
        write_json(out / "runtime.json", runtime.metadata())
        write_json(out / "manifest.json", {"config": config, "spec": spec, "ids": [r["id"] for r in chosen],
                   "generated_tokens": output.shape[1] - inputs["input_ids"].shape[1], "diagnostic_only": True,
                   "note": "Phase ranges are diagnostic GPU-inclusive ranges; summing nested ranges double-counts."})
    finally:
        runtime.close()


def verify(config, baseline, candidate, out):
    """Same fixed prefix at prefill and cached decode; compare without autoregressive drift."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = checked_data(config, "calibration")
    fixtures = [[rows[0]], [min(rows, key=lambda r: len(r["controlled_ids"])), max(rows, key=lambda r: len(r["controlled_ids"]))],
                rows[:max(2, baseline["batch_size"], candidate["batch_size"])]]
    expected = []
    for spec_index, spec in enumerate([baseline, candidate]):
        runtime = Runtime(config, spec)
        results = []
        try:
            with torch.inference_mode():
                for fixture in fixtures:
                    inputs = runtime.inputs(fixture, "performance")
                    first = runtime.model(**inputs, use_cache=True, logits_to_keep=1)
                    logits = [first.logits[:, -1].float().cpu()]
                    # Fixed teacher-forced suffix is identical for both backends.
                    suffix = runtime.tokenizer.encode('{"类别":', add_special_tokens=False)[:3]
                    mask = inputs["attention_mask"]
                    cache = first.past_key_values
                    for token in suffix:
                        mask = torch.cat([mask, torch.ones((len(fixture), 1), device="cuda", dtype=mask.dtype)], dim=1)
                        next_ids = torch.full((len(fixture), 1), token, device="cuda", dtype=torch.long)
                        next_inputs = runtime.model.prepare_inputs_for_generation(next_ids, attention_mask=mask, past_key_values=cache, use_cache=True)
                        nxt = runtime.model(**next_inputs, return_dict=True, logits_to_keep=1)
                        logits.append(nxt.logits[:, -1].float().cpu())
                        cache = nxt.past_key_values
                    results.append(torch.stack(logits))
                    del first, cache, inputs
                # Greedy single-vs-batched generation and fresh-cache repeat: record differences.
                tiny = {**config, "performance_tokens": 8}
                grouped = runtime.inputs(fixtures[-1], "performance")
                batch_output = runtime.generate(grouped, "performance", tiny)[:, grouped["input_ids"].shape[1]:].cpu()
                single_outputs = []
                for row in fixtures[-1]:
                    one = runtime.inputs([row], "performance")
                    seq = runtime.generate(one, "performance", tiny)
                    single_outputs.append(seq[0, one["input_ids"].shape[1]:].cpu())
                repeat_output = runtime.generate(grouped, "performance", tiny)[:, grouped["input_ids"].shape[1]:].cpu()
                write_json(out / f"{spec_index}-execution.json", {"spec": spec,
                           "single_batch_token_match": float((torch.stack(single_outputs) == batch_output).float().mean()),
                           "fresh_cache_repeat_match": bool(torch.equal(batch_output, repeat_output)), "runtime": runtime.metadata()})
        finally:
            runtime.close()
        if spec_index == 0:
            expected = results
        else:
            comparisons = []
            for ref, value in zip(expected, results):
                diff = (ref - value).abs()
                finite = bool(torch.isfinite(value).all() and torch.isfinite(ref).all())
                comparisons.append({"finite": finite,
                                    "mean_abs_error": float(diff.mean()) if finite else None, "max_abs_error": float(diff.max()) if finite else None,
                                    "top1_match": float((ref.argmax(-1) == value.argmax(-1)).float().mean())})
            write_json(out / "comparison.json", {"baseline": baseline, "candidate": candidate, "comparisons": comparisons,
                       "interpretation": "Numerical evidence, not a formal proof or automatic quality acceptance."})
