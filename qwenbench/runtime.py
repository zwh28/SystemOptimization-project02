from __future__ import annotations

import importlib.metadata
import inspect
import os
import platform
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .common import read_json, sha256, write_json


def environment():
    packages = {}
    for name in ["torch", "transformers", "triton", "flash-linear-attention", "causal-conv1d", "numpy", "huggingface-hub"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    info = {"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
            "cpu_count": os.cpu_count(), "packages": packages, "wsl": "microsoft" in platform.release().lower()}
    for name, command in {"gpu": ["nvidia-smi", "-q"], "cpu_info": ["lscpu"], "memory": ["free", "-b"]}.items():
        try:
            p = subprocess.run(command, capture_output=True, text=True, timeout=20, errors="replace")
            info[name] = {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            info[name] = {"unavailable": str(exc)}
    try:
        import torch
        info["cuda"] = {"available": torch.cuda.is_available(), "build": torch.version.cuda}
        if torch.cuda.is_available():
            info["cuda"].update(name=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                                  bf16=torch.cuda.is_bf16_supported(), total_memory=torch.cuda.get_device_properties(0).total_memory)
    except ImportError:
        info["cuda"] = {"available": False, "error": "torch not installed"}
    return info


def download_model(config):
    from huggingface_hub import snapshot_download
    path = Path(config["model_dir"])
    snapshot_download(config["model_id"], revision=config["revision"], local_dir=path,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"])
    manifest = {"model_id": config["model_id"], "revision": config["revision"],
                "sha256": {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*"))
                           if p.is_file() and ".cache" not in p.relative_to(path).parts
                           and p.name != "download_manifest.json" and not p.name.endswith(".partial")}}
    write_json(path / "download_manifest.json", manifest)
    return manifest


def model_manifest(config):
    path = Path(config["model_dir"]) / "download_manifest.json"
    result = read_json(path)
    if result["model_id"] != config["model_id"] or result["revision"] != config["revision"]:
        raise ValueError("Local model manifest differs from requested revision")
    return result


def load_tokenizer(config):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_dir"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def implementation_chain(fn):
    """Record actual fallback closures, not just the wrapper's copied __module__."""
    found, seen = [], set()
    def visit(value):
        if not callable(value) or id(value) in seen:
            return
        seen.add(id(value))
        found.append(f"{getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', type(value).__name__)}")
        wrapped = getattr(value, "__wrapped__", None)
        if wrapped:
            visit(wrapped)
        closure = getattr(value, "__closure__", None)
        for cell in closure or ():
            try:
                child = cell.cell_contents
            except ValueError:
                continue
            if inspect.isfunction(child):
                visit(child)
    visit(fn)
    return found


class Runtime:
    def __init__(self, config, spec):
        import torch
        import transformers
        from transformers.models.qwen3_5 import modeling_qwen3_5 as module
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA + BF16 required; CPU results cannot be used as GPU experiments")
        if not transformers.__version__.startswith("5.22.2"):
            raise RuntimeError("Backend adapter is verified against transformers==5.22.2; re-audit before changing it")
        self.torch, self.module, self.spec = torch, module, dict(spec)
        self.calls = Counter()
        self.originals = {}
        self.handles = []
        self.phase = "unmarked"
        self.annotate = False
        self.event_ranges = []
        self.compile_pending = bool(spec.get("compile_decode"))
        self.compilation_first_decode_s = None
        self.model = None
        self.tokenizer = load_tokenizer(config)
        self.backend_before = {name: implementation_chain(getattr(module, name)) for name in
                               ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"]}
        try:
            self._install_backend(spec.get("delta", "auto"))
            kwargs = dict(local_files_only=True, dtype=torch.bfloat16, output_loading_info=True,
                          key_mapping={r"^model\.language_model\.": "model."})
            if spec.get("attention", "auto") != "auto":
                kwargs["attn_implementation"] = spec["attention"]
            started = time.perf_counter()
            self.model, loading = transformers.Qwen3_5ForCausalLM.from_pretrained(config["model_dir"], **kwargs)
            missing = loading.get("missing_keys", [])
            mismatched = loading.get("mismatched_keys", [])
            unexpected = [k for k in loading.get("unexpected_keys", []) if not any(s in k for s in ["visual", "mtp"])]
            if missing or mismatched or unexpected:
                raise RuntimeError(f"Unsafe text weight mapping: missing={list(missing)[:8]}, mismatched={list(mismatched)[:8]}, unexpected={unexpected[:8]}")
            self.model = self.model.to("cuda").eval()
            torch.cuda.synchronize()
            self.load_s = time.perf_counter() - started
            if any("visual" in name for name, _ in self.model.named_parameters()):
                raise RuntimeError("Vision parameters unexpectedly present")
            if any(p.device.type != "cuda" for p in self.model.parameters()):
                raise RuntimeError("CPU offload detected")
            self.attention = self.model.config._attn_implementation
            self.loading = {k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()}
        except BaseException:
            self.close()
            raise

    def _install_backend(self, backend):
        from contextlib import nullcontext
        module = self.module
        replacements = {}
        if backend == "fla":
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            replacements = {"torch_chunk_gated_delta_rule": chunk_gated_delta_rule,
                            "torch_recurrent_gated_delta_rule": fused_recurrent_gated_delta_rule}
        elif backend == "reference":
            replacements = {name: inspect.unwrap(getattr(module, name)) for name in
                            ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"]}
        elif backend != "auto":
            raise ValueError(f"Unknown delta backend {backend}")
        for name in ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"]:
            self.originals[name] = original = getattr(module, name)
            target = replacements.get(name, original)
            signature = inspect.signature(target)
            accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values())
            def counted(*args, _target=target, _name=name, _signature=signature, _accepts=accepts_kwargs, **kwargs):
                self.calls[f"{self.phase}:{_name}"] += 1
                ctx = self.torch.profiler.record_function(f"DeltaNet::{_name}") if self.annotate else nullcontext()
                if not _accepts:
                    kwargs = {k: v for k, v in kwargs.items() if k in _signature.parameters}
                if self.annotate:
                    start_event, end_event = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    cpu_start = time.perf_counter()
                with ctx:
                    output = _target(*args, **kwargs)
                if self.annotate:
                    end_event.record()
                    self.event_ranges.append((_name, start_event, end_event, time.perf_counter() - cpu_start))
                return output
            setattr(module, name, counted)
        self.backend_after = {name: implementation_chain(replacements.get(name, self.originals[name])) for name in self.originals}

    def metadata(self):
        return {"spec": self.spec, "attention_resolved": self.attention, "delta_before": self.backend_before,
                "delta_after": self.backend_after, "calls": dict(self.calls), "load_s": self.load_s,
                "compile_first_decode_s": self.compilation_first_decode_s,
                "parameter_count": sum(p.numel() for p in self.model.parameters()), "loading": self.loading}

    def inputs(self, rows, mode):
        key = "controlled_text" if mode == "performance" else "natural_text"
        from .data import chat_text
        prompt_key = "controlled_prompt" if mode == "performance" else "natural_prompt"
        prompts = [row.get(prompt_key) or chat_text(self.tokenizer, row[key]) for row in rows]
        inputs = self.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        # Validate while still on CPU; no extra GPU synchronization in the measured loop.
        ids_key = "controlled_ids" if mode == "performance" else "natural_ids"
        for row, ids, mask in zip(rows, inputs["input_ids"], inputs["attention_mask"]):
            if ids[mask.bool()].tolist() != row[ids_key]:
                raise ValueError("Measured tokenization differs from frozen token IDs")
        return inputs.to("cuda")

    def _forward(self, *args, **kwargs):
        if self.phase == "decode" and self.spec.get("compile_decode"):
            if not hasattr(self, "compiled_forward"):
                self.compiled_forward = self.torch.compile(self.model.forward, mode="reduce-overhead", fullgraph=False, dynamic=True)
            if self.compile_pending:
                self.torch.cuda.synchronize()
                started = time.perf_counter()
                out = self.compiled_forward(*args, **kwargs)
                self.torch.cuda.synchronize()
                self.compilation_first_decode_s = time.perf_counter() - started
                self.compile_pending = False
                return out
            return self.compiled_forward(*args, **kwargs)
        return self.model(*args, **kwargs)

    @contextmanager
    def phase_ranges(self):
        def pre(_module, _args, kwargs):
            length = kwargs["input_ids"].shape[1] if kwargs.get("input_ids") is not None else kwargs["inputs_embeds"].shape[1]
            self.phase = "decode" if length == 1 else "prefill"
            self._range = self.torch.profiler.record_function(self.phase)
            self._range.__enter__()
            self._phase_begin, self._phase_end = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
            self._phase_begin.record()
            self._phase_cpu = time.perf_counter()
        def post(_module, _args, output):
            self._phase_end.record()
            self.event_ranges.append((self.phase, self._phase_begin, self._phase_end, time.perf_counter() - self._phase_cpu))
            self._range.__exit__(None, None, None)
        self.annotate = True
        h1 = self.model.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = self.model.register_forward_hook(post, always_call=True)
        try:
            yield
        finally:
            h1.remove()
            h2.remove()
            self.annotate = False

    def event_summary(self):
        self.torch.cuda.synchronize()
        groups = {}
        for name, begin, end, cpu_s in self.event_ranges:
            entry = groups.setdefault(name, {"calls": 0, "cuda_event_s": 0.0, "cpu_s": 0.0})
            entry["calls"] += 1
            entry["cuda_event_s"] += begin.elapsed_time(end) / 1000
            entry["cpu_s"] += cpu_s
        return groups

    def generate(self, inputs, mode, config, diagnostic=False):
        """HF generate stays the authoritative end-to-end implementation."""
        options = dict(use_cache=True, pad_token_id=self.tokenizer.pad_token_id,
                       max_new_tokens=config["performance_tokens"] if mode == "performance" else config["quality_tokens"])
        if mode == "performance":
            options.update(do_sample=False, min_new_tokens=config["performance_tokens"], eos_token_id=None,
                           forced_eos_token_id=None)
        else:
            options.update(do_sample=True, **config["sampling"])
        self.phase = "generate"
        if self.spec.get("compile_decode"):
            # HF exposes compile_config only for selected caches. Here hook the same forward
            # used by generate and compile only length-1 calls; prefill remains eager.
            original = self.model.forward
            def forward(*args, **kwargs):
                ids = kwargs.get("input_ids", args[0] if args else None)
                if ids is not None and ids.shape[1] == 1:
                    if not hasattr(self, "compiled_forward"):
                        self.compiled_forward = self.torch.compile(original, mode="reduce-overhead", fullgraph=False, dynamic=True)
                    started = time.perf_counter()
                    out = self.compiled_forward(*args, **kwargs)
                    if self.compile_pending:
                        self.torch.cuda.synchronize()
                        self.compilation_first_decode_s = time.perf_counter() - started
                        self.compile_pending = False
                    return out
                return original(*args, **kwargs)
            self.model.forward = forward
            try:
                return self.model.generate(**inputs, **options)
            finally:
                self.model.forward = original
        return self.model.generate(**inputs, **options)

    def close(self):
        for name, fn in self.originals.items():
            setattr(self.module, name, fn)
        self.model = None
        if hasattr(self, "compiled_forward"):
            del self.compiled_forward
        import gc
        gc.collect()
        self.torch.cuda.empty_cache()


class Telemetry:
    def __init__(self, path, interval):
        self.path, self.interval = Path(path), interval
        self.process, self.stream = None, None

    def __enter__(self):
        self.stream = self.path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,temperature.gpu,clocks.sm,power.draw,power.limit",
                                             "--format=csv", "-lms", str(int(self.interval * 1000))],
                                            stdout=self.stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.stream.write(f"unavailable: {exc}\n")
        return self

    def __exit__(self, *_):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.stream.close()
