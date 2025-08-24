#!/usr/bin/env python3
"""
bench.py — Portable AI model benchmarking CLI (Python 3.10+)

Benchmark text generation across multiple providers with apples‑to‑apples metrics:
throughput (tokens/sec), TTFT, per‑token latency p50/p95, and best-effort system/GPU
utilization. Saves structured artifacts (JSONL + CSV) and optional PNG plots.

Quick examples
--------------
# Ollama (local)
python bench.py --provider ollama --model llama3:8b --max_new_tokens 256 --trials 5 --warmup 1

# OpenAI (hosted/local compatible; requires OPENAI_API_KEY)
python bench.py --provider openai --model gpt-4o-mini --max_new_tokens 128 --trials 3 --warmup 1

# With an explicit prompt file and charts disabled
python bench.py --provider ollama --model mistral:7b --prompt_file prompt.txt --no-plots

Outputs
-------
- <outdir>/results.jsonl  : one JSON object per line (header + per-trial rows)
- <outdir>/summary.csv    : aggregate statistics by (provider, model, params)
- <outdir>/plots/*.png    : optional charts (disable with --no-plots)
- Console table           : compact summary for quick comparison

Dependencies
------------
- Standard library + minimal extras: requests, psutil, pydantic, tqdm
- Optional for plots: matplotlib (omitted if --no-plots)

Providers implemented
---------------------
- ollama  : local HTTP API (/api/chat, stream=true)
- openai  : Chat Completions API (stream)
- vllm    : (stub adapter scaffold; TODO)
- hf      : (stub adapter scaffold; TODO)

Notes on token counting
-----------------------
- Ollama: uses provider-reported prompt_eval_count and eval_count when available.
- OpenAI (streaming): usage is not returned in-stream; token counts are estimated
  using a 4 characters ≈ 1 token heuristic and recorded as such in `metrics.note`.

Determinism
-----------
- --seed is forwarded to both providers (OpenAI `seed` field; Ollama `options.seed`).
  Providers may not guarantee full determinism; this is noted in results.

Power & Utilization
-------------------
- Best-effort GPU metrics via `nvidia-smi` (or `rocm-smi` if present). If unavailable,
  runs normally and records "gpu": "unavailable".
- CPU/RAM via psutil. Metrics are sampled during each trial.

Self-test
---------
- `--selftest` runs a small, local dummy provider with streaming to validate
  timing, JSONL/CSV schema, and plotting (unless --no-plots).

Copyright
---------
MIT License — Use at your own risk.

"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import platform
import queue
import random
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

import psutil
import requests
from pydantic import BaseModel, Field
from tqdm import tqdm

# ----------------------------
# Small utilities
# ----------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def approx_tokens_from_chars(n_chars: int) -> int:
    # Practical rule of thumb: ~4 chars ≈ 1 token (English/Code mix)
    return max(1, math.ceil(n_chars / 4))

def pad_text_to_target_tokens(base: str, target_tokens: int) -> str:
    """Pad/synthesize text to roughly hit a target token count using a neutral filler."""
    target_chars = target_tokens * 4
    if len(base) >= target_chars:
        return base
    filler = (
        "\n\n" +
        "/* FILLER: This padding exists only to reach target prompt length for benchmarking.\n"
        "   It does not affect semantics. The quick brown fox jumps over the lazy dog. */\n"
    )
    # Grow geometrically, then trim.
    buf = io.StringIO()
    buf.write(base)
    while buf.tell() < target_chars:
        buf.write(filler)
        if buf.tell() > target_chars * 1.2:
            break
    s = buf.getvalue()
    return s[:target_chars]

def percentile(values: List[float], p: float) -> float:
    """Compute percentile (0-100) with linear interpolation."""
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    d0 = xs[f] * (c - k)
    d1 = xs[c] * (k - f)
    return d0 + d1

def sizeof_mb(x_bytes: Optional[int]) -> Optional[float]:
    return None if x_bytes is None else round(x_bytes / (1024 * 1024), 2)

def parse_tags(s: Optional[str]) -> Dict[str, str]:
    if not s:
        return {}
    out: Dict[str, str] = {}
    for part in s.split(","):
        if not part.strip():
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[part.strip()] = ""
    return out

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


# ----------------------------
# CLI defaults / built-in prompt
# ----------------------------

DEFAULT_PROMPT = """You are a helpful coding assistant. Read the following instructions and produce a concise, correct answer with a brief explanation and a code sample.

Task:
Write a Python function `top_k_frequent(words, k)` that returns the top-k most frequent words from a list, breaking ties by lexicographical order. Provide a doctest.

Constraints:
- Must be O(n log n) or better.
- Avoid external libraries.

Discuss trade-offs briefly, then present the function and doctest.
"""

# ----------------------------
# Environment / hardware probing
# ----------------------------

def cmd_exists(name: str) -> bool:
    from shutil import which
    return which(name) is not None

def run_cmd(args: List[str]) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", str(e)

def detect_nvidia() -> Dict[str, Any]:
    if not cmd_exists("nvidia-smi"):
        return {"present": False, "reason": "nvidia-smi not found"}
    info: Dict[str, Any] = {"present": True, "gpus": []}
    rc, out, err = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if rc == 0:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                info["gpus"].append({
                    "name": parts[0],
                    "mem_total_mb": int(parts[1]),
                    "driver_version": parts[2],
                })
    rc2, out2, err2 = run_cmd(["nvidia-smi"])
    cuda_ver = None
    if rc2 == 0:
        m = re.search(r"CUDA Version:\s*([0-9.]+)", out2)
        if m:
            cuda_ver = m.group(1)
    info["cuda_version"] = cuda_ver
    return info

def detect_amd() -> Dict[str, Any]:
    # ROCm / AMD best-effort
    if not cmd_exists("rocm-smi"):
        return {"present": False, "reason": "rocm-smi not found"}
    info: Dict[str, Any] = {"present": True, "gpus": []}
    # Try a few queries; tolerate failures
    rc, out, err = run_cmd(["rocm-smi", "--showproductname", "--showdriverversion"])
    if rc == 0:
        # Parse simple lines "GPU[0]          : <name>"
        gnames = re.findall(r"GPU\[\d+\]\s*:\s*(.+)", out)
        drv = None
        m = re.search(r"Driver version:\s*([^\s]+)", out)
        if m:
            drv = m.group(1)
        for name in gnames:
            info["gpus"].append({"name": name.strip(), "driver_version": drv})
    # Try to get VRAM total
    rc2, out2, err2 = run_cmd(["rocm-smi", "--showmeminfo", "vram"])
    if rc2 == 0:
        # lines like: "VRAM Total (B): 17163091968"
        mtot = re.findall(r"VRAM Total \(B\):\s*(\d+)", out2)
        if mtot:
            mb = int(mtot[0]) / (1024*1024)
            if info["gpus"]:
                info["gpus"][0]["mem_total_mb"] = int(mb)
    # ROCm version
    rc3, out3, err3 = run_cmd(["rocm-smi", "--showversions"])
    rocm_ver = None
    if rc3 == 0:
        m = re.search(r"ROCm Version:\s*([0-9.]+)", out3)
        if m:
            rocm_ver = m.group(1)
    info["rocm_version"] = rocm_ver
    return info

def gather_hardware_env() -> Dict[str, Any]:
    uname = platform.uname()
    cpu_freq = psutil.cpu_freq()
    vm = psutil.virtual_memory()

    hw = {
        "cpu": {
            "machine": uname.machine,
            "processor": platform.processor(),
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "max_freq_mhz": int(cpu_freq.max) if cpu_freq and cpu_freq.max else None,
        },
        "ram": {
            "total_mb": int(vm.total / (1024*1024)),
        },
        "gpu": {
            "nvidia": detect_nvidia(),
            "amd": detect_amd(),
        },
        "os": {
            "system": uname.system,
            "release": uname.release,
            "version": uname.version,
        },
        "python": {
            "version": sys.version.split()[0],
        },
        "libs": {
            "requests": getattr(requests, "__version__", None),
            "psutil": getattr(psutil, "__version__", None),
        },
    }
    return hw


# ----------------------------
# Resource sampler (CPU/GPU/power)
# ----------------------------

class ResourcePoller:
    """
    Periodically sample CPU %, process RSS, and (if available) GPU util/VRAM/power via nvidia-smi.
    """
    def __init__(self, record_power: bool, interval_sec: float = 0.2):
        self.interval = interval_sec
        self.record_power = record_power
        self.stop_ev = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.samples_cpu: List[float] = []
        self.samples_sys_mem_used: List[int] = []
        self.samples_proc_rss: List[int] = []
        self.samples_gpu_util: List[float] = []
        self.samples_gpu_mem_mb: List[float] = []
        self.samples_gpu_power_w: List[float] = []
        self._has_nvidia = cmd_exists("nvidia-smi")
        self._proc = psutil.Process(os.getpid())
        # Prime CPU percent to start measurement window
        psutil.cpu_percent(interval=None)

    def _sample_once(self):
        # CPU and memory
        self.samples_cpu.append(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        self.samples_sys_mem_used.append(vm.used)
        try:
            self.samples_proc_rss.append(self._proc.memory_info().rss)
        except psutil.Error:
            self.samples_proc_rss.append(0)

        # GPU (NVIDIA)
        if self._has_nvidia:
            # Query all GPUs in one shot
            fields = ["memory.used", "utilization.gpu"]
            if self.record_power:
                fields.append("power.draw")
            rc, out, err = run_cmd(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
            if rc == 0 and out.strip():
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                mem_vals = []
                util_vals = []
                power_vals = []
                for ln in lines:
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 2:
                        try:
                            mem_vals.append(float(parts[0]))
                            util_vals.append(float(parts[1]))
                            if self.record_power and len(parts) >= 3:
                                power_vals.append(float(parts[2]))
                        except ValueError:
                            pass
                if mem_vals:
                    # Track max across GPUs at this timestamp
                    self.samples_gpu_mem_mb.append(max(mem_vals))
                if util_vals:
                    # Track average util across GPUs at this timestamp
                    self.samples_gpu_util.append(sum(util_vals) / len(util_vals))
                if power_vals:
                    self.samples_gpu_power_w.append(sum(power_vals) / len(power_vals))

    def _run(self):
        while not self.stop_ev.is_set():
            self._sample_once()
            time.sleep(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> Dict[str, Any]:
        self.stop_ev.set()
        if self.thread:
            self.thread.join(timeout=1.0)
        # Aggregate
        res = {
            "cpu_util_avg_pct": round(sum(self.samples_cpu) / len(self.samples_cpu), 2) if self.samples_cpu else None,
            "cpu_mem_process_max_mb": sizeof_mb(max(self.samples_proc_rss)) if self.samples_proc_rss else None,
            "cpu_mem_system_max_mb": sizeof_mb(max(self.samples_sys_mem_used)) if self.samples_sys_mem_used else None,
            "gpu_mem_max_mb": round(max(self.samples_gpu_mem_mb), 2) if self.samples_gpu_mem_mb else None,
            "gpu_util_avg_pct": round(sum(self.samples_gpu_util) / len(self.samples_gpu_util), 2) if self.samples_gpu_util else None,
            "gpu_power_avg_w": round(sum(self.samples_gpu_power_w) / len(self.samples_gpu_power_w), 2) if self.samples_gpu_power_w else None,
        }
        return res


# ----------------------------
# Provider interface & adapters
# ----------------------------

class Provider:
    name: str

    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        """Return (prepared_prompt, approx_input_tokens)."""
        raise NotImplementedError

    def generate(self, prompt_text: str, params: Dict[str, Any]) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Streaming generation. Yield dicts:
          { "token": str, "t": float } (monotonic perf_counter seconds)
        Return final info dict with optional fields:
          { "input_tokens": int|None, "output_tokens": int|None, "note": str|None }
        """
        raise NotImplementedError

    def count_tokens(self, text: str) -> Optional[int]:
        """Best-effort count; return None if unknown."""
        return None

    def model_card(self) -> Dict[str, Any]:
        """Best-effort model metadata."""
        return {}

class OllamaProvider(Provider):
    def __init__(self, model: str, base_url: Optional[str], timeout: float, seed: Optional[int]):
        self.name = "ollama"
        self.model = model
        self.base = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout
        self.seed = seed

    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        prepared = pad_text_to_target_tokens(prompt_text, input_tokens) if input_tokens else prompt_text
        approx_in = approx_tokens_from_chars(len(prepared))
        return prepared, approx_in

    def generate(self, prompt_text: str, params: Dict[str, Any]) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        url = f"{self.base}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": True,
            "options": {
                "temperature": params.get("temperature"),
                "num_predict": params.get("max_new_tokens"),
            },
        }
        stop = params.get("stop")
        if stop:
            payload["options"]["stop"] = stop
        if self.seed is not None:
            payload["options"]["seed"] = int(self.seed)

        t0 = time.perf_counter()
        first_token_time: Optional[float] = None
        out_texts: List[str] = []
        done_info: Dict[str, Any] = {}

        try:
            with requests.post(url, json=payload, timeout=self.timeout, stream=True) as resp:
                resp.raise_for_status()
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    # Typical stream chunks:
                    # { "message": {"role":"assistant","content":"<piece>"}, "done": false, ... }
                    # Final:
                    # { "done": true, "eval_count": N, "prompt_eval_count": M, ... }
                    if obj.get("done"):
                        done_info = obj
                        break
                    msg = obj.get("message") or {}
                    content = msg.get("content") or ""
                    if content:
                        t = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = t
                        out_texts.append(content)
                        yield {"token": content, "t": t}
        except Exception as e:
            raise

        # Final info
        note = None
        input_tokens = done_info.get("prompt_eval_count")
        output_tokens = done_info.get("eval_count")
        if input_tokens is None or output_tokens is None:
            # Fallback heuristic if Ollama didn't return counts (older versions)
            full_out = "".join(out_texts)
            input_tokens = approx_tokens_from_chars(len(prompt_text))
            output_tokens = approx_tokens_from_chars(len(full_out))
            note = "ollama_token_counts_missing; used 4char/token heuristic"
        return {"input_tokens": input_tokens, "output_tokens": output_tokens, "note": note}

    def model_card(self) -> Dict[str, Any]:
        url = f"{self.base}/api/show"
        try:
            r = requests.post(url, json={"name": self.model}, timeout=5)
            if r.ok:
                obj = r.json()
                return {
                    "family": (obj.get("model_info") or {}).get("family"),
                    "parameter_size": (obj.get("details") or {}).get("parameter_size"),
                    "quantization_level": (obj.get("details") or {}).get("quantization_level") or (obj.get("model_info") or {}).get("quantization_level"),
                }
        except Exception:
            pass
        return {}

class OpenAIProvider(Provider):
    def __init__(self, model: str, base_url: Optional[str], timeout: float, seed: Optional[int], api_key: Optional[str]):
        self.name = "openai"
        self.model = model
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout
        self.seed = seed
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        prepared = pad_text_to_target_tokens(prompt_text, input_tokens) if input_tokens else prompt_text
        approx_in = approx_tokens_from_chars(len(prepared))
        return prepared, approx_in

    def generate(self, prompt_text: str, params: Dict[str, Any]) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for provider=openai")
        url = f"{self.base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": params.get("temperature"),
            "max_tokens": params.get("max_new_tokens"),
            "stream": True,
        }
        stop = params.get("stop")
        if stop:
            body["stop"] = stop
        if self.seed is not None:
            # OpenAI supports seed, but determinism is not guaranteed across all models
            body["seed"] = int(self.seed)

        out_fragments: List[str] = []
        first_token_time: Optional[float] = None

        with requests.post(url, headers=headers, json=body, timeout=self.timeout, stream=True) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                # obj["choices"][0]["delta"] may have {"role":"assistant"} or {"content":"..."}
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    t = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = t
                    out_fragments.append(content)
                    yield {"token": content, "t": t}

        # Token counts not available in streaming responses; estimate
        full_out = "".join(out_fragments)
        input_tokens = approx_tokens_from_chars(len(prompt_text))
        output_tokens = approx_tokens_from_chars(len(full_out))
        note = "openai_stream_estimated_tokens_heuristic(4char/token)"
        return {"input_tokens": input_tokens, "output_tokens": output_tokens, "note": note}

    def model_card(self) -> Dict[str, Any]:
        # Could query /models/<id>, but not necessary; keep minimal
        return {}

# --- Stubs / scaffolds for future adapters ---

class VLLMProvider(Provider):
    # TODO: Implement when a vLLM HTTP endpoint is available.
    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        return prompt_text, approx_tokens_from_chars(len(prompt_text))
    def generate(self, prompt_text: str, params: Dict[str, Any]):
        raise NotImplementedError("vLLM adapter not implemented yet.")
    def model_card(self) -> Dict[str, Any]:
        return {"note": "vLLM adapter stub"}

class HFTransformersProvider(Provider):
    # TODO: Implement local pipeline/inference server adapter if desired.
    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        return prompt_text, approx_tokens_from_chars(len(prompt_text))
    def generate(self, prompt_text: str, params: Dict[str, Any]):
        raise NotImplementedError("HF Transformers adapter not implemented yet.")
    def model_card(self) -> Dict[str, Any]:
        return {"note": "HF Transformers adapter stub"}


# ----------------------------
# Trial record schema
# ----------------------------

class TrialRecord(BaseModel):
    type: str = Field(default="trial")
    provider: str
    model: str
    prompt_hash: str
    params: Dict[str, Any]
    metrics: Dict[str, Any]
    hardware: Dict[str, Any]
    env: Dict[str, Any]
    tags: Dict[str, Any]
    ts: str
    is_warmup: bool = False
    success: bool = True
    failure_reason: Optional[str] = None


# ----------------------------
# Benchmark runner
# ----------------------------

def make_provider(name: str, model: str, timeout: float, seed: Optional[int]) -> Provider:
    if name == "ollama":
        return OllamaProvider(model=model, base_url=os.environ.get("OLLAMA_HOST"), timeout=timeout, seed=seed)
    elif name == "openai":
        return OpenAIProvider(model=model, base_url=os.environ.get("OPENAI_BASE_URL"), timeout=timeout, seed=seed, api_key=os.environ.get("OPENAI_API_KEY"))
    elif name == "vllm":
        return VLLMProvider()
    elif name == "hf":
        return HFTransformersProvider()
    else:
        raise ValueError(f"Unknown provider: {name}")

def load_prompt(prompt_file: Optional[str]) -> str:
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read()
    return DEFAULT_PROMPT

def parse_stop(s: Optional[str]) -> Optional[List[str]]:
    if not s:
        return None
    s = s.strip()
    if s == '""' or s == "''":
        return None
    parts = [p.strip() for p in s.split(",")]
    parts = [p for p in parts if p]
    return parts or None

def compact_table_row(widths: List[int], cols: List[str]) -> str:
    out = []
    for w, c in zip(widths, cols):
        if len(c) > w:
            out.append(c[:w-1] + "…")
        else:
            out.append(c.ljust(w))
    return "  ".join(out)

def summarize_and_write(summary_rows: List[Dict[str, Any]], out_csv: str):
    fieldnames = [
        "provider","model","input_tokens","max_new_tokens","temperature","trials",
        "throughput_mean","throughput_p95","ttft_mean_ms","ttft_p95_ms","output_tokens_mean",
        "gpu_vram_max_mb","cpu_mem_max_mb","fail_rate","timestamp","tags","cold_start_ttft_ms"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

def try_import_matplotlib(no_plots: bool):
    if no_plots:
        return None
    try:
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        eprint(f"[warn] matplotlib unavailable ({e}); continuing without plots")
        return None

def make_plots(plt, outdir: str, nonwarm_trials: List[TrialRecord]):
    if not plt or not nonwarm_trials:
        return
    os.makedirs(os.path.join(outdir, "plots"), exist_ok=True)
    # Throughput vs output tokens
    xs = []
    ys = []
    for tr in nonwarm_trials:
        mt = tr.metrics
        if mt.get("output_tokens") and mt.get("throughput_tok_per_sec"):
            xs.append(mt["output_tokens"])
            ys.append(mt["throughput_tok_per_sec"])
    if xs and ys:
        plt.figure()
        plt.scatter(xs, ys)
        plt.xlabel("Output tokens")
        plt.ylabel("Throughput (tokens/sec)")
        plt.title("Throughput vs Output tokens")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "plots", "throughput_vs_tokens.png"))
        plt.close()

    # TTFT distribution
    ttfts = [tr.metrics.get("ttft_sec", float("nan")) for tr in nonwarm_trials if tr.metrics.get("ttft_sec") is not None]
    if ttfts:
        plt.figure()
        plt.hist(ttfts, bins=10)
        plt.xlabel("TTFT (sec)")
        plt.ylabel("Count")
        plt.title("TTFT Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "plots", "ttft_hist.png"))
        plt.close()


# ----------------------------
# Self-test provider (local)
# ----------------------------

class DummyProvider(Provider):
    def __init__(self):
        self.name = "dummy"
        self.model = "dummy-echo"

    def prepare(self, prompt_text: str, input_tokens: int) -> Tuple[str, int]:
        prepared = pad_text_to_target_tokens(prompt_text, input_tokens) if input_tokens else prompt_text
        return prepared, approx_tokens_from_chars(len(prepared))

    def generate(self, prompt_text: str, params: Dict[str, Any]) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        # Stream "tokens" as words to simulate timing
        words = ("This is a dummy streaming response intended to validate timing and outputs. " * 10).split()
        max_new = params.get("max_new_tokens") or 32
        out_words = words[:max_new]
        for w in out_words:
            time.sleep(0.01)  # simulate small delay
            yield {"token": w + " ", "t": time.perf_counter()}
        return {
            "input_tokens": approx_tokens_from_chars(len(prompt_text)),
            "output_tokens": len(out_words),  # pretend 1 word ~ 1 token
            "note": "dummy_provider"
        }


# ----------------------------
# Main benchmarking logic
# ----------------------------

def run_benchmark(args: argparse.Namespace) -> int:
    random.seed(args.seed if args.seed is not None else 0)

    # 1) Select provider/model FIRST (so provider_name/model_name exist)
    if args.selftest:
        provider: Provider = DummyProvider()
        provider_name = "dummy"
        model_name = "dummy-echo"
    else:
        provider = make_provider(args.provider, args.model, args.timeout, args.seed)
        provider_name = args.provider
        model_name = args.model

    # 2) Build a timestamped outdir that uses provider/model/params
    base_outdir = args.outdir
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag_bits = [
        provider_name,
        model_name.replace(":", "_").replace("/", "_"),
        f"in{args.input_tokens or 'na'}",
        f"out{args.max_new_tokens}",
        f"t{args.temperature}",
    ]
    outdir_name = f"{ts}_" + "_".join(tag_bits)
    outdir = os.path.join(base_outdir, outdir_name)
    os.makedirs(outdir, exist_ok=True)

    results_path = os.path.join(outdir, "results.jsonl")
    summary_path = os.path.join(outdir, "summary.csv")

    # 3) Load prompt and continue as before
    base_prompt = load_prompt(args.prompt_file)
    stop = parse_stop(args.stop)
    prepared_prompt, approx_input_tokens = provider.prepare(base_prompt, args.input_tokens or 0)
    prompt_hash = sha256_hex(prepared_prompt)[:16]

    # Gather hardware/env and write header row
    hw = gather_hardware_env()
    env = {
        "provider": provider_name,
        "model": model_name,
        "seed": args.seed,
        "determinism_requested": args.seed is not None,
        "determinism_note": "Provider may not fully honor determinism" if args.seed is not None else None,
        "params": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "stop": stop,
            "input_tokens_target": args.input_tokens,
        },
        "model_card": provider.model_card(),
    }
    header = {
        "type": "header",
        "ts": now_iso(),
        "hardware": hw,
        "env": env,
        "tags": parse_tags(args.tags),
        "prompt_hash": prompt_hash,
        "prompt_preview": prepared_prompt[:200],
        "cli": vars(args),
        "notes": {
            "token_estimation_rule": "4 chars ≈ 1 token (heuristic when provider doesn't report)",
        }
    }
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")

    # Compose generation params passed to providers
    gen_params = {
        "temperature": float(args.temperature),
        "max_new_tokens": int(args.max_new_tokens),
        "stop": stop,
    }

    total_trials = args.warmup + args.trials
    trial_records: List[TrialRecord] = []

    # Run trials
    pbar = tqdm(range(total_trials), desc="Trials", unit="trial")
    first_nonwarm_ttft: Optional[float] = None
    for i in pbar:
        is_warm = i < args.warmup
        poller = ResourcePoller(record_power=bool(args.record_power))
        poller.start()

        t0 = time.perf_counter()
        token_times: List[float] = []
        tokens_emitted = 0
        first_token_time: Optional[float] = None
        output_text_parts: List[str] = []
        failure_reason: Optional[str] = None
        success = True
        provider_note: Optional[str] = None
        in_tok_count: Optional[int] = None
        out_tok_count: Optional[int] = None

        try:
            # Stream
            for piece in provider.generate(prepared_prompt, gen_params):
                t = piece["t"]
                if first_token_time is None:
                    first_token_time = t
                token_times.append(t)
                tokens_emitted += 1
                output_text_parts.append(piece.get("token", ""))
            # Provider final info (counts, notes)
            try:
                final_info = piece  # 'piece' from last iteration is the returned dict in Python generators
            except UnboundLocalError:
                # No tokens yielded; call generate again to get return? Not possible; mark as zeros
                final_info = {"input_tokens": None, "output_tokens": 0, "note": "no_tokens_emitted"}
            in_tok_count = final_info.get("input_tokens")
            out_tok_count = final_info.get("output_tokens")
            provider_note = final_info.get("note")
        except Exception as e:
            success = False
            failure_reason = repr(e)

        # Stop polling
        res_metrics = poller.stop()

        t_end = time.perf_counter()
        duration_total = t_end - t0
        ttft = (first_token_time - t0) if first_token_time else None

        if not is_warm and first_nonwarm_ttft is None and ttft is not None:
            first_nonwarm_ttft = ttft

        # Inter-arrival latencies (steady-state), exclude TTFT
        lat_ms = []
        if len(token_times) >= 2:
            for j in range(1, len(token_times)):
                lat_ms.append((token_times[j] - token_times[j-1]) * 1000.0)

        # Throughput: tokens per sec from first token to end
        if first_token_time and tokens_emitted > 0:
            denom = (t_end - first_token_time)
            throughput = (tokens_emitted / denom) if denom > 0 else float("inf")
        else:
            throughput = 0.0

        # Resolve token counts (fallback to heuristic if needed)
        input_tokens_val = in_tok_count if in_tok_count is not None else approx_input_tokens
        if out_tok_count is None:
            # Heuristic from bytes generated
            out_text = "".join(output_text_parts)
            out_tok_count = approx_tokens_from_chars(len(out_text))

        metrics = {
            "trial_index": i,
            "is_warmup": is_warm,
            "input_tokens": input_tokens_val,
            "output_tokens": out_tok_count,
            "duration_total_sec": round(duration_total, 6),
            "ttft_sec": round(ttft, 6) if ttft is not None else None,
            "throughput_tok_per_sec": round(throughput, 4),
            "latency_per_token_ms_p50": round(percentile(lat_ms, 50), 3) if lat_ms else None,
            "latency_per_token_ms_p95": round(percentile(lat_ms, 95), 3) if lat_ms else None,
            "gpu_vram_max_mb": res_metrics.get("gpu_mem_max_mb"),
            "gpu_util_avg_pct": res_metrics.get("gpu_util_avg_pct"),
            "cpu_mem_max_mb": res_metrics.get("cpu_mem_process_max_mb"),
            "cpu_util_avg_pct": res_metrics.get("cpu_util_avg_pct"),
            "gpu_power_avg_w": res_metrics.get("gpu_power_avg_w"),
            "note": provider_note,
        }

        record = TrialRecord(
            provider=provider_name,
            model=model_name,
            prompt_hash=prompt_hash,
            params={
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "stop": stop,
                "input_tokens_target": args.input_tokens,
                "timeout": args.timeout,
                "seed": args.seed,
            },
            metrics=metrics,
            hardware=hw,
            env=env,
            tags=parse_tags(args.tags),
            ts=now_iso(),
            is_warmup=is_warm,
            success=success,
            failure_reason=failure_reason,
        )
        trial_records.append(record)

        # Append to JSONL
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

        if not success:
            eprint(f"[trial {i}] failure: {failure_reason}")

    # Aggregate (exclude warmups)
    nonwarm = [tr for tr in trial_records if not tr.is_warmup and tr.success]
    failed = [tr for tr in trial_records if not tr.is_warmup and not tr.success]

    # Basic aggregates
    thr = [tr.metrics["throughput_tok_per_sec"] for tr in nonwarm if tr.metrics.get("throughput_tok_per_sec") is not None]
    ttft_list = [tr.metrics["ttft_sec"] for tr in nonwarm if tr.metrics.get("ttft_sec") is not None]
    out_tok = [tr.metrics["output_tokens"] for tr in nonwarm if tr.metrics.get("output_tokens") is not None]
    gpu_vram_max = max([tr.metrics.get("gpu_vram_max_mb") or 0 for tr in nonwarm], default=0) or None
    cpu_mem_max = max([tr.metrics.get("cpu_mem_max_mb") or 0 for tr in nonwarm], default=0) or None

    throughput_mean = round(sum(thr)/len(thr), 4) if thr else 0.0
    throughput_p95 = round(percentile(thr, 95), 4) if thr else 0.0
    ttft_mean_ms = round((sum(ttft_list)/len(ttft_list))*1000.0, 3) if ttft_list else None
    ttft_p95_ms = round(percentile(ttft_list, 95)*1000.0, 3) if ttft_list else None
    cold_start_ttft_ms = round(first_nonwarm_ttft*1000.0, 3) if first_nonwarm_ttft is not None else None
    out_tok_mean = round(sum(out_tok)/len(out_tok), 2) if out_tok else None
    fail_rate = round(len(failed) / (len(nonwarm) + len(failed)), 3) if (len(nonwarm)+len(failed))>0 else 0.0

    # Summary row
    summary_row = {
        "provider": provider_name,
        "model": model_name,
        "input_tokens": args.input_tokens or approx_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "trials": len(nonwarm),
        "throughput_mean": throughput_mean,
        "throughput_p95": throughput_p95,
        "ttft_mean_ms": ttft_mean_ms,
        "ttft_p95_ms": ttft_p95_ms,
        "output_tokens_mean": out_tok_mean,
        "gpu_vram_max_mb": gpu_vram_max,
        "cpu_mem_max_mb": cpu_mem_max,
        "fail_rate": fail_rate,
        "timestamp": now_iso(),
        "tags": json.dumps(parse_tags(args.tags)),
        "cold_start_ttft_ms": cold_start_ttft_ms,
    }
    summarize_and_write([summary_row], summary_path)

    # Plots
    plt = try_import_matplotlib(no_plots=bool(args.no_plots))
    if plt:
        make_plots(plt, outdir, [tr for tr in trial_records if not tr.is_warmup])

    # Print compact table
    headers = ["Provider","Model","Trials","Toks/sec mean","Toks/sec p95","TTFT mean (ms)","TTFT p95 (ms)","OutTok mean","GPU VRAM max (MB)","CPU RSS max (MB)","Fail%","Cold TTFT (ms)"]
    widths = [10, 18, 6, 14, 14, 15, 14, 11, 17, 16, 6, 14]
    print()
    print(compact_table_row(widths, headers))
    row = [
        provider_name,
        model_name,
        str(len(nonwarm)),
        f"{throughput_mean:.2f}",
        f"{throughput_p95:.2f}",
        f"{ttft_mean_ms:.1f}" if ttft_mean_ms is not None else "n/a",
        f"{ttft_p95_ms:.1f}" if ttft_p95_ms is not None else "n/a",
        f"{out_tok_mean:.1f}" if out_tok_mean is not None else "n/a",
        f"{gpu_vram_max:.1f}" if gpu_vram_max is not None else "n/a",
        f"{cpu_mem_max:.1f}" if cpu_mem_max is not None else "n/a",
        f"{fail_rate*100:.1f}",
        f"{cold_start_ttft_ms:.1f}" if cold_start_ttft_ms is not None else "n/a",
    ]
    print(compact_table_row(widths, row))
    print(f"\nArtifacts written to: {outdir}\n- {results_path}\n- {summary_path}")
    if plt:
        print(f"- {os.path.join(outdir, 'plots')}/")

    return 0


# ----------------------------
# CLI
# ----------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Portable AI model benchmarking CLI (generation throughput, TTFT, latency).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--provider", choices=["ollama","openai","vllm","hf"], required=False, help="Model provider / backend.")
    p.add_argument("--model", type=str, help="Model name / ID (e.g., llama3:8b, gpt-4o-mini).")
    p.add_argument("--prompt_file", type=str, default=None, help="Path to prompt file. If omitted, uses built-in prompt.")
    p.add_argument("--input_tokens", type=int, default=0, help="Approximate target prompt length (tokens).")
    p.add_argument("--max_new_tokens", type=int, default=128, help="Maximum number of new tokens to generate.")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    p.add_argument("--stop", type=str, default=None, help='Comma-separated stop tokens, e.g. "</s>,```".')
    p.add_argument("--trials", type=int, default=3, help="Number of measured trials (excludes warmups).")
    p.add_argument("--warmup", type=int, default=1, help="Number of warmup trials to discard from stats.")
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP/API timeout in seconds.")
    p.add_argument("--batch", type=int, default=1, help="Batch size if provider supports it (most do not for chat).")
    p.add_argument("--seed", type=int, default=None, help="Random seed / determinism hint (provider support varies).")
    p.add_argument("--record_power", action="store_true", help="If set, try to record GPU power draw (NVIDIA only).")
    p.add_argument("--no-plots", action="store_true", help="Disable matplotlib plotting.")
    p.add_argument("--outdir", type=str, default=".", help="Output directory for artifacts.")
    p.add_argument("--tags", type=str, default=None, help='User annotations as "key1=val1,key2=val2".')
    p.add_argument("--selftest", action="store_true", help="Run a local dummy benchmark to validate outputs.")

    return p


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.selftest:
        # In selftest, provider/model flags are optional
        if args.provider or args.model:
            eprint("[selftest] ignoring --provider/--model; using dummy provider")
    else:
        if not args.provider or not args.model:
            parser.error("--provider and --model are required unless --selftest is used")
        if args.batch and args.batch != 1:
            eprint("[warn] --batch is not supported for chat streaming; running serially")

    try:
        sys.exit(run_benchmark(args))
    except KeyboardInterrupt:
        eprint("\nInterrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
