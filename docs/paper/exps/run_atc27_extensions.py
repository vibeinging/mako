#!/usr/bin/env python3
"""Reproducible real-hardware ATC '27 extension suite on Apple Silicon.

Runs two sequential, self-cleaning stages (peak temporary disk <= 19 GiB, 100% cleaned in finally):
  Stage 2A: Apple official MLX (mlx-lm, mlx-community/Qwen3-30B-A3B-4bit) short & long (N=3).
  Stage 2B: qwen3:30b-a3b (48-layer, 128-expert pure-GQA MoE on internal NVMe):
    - 2B-1: Ollama 0.40.22 (llama.cpp Metal) baseline (short & long, N=3)
    - 2B-2: Mako NativeLlmEngine Full + Internal-NVMe Flash-MoE (12 GiB & 10 GiB, N=3)
    - 2B-3: Real-weight pure-GQA Quest Flash-KV (B=16) at 16K and 30K contexts (8-needle recall + KV savings)

Outputs sanitized, path-free JSON metrics to docs/paper/exps/results_atc27.json.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
MAKO_SERVE = REPO_ROOT / "build" / "engine" / "md_serve"
SHADER_DIR = REPO_ROOT / "engine" / "metal"
RESULTS_PATH = SCRIPT_DIR / "results_atc27.json"

MAKO_PORT = 17896
OLLAMA_PORT = 11439
QWEN3_OLLAMA_MODEL = "qwen3:30b-a3b"
QWEN3_MLX_MODEL = "mlx-community/Qwen3-30B-A3B-4bit"

SHORT_PROMPT = (
    "Explain the difference between unified memory architecture (UMA) on Apple Silicon "
    "and discrete GPU PCIe memory hierarchies in 4 concise technical bullet points."
)

NEEDLES: List[Tuple[str, str]] = [
    ("ALPHA-1", "482917"),
    ("BRAVO-2", "739104"),
    ("CHARLIE-3", "615283"),
    ("DELTA-4", "904612"),
    ("ECHO-5", "358471"),
    ("FOXTROT-6", "827395"),
    ("GOLF-7", "194826"),
    ("HOTEL-8", "561049"),
]


def make_long_prompt() -> str:
    src = (REPO_ROOT / "engine" / "include" / "md_expert.h").read_text(encoding="utf-8", errors="ignore")
    chunk = (src * 3)[:7600]
    return (
        "Read the following C++ header excerpt carefully and summarize the three main data structures "
        "in 5 concise bullet points:\n\n```cpp\n" + chunk + "\n```\n"
    )


def build_needle_prompt(target_chars: int) -> str:
    """Builds a deterministic multi-depth 8-needle long-context recall prompt."""
    filler_paras = [
        "Subsystem telemetry audit log entry: unified memory controller reported nominal LPDDR5X "
        "channel utilization across all bank groups with stable thermal margin and zero ECC alerts. "
        "Scheduler queues maintained balanced threadgroup occupancy during tiled matrix execution.",
        "Storage pipeline diagnostic record: sequential NVMe extent coalescing aggregated scattered "
        "logical page descriptors into contiguous direct I/O dispatches while bypassing the kernel "
        "buffer cache to preserve working-set headroom for active neural network parameters.",
        "Graphics command encoder observation: asynchronous compute pipelines overlapped page table "
        "refreshes with quantized matrix-vector inner loops without stalling memory-bound decode "
        "steps, maintaining consistent inter-token latency across sustained streaming workloads.",
        "Cryptography verification summary: authenticated encryption frames validated per-block "
        "integrity tags via hardware polynomial multiplication instructions prior to staging "
        "restored key-value tensors into shared device-accessible address ranges.",
    ]
    n_paras = max(40, target_chars // 265)
    depths = [0.05, 0.18, 0.31, 0.44, 0.57, 0.70, 0.83, 0.95]
    insert_at = {min(n_paras - 1, max(1, int(d * n_paras))): i for i, d in enumerate(depths)}
    parts = [
        "You are inspecting a long archival systems log containing 8 embedded VERIFICATION KEY records. "
        "Read carefully and preserve every key.\n\n"
    ]
    for idx in range(n_paras):
        parts.append(f"[Log-{idx:04d}] " + filler_paras[idx % len(filler_paras)] + "\n")
        if idx in insert_at:
            lbl, code = NEEDLES[insert_at[idx]]
            parts.append(f"\n>>> VERIFICATION KEY {lbl}: {code} <<<\n\n")
    parts.append(
        "\nList all 8 VERIFICATION KEY labels (ALPHA-1 through HOTEL-8) and their exact 6-digit codes "
        "one per line in the format LABEL: CODE."
    )
    return "".join(parts)


def count_needle_recall(reply: str) -> int:
    found = 0
    for lbl, code in NEEDLES:
        if code in reply:
            found += 1
    return found


def http_json(url: str, method: str = "GET", payload: Optional[dict] = None, timeout: float = 600.0) -> Tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw)


def stop_proc(proc: Optional[subprocess.Popen]) -> None:
    if not proc:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def start_ollama_serve(models_dir: str) -> subprocess.Popen:
    ollama_bin = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
    env = dict(os.environ)
    env["OLLAMA_MODELS"] = models_dir
    env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
    env["OLLAMA_KEEP_ALIVE"] = "15m"
    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{OLLAMA_PORT}"
    for _ in range(80):
        try:
            code, _ = http_json(base + "/api/tags", timeout=2.0)
            if code == 200:
                return proc
        except Exception:
            time.sleep(0.25)
    stop_proc(proc)
    raise RuntimeError("ollama serve failed to start")


def start_mako_serve(models_dir: str, data_dir: str, extra_env: Optional[dict] = None) -> subprocess.Popen:
    env = dict(os.environ)
    env["OLLAMA_MODELS"] = models_dir
    env["MAKO_DATA_DIR"] = data_dir
    env["MAKO_L2_CACHE"] = "0"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [str(MAKO_SERVE), "--port", str(MAKO_PORT), "--shader-dir", str(SHADER_DIR)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{MAKO_PORT}"
    for _ in range(80):
        try:
            code, _ = http_json(base + "/health", timeout=2.0)
            if code == 200:
                return proc
        except Exception:
            time.sleep(0.2)
    stop_proc(proc)
    raise RuntimeError("md_serve failed to start")


def save_out(out: Dict[str, Any]) -> None:
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def run_stage2a_mlx(long_prompt: str) -> Dict[str, Any]:
    """Benchmarks Apple official MLX (mlx-lm) on Qwen3-30B-A3B-4bit in a self-cleaning temp dir."""
    free_gib = shutil.disk_usage("/").free / (1024**3)
    if free_gib < 45.0:
        raise RuntimeError(f"Insufficient free space on /: {free_gib:.1f} GiB < 45 GiB")

    mlx_tmp = Path(tempfile.mkdtemp(prefix="mako_atc27_mlx_"))
    helper = mlx_tmp / "bench_mlx.py"
    prompt_file = mlx_tmp / "prompts.json"
    prompt_file.write_text(json.dumps({"short": SHORT_PROMPT, "long": long_prompt}), encoding="utf-8")

    helper.write_text(
        r'''
import json, statistics, sys, time
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

model_id = sys.argv[1]
prompts = json.loads(open(sys.argv[2], encoding="utf-8").read())

t0 = time.perf_counter()
model, tokenizer = load(model_id)
load_ms = (time.perf_counter() - t0) * 1000.0
sampler = make_sampler(temp=0.0)

def format_prompt(text: str) -> str:
    msgs = [{"role": "user", "content": text}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def bench(base_prompt: str, runs: int, salt: str) -> dict:
    ttfts, pref_tps, dec_tps, ptoks, gtoks, peaks = [], [], [], [], [], []
    for idx in range(runs):
        mx.reset_peak_memory()
        p_str = format_prompt(f"[Run-{salt}-{idx}] " + base_prompt)
        t_req = time.perf_counter()
        first_t = None
        last_resp = None
        for resp in stream_generate(model, tokenizer, p_str, max_tokens=128, sampler=sampler):
            if first_t is None:
                first_t = (time.perf_counter() - t_req) * 1000.0
            last_resp = resp
        if last_resp is None:
            raise RuntimeError("empty MLX generation")
        ttfts.append(first_t or 0.0)
        pref_tps.append(float(last_resp.prompt_tps))
        dec_tps.append(float(last_resp.generation_tps))
        ptoks.append(int(last_resp.prompt_tokens))
        gtoks.append(int(last_resp.generation_tokens))
        # stream_generate reports peak_memory in GB (decimal or GiB depending on version); read raw mx bytes for exact GiB
        peaks.append(mx.get_peak_memory() / (1024**3))
    return {
        "prompt_tokens": int(statistics.mean(ptoks)),
        "gen_tokens": int(statistics.mean(gtoks)),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
        "ttft_ms_sd": round(statistics.stdev(ttfts), 2) if len(ttfts) > 1 else 0.0,
        "prefill_tps_mean": round(statistics.mean(pref_tps), 2),
        "prefill_tps_sd": round(statistics.stdev(pref_tps), 2) if len(pref_tps) > 1 else 0.0,
        "decode_tps_mean": round(statistics.mean(dec_tps), 2),
        "decode_tps_sd": round(statistics.stdev(dec_tps), 2) if len(dec_tps) > 1 else 0.0,
        "peak_gpu_gib": round(max(peaks), 3),
    }

_ = bench(prompts["short"], 1, "warmS")
short_res = bench(prompts["short"], 3, "S")
_ = bench(prompts["long"], 1, "warmL")
long_res = bench(prompts["long"], 3, "L")

res = {
    "model": model_id,
    "load_ms": round(load_ms, 1),
    "peak_gpu_gib": round(max(short_res["peak_gpu_gib"], long_res["peak_gpu_gib"]), 3),
    "short": short_res,
    "long": long_res,
}
print("MLX_JSON_RESULT:" + json.dumps(res), flush=True)
''',
        encoding="utf-8",
    )

    try:
        print(f"[Stage 2A] Downloading & benchmarking Apple MLX ({QWEN3_MLX_MODEL})...", flush=True)
        last_err = ""
        for endpoint in (None, "https://hf-mirror.com"):
            env = dict(os.environ)
            env["HF_HOME"] = str(mlx_tmp / "hf_cache")
            if endpoint:
                env["HF_ENDPOINT"] = endpoint
                print(f"  [Stage 2A] Retrying MLX download via {endpoint}...", flush=True)
            proc = subprocess.run(
                ["uv", "run", "--with", "mlx-lm", "python3", str(helper), QWEN3_MLX_MODEL, str(prompt_file)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=1800,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if line.startswith("MLX_JSON_RESULT:"):
                        data = json.loads(line.split("MLX_JSON_RESULT:", 1)[1])
                        print(
                            f"  [MLX] peak={data['peak_gpu_gib']} GiB short_dec={data['short']['decode_tps_mean']} "
                            f"long_pref={data['long']['prefill_tps_mean']} long_dec={data['long']['decode_tps_mean']}",
                            flush=True,
                        )
                        return data
            last_err = (proc.stderr or proc.stdout)[-800:]
        raise RuntimeError(f"MLX benchmark failed: {last_err}")
    finally:
        shutil.rmtree(mlx_tmp, ignore_errors=True)
        print(f"  [Stage 2A] Cleaned temp MLX dir; free on / = {shutil.disk_usage('/').free / (1024**3):.1f} GiB", flush=True)


def run_stage2b_qwen3_gguf(long_prompt: str, out: Dict[str, Any]) -> None:
    """Pulls qwen3:30b-a3b to a self-cleaning temp dir on internal NVMe and runs 2B-1, 2B-2, 2B-3."""
    free_gib = shutil.disk_usage("/").free / (1024**3)
    if free_gib < 45.0:
        raise RuntimeError(f"Insufficient free space on /: {free_gib:.1f} GiB < 45 GiB")

    stage_tmp = Path(tempfile.mkdtemp(prefix="mako_atc27_qwen3_"))
    ollama_models_dir = stage_tmp / "ollama_models"
    ollama_models_dir.mkdir(parents=True, exist_ok=True)
    mako_data_dir = stage_tmp / "mako_data"
    mako_data_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ---- Pull qwen3:30b-a3b & Benchmark Ollama 0.40.22 (2B-1) ----
        print(f"[Stage 2B-1] Starting isolated Ollama and pulling {QWEN3_OLLAMA_MODEL}...", flush=True)
        oproc = start_ollama_serve(str(ollama_models_dir))
        obase = f"http://127.0.0.1:{OLLAMA_PORT}"
        try:
            ollama_bin = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
            pull_env = dict(os.environ)
            pull_env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
            pull_env["OLLAMA_MODELS"] = str(ollama_models_dir)
            subprocess.run([ollama_bin, "pull", QWEN3_OLLAMA_MODEL], env=pull_env, check=True, timeout=1800)

            print(f"[Stage 2B-1] Benchmarking Ollama (llama.cpp Metal) on {QWEN3_OLLAMA_MODEL}...", flush=True)
            t_cold0 = time.perf_counter()
            _, r0 = http_json(
                obase + "/api/chat",
                "POST",
                {
                    "model": QWEN3_OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": "[Run-warmS-0] " + SHORT_PROMPT}],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.0, "num_predict": 128, "num_ctx": 8192},
                },
                timeout=300.0,
            )
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0
            _, ps_resp = http_json(obase + "/api/ps", timeout=10.0)
            models_ps = ps_resp.get("models", [])
            ollama_size_gib = round((models_ps[0].get("size", 0) if models_ps else 0) / (1024**3), 3)
            ollama_vram_gib = round((models_ps[0].get("size_vram", 0) if models_ps else 0) / (1024**3), 3)

            def ollama_bench(prompt: str, runs: int, salt: str) -> dict:
                ttfts, pref_tps, dec_tps, ptoks, gtoks = [], [], [], [], []
                for idx in range(runs):
                    _, r = http_json(
                        obase + "/api/chat",
                        "POST",
                        {
                            "model": QWEN3_OLLAMA_MODEL,
                            "messages": [{"role": "user", "content": f"[Run-{salt}-{idx}] " + prompt}],
                            "stream": False,
                            "think": False,
                            "options": {"temperature": 0.0, "num_predict": 128, "num_ctx": 8192},
                        },
                        timeout=300.0,
                    )
                    pe_ns = max(1, int(r.get("prompt_eval_duration", 1)))
                    ev_ns = max(1, int(r.get("eval_duration", 1)))
                    pc = int(r.get("prompt_eval_count", 0))
                    ec = int(r.get("eval_count", 0))
                    ttfts.append(pe_ns / 1e6)
                    pref_tps.append(pc / (pe_ns / 1e9) if pc else 0.0)
                    dec_tps.append(ec / (ev_ns / 1e9) if ec else 0.0)
                    ptoks.append(pc)
                    gtoks.append(ec)
                return {
                    "prompt_tokens": int(statistics.mean(ptoks)),
                    "gen_tokens": int(statistics.mean(gtoks)),
                    "ttft_ms_mean": round(statistics.mean(ttfts), 2),
                    "ttft_ms_sd": round(statistics.stdev(ttfts), 2) if len(ttfts) > 1 else 0.0,
                    "prefill_tps_mean": round(statistics.mean(pref_tps), 2),
                    "prefill_tps_sd": round(statistics.stdev(pref_tps), 2) if len(pref_tps) > 1 else 0.0,
                    "decode_tps_mean": round(statistics.mean(dec_tps), 2),
                    "decode_tps_sd": round(statistics.stdev(dec_tps), 2) if len(dec_tps) > 1 else 0.0,
                }

            short_res = ollama_bench(SHORT_PROMPT, 3, "S")
            _ = ollama_bench(long_prompt, 1, "warmL")
            long_res = ollama_bench(long_prompt, 3, "L")
            out["qwen3_30b_a3b"]["systems"]["ollama_llamacpp"] = {
                "cold_first_req_ms": round(cold_ms, 1),
                "load_duration_ms": round(int(r0.get("load_duration", 0)) / 1e6, 1),
                "reported_size_gib": ollama_size_gib,
                "reported_vram_gib": ollama_vram_gib,
                "short": short_res,
                "long": long_res,
            }
            save_out(out)
            print(
                f"  [Ollama Qwen3] vram={ollama_vram_gib} GiB short_dec={short_res['decode_tps_mean']} "
                f"long_pref={long_res['prefill_tps_mean']} long_dec={long_res['decode_tps_mean']}",
                flush=True,
            )
        finally:
            stop_proc(oproc)
            time.sleep(1.0)

        # ---- 2B-2: Mako NativeLlmEngine Full & Internal-NVMe Flash-MoE (12G & 10G) ----
        mako_modes = [
            ("mako_full", {"memory_mode": "full", "memory_budget_bytes": 0, "kv_mode": "full"}),
            ("mako_flash_moe_12g_nvme", {"memory_mode": "budget", "memory_budget_bytes": 12 * (1024**3), "kv_mode": "full"}),
            ("mako_flash_moe_10g_nvme", {"memory_mode": "budget", "memory_budget_bytes": 10 * (1024**3), "kv_mode": "full"}),
        ]
        for label, ap_cfg in mako_modes:
            print(f"[Stage 2B-2] Benchmarking Mako {label} on {QWEN3_OLLAMA_MODEL} (Internal NVMe)...", flush=True)
            run_data = mako_data_dir / label
            run_data.mkdir(parents=True, exist_ok=True)
            mproc = start_mako_serve(str(ollama_models_dir), str(run_data))
            mbase = f"http://127.0.0.1:{MAKO_PORT}"
            try:
                http_json(mbase + "/v1/engine/autopilot", "POST", ap_cfg, timeout=30.0)
                t_l0 = time.perf_counter()
                http_json(mbase + "/v1/engine/load", "POST", {"model": QWEN3_OLLAMA_MODEL, "max_seq_len": 8192}, timeout=300.0)
                load_ms = (time.perf_counter() - t_l0) * 1000.0

                def mako_bench(prompt: str, runs: int, salt: str) -> dict:
                    ttfts, pref_tps, dec_tps, ptoks, gtoks = [], [], [], [], []
                    for idx in range(runs):
                        _, r = http_json(
                            mbase + "/v1/chat/completions",
                            "POST",
                            {
                                "model": QWEN3_OLLAMA_MODEL,
                                "messages": [{"role": "user", "content": f"[Run-{salt}-{idx}] " + prompt}],
                                "max_tokens": 128,
                                "temperature": 0.0,
                                "enable_thinking": False,
                                "stream": False,
                            },
                            timeout=600.0,
                        )
                        nat = r.get("x_mako_native", {})
                        usg = r.get("usage", {})
                        ttfts.append(float(nat.get("ttft_ms", 0.0)))
                        pref_tps.append(float(nat.get("prefill_tps", 0.0)))
                        dec_tps.append(float(nat.get("decode_tps", 0.0)))
                        ptoks.append(int(usg.get("prompt_tokens", 0)))
                        gtoks.append(int(usg.get("completion_tokens", 0)))
                    return {
                        "prompt_tokens": int(statistics.mean(ptoks)),
                        "gen_tokens": int(statistics.mean(gtoks)),
                        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
                        "ttft_ms_sd": round(statistics.stdev(ttfts), 2) if len(ttfts) > 1 else 0.0,
                        "prefill_tps_mean": round(statistics.mean(pref_tps), 2),
                        "prefill_tps_sd": round(statistics.stdev(pref_tps), 2) if len(pref_tps) > 1 else 0.0,
                        "decode_tps_mean": round(statistics.mean(dec_tps), 2),
                        "decode_tps_sd": round(statistics.stdev(dec_tps), 2) if len(dec_tps) > 1 else 0.0,
                    }

                _ = mako_bench(SHORT_PROMPT, 1, "warmS")
                short_res = mako_bench(SHORT_PROMPT, 3, "S")
                _ = mako_bench(long_prompt, 1, "warmL")
                long_res = mako_bench(long_prompt, 3, "L")
                _, st_end = http_json(mbase + "/v1/engine/status", timeout=10.0)
                ec = st_end.get("expert_cache", {})
                out["qwen3_30b_a3b"]["systems"][label] = {
                    "load_ms": round(load_ms, 1),
                    "gpu_bytes_gib": round(int(st_end.get("gpu_bytes", 0)) / (1024**3), 3),
                    "state_kv_mib": round(int(st_end.get("state_kv_bytes", 0)) / (1024**2), 1),
                    "expert_hit_rate": round(float(ec.get("expert_hit_rate", 0.0)), 4),
                    "layer_hit_rate": round(float(ec.get("layer_hit_rate", 0.0)), 4),
                    "layer_traps_total": int(ec.get("layer_traps", 0)),
                    "ssd_read_gib": round(int(ec.get("ssd_read_bytes", 0)) / (1024**3), 3),
                    "io_wait_ms_total": round(float(ec.get("io_wait_ms", 0.0)), 1),
                    "short": short_res,
                    "long": long_res,
                }
                save_out(out)
                print(
                    f"  [{label}] gpu={st_end['gpu_bytes']/(1024**3):.2f} GiB "
                    f"short_dec={short_res['decode_tps_mean']} long_pref={long_res['prefill_tps_mean']} "
                    f"long_dec={long_res['decode_tps_mean']} hit={ec.get('expert_hit_rate', 0)*100:.1f}%",
                    flush=True,
                )
            finally:
                stop_proc(mproc)
                time.sleep(1.0)

        # ---- 2B-3: Real-Weight Pure-GQA Quest Flash-KV (B=16) at 16K & 30K Contexts ----
        print("[Stage 2B-3] Benchmarking real pure-GQA Quest Flash-KV (16K & 30K 8-needle recall)...", flush=True)
        prompt_16k = build_needle_prompt(56000)
        prompt_30k = build_needle_prompt(110000)

        kv_matrix = [
            ("16k_full_fp16", prompt_16k, 32768, {"memory_mode": "full", "kv_mode": "full", "kv_quant": "fp16", "persist_prefix_disk": False}),
            ("16k_quest_fp16", prompt_16k, 32768, {"memory_mode": "full", "kv_mode": "flash_kv", "kv_quant": "fp16", "kv_refresh_interval": 16, "persist_prefix_disk": False}),
            ("16k_quest_q8", prompt_16k, 32768, {"memory_mode": "full", "kv_mode": "flash_kv", "kv_quant": "q8_0", "kv_refresh_interval": 16, "persist_prefix_disk": False}),
            ("30k_full_fp16", prompt_30k, 32768, {"memory_mode": "full", "kv_mode": "full", "kv_quant": "fp16", "persist_prefix_disk": False}),
            ("30k_quest_q8", prompt_30k, 32768, {"memory_mode": "full", "kv_mode": "flash_kv", "kv_quant": "q8_0", "kv_refresh_interval": 16, "persist_prefix_disk": False}),
        ]
        for label, prompt_txt, max_seq, ap_cfg in kv_matrix:
            print(f"  [Quest {label}] loading & running...", flush=True)
            run_data = mako_data_dir / f"kv_{label}"
            run_data.mkdir(parents=True, exist_ok=True)
            mproc = start_mako_serve(str(ollama_models_dir), str(run_data))
            mbase = f"http://127.0.0.1:{MAKO_PORT}"
            try:
                http_json(mbase + "/v1/engine/autopilot", "POST", ap_cfg, timeout=30.0)
                http_json(mbase + "/v1/engine/load", "POST", {"model": QWEN3_OLLAMA_MODEL, "max_seq_len": max_seq}, timeout=300.0)
                _, resp = http_json(
                    mbase + "/v1/chat/completions",
                    "POST",
                    {
                        "model": QWEN3_OLLAMA_MODEL,
                        "messages": [{"role": "user", "content": prompt_txt}],
                        "max_tokens": 160,
                        "temperature": 0.0,
                        "enable_thinking": False,
                        "stream": False,
                    },
                    timeout=600.0,
                )
                _, st = http_json(mbase + "/v1/engine/status", timeout=10.0)
                reply = resp["choices"][0]["message"].get("content") or ""
                recall = count_needle_recall(reply)
                nat = resp.get("x_mako_native", {})
                usg = resp.get("usage", {})
                fk = st.get("flash_kv", {})
                gpu_kv_mib = round(int(fk.get("gpu_kv_bytes", 0) or st.get("state_kv_bytes", 0)) / (1024**2), 2)
                full_equiv_mib = round(int(fk.get("full_equiv_kv_bytes", 0) or st.get("state_kv_bytes", 0)) / (1024**2), 2)
                out["quest_pure_gqa_qwen3"][label] = {
                    "max_seq_len": max_seq,
                    "prompt_tokens": int(usg.get("prompt_tokens", 0)),
                    "gen_tokens": int(usg.get("completion_tokens", 0)),
                    "recall_found": recall,
                    "recall_total": len(NEEDLES),
                    "gpu_kv_mib": gpu_kv_mib,
                    "full_equiv_kv_mib": full_equiv_mib,
                    "kv_reduction_x": round(full_equiv_mib / max(1e-6, gpu_kv_mib), 2),
                    "flash_kv_active": bool(fk.get("active", False)),
                    "encrypted": bool(fk.get("encrypted", False)),
                    "nvme_kv_mib": round(int(fk.get("nvme_kv_bytes", 0)) / (1024**2), 2),
                    "nvme_read_mib": round(int(fk.get("nvme_read_bytes", 0)) / (1024**2), 2),
                    "io_wait_ms": round(float(fk.get("io_wait_ms", 0.0)), 2),
                    "ttft_ms": round(float(nat.get("ttft_ms", 0.0)), 1),
                    "prefill_tps": round(float(nat.get("prefill_tps", 0.0)), 2),
                    "decode_tps": round(float(nat.get("decode_tps", 0.0)), 2),
                }
                save_out(out)
                print(
                    f"  [Quest {label}] tok={usg.get('prompt_tokens')} recall={recall}/8 "
                    f"gpu_kv={gpu_kv_mib} MiB (full={full_equiv_mib} MiB) "
                    f"pref={nat.get('prefill_tps', 0):.1f} dec={nat.get('decode_tps', 0):.1f} tok/s",
                    flush=True,
                )
            finally:
                stop_proc(mproc)
                time.sleep(1.0)
    finally:
        shutil.rmtree(stage_tmp, ignore_errors=True)
        print(f"  [Stage 2B] Cleaned temp Qwen3 dir; free on / = {shutil.disk_usage('/').free / (1024**3):.1f} GiB", flush=True)


def main() -> None:
    long_prompt = make_long_prompt()
    out: Dict[str, Any] = {
        "hardware": "Apple Silicon M4 Pro (12C CPU, 16C GPU, 64 GB Unified Memory, ~273 GB/s LPDDR5X, Internal NVMe)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "qwen3_30b_a3b": {
            "arch": "qwen3moe (48 layers, 128 routed experts/layer, top-8, pure GQA, no PLE)",
            "storage_tier": "Internal NVMe SSD (L2)",
            "systems": {},
        },
        "quest_pure_gqa_qwen3": {},
    }
    if RESULTS_PATH.exists() and "--resume" in sys.argv:
        out = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    if "mlx_apple" not in out["qwen3_30b_a3b"]["systems"]:
        out["qwen3_30b_a3b"]["systems"]["mlx_apple"] = run_stage2a_mlx(long_prompt)
        save_out(out)

    run_stage2b_qwen3_gguf(long_prompt, out)
    save_out(out)
    print(f"ALL_ATC27_EXTENSIONS_DONE -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
