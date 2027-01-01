#!/usr/bin/env python3
"""Reproducible real-hardware benchmark suite for the MAKO UMA-MoE systems paper.

Runs strictly real hardware measurements on Apple Silicon:
  Exp 1: External SOTA baseline Ollama (llama.cpp Metal) vs Mako (Full, Soft-MoE 16G, Flash-MoE 12G)
         on short (~64 tok) and long (~2,048 tok) prompts (N=3 warm runs + cold load + memory footprint).
  Exp 2: 24-problem multi-domain executable/exact accuracy benchmark across 5 configurations:
         Full-35B, Soft-MoE 16G (Hybrid), Soft-MoE 16G (qerr zero-data), Uniform-Q2, Static REAP 50%.

Outputs strictly sanitized, path-free JSON metrics to docs/paper/exps/results.json.
"""

from __future__ import annotations

import json
import os
import re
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
sys.path.insert(0, str(SCRIPT_DIR))
from benchmark_tasks import TASKS  # noqa: E402

MAKO_SERVE = REPO_ROOT / "build" / "engine" / "md_serve"
MAKO_PRUNE = REPO_ROOT / "build" / "engine" / "md_prune"
MAKO_QWEN4_RUN = REPO_ROOT / "build" / "engine" / "md_qwen4_run"
SHADER_DIR = REPO_ROOT / "engine" / "metal"
RESULTS_PATH = SCRIPT_DIR / "results.json"

MAKO_PORT = 17895
OLLAMA_PORT = 11439
MODEL_ID = "qwen4:35b-a3b-q4_K_M"


def discover_ollama_models_dir() -> str:
    if v := os.environ.get("OLLAMA_MODELS", "").strip():
        if os.path.isdir(v):
            return v
    home = os.path.expanduser("~")
    for rc in (".zshenv", ".zprofile", ".zshrc", ".profile", ".bash_profile", ".bashrc"):
        p = os.path.join(home, rc)
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8", errors="ignore"):
            m = re.match(r"^\s*(?:export\s+)?OLLAMA_MODELS\s*=\s*['\"]?([^'\"#\s]+)", line)
            if m:
                cand = os.path.expanduser(m.group(1))
                if os.path.isdir(cand):
                    return cand
    return os.path.join(home, ".ollama", "models")


def http_json(url: str, method: str = "GET", payload: Optional[dict] = None, timeout: float = 300.0) -> Tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        return resp.status, json.loads(text)


def total_gpu_bytes(st: dict) -> int:
    base = int(st.get("gpu_bytes", 0))
    sm = st.get("soft_moe", {})
    if sm.get("active"):
        soft_sum = int(sm.get("hot_native_bytes", 0)) + int(sm.get("cold_q2_bytes", 0))
        if base < soft_sum:
            return base + soft_sum
    return base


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


def start_mako_serve(extra_env: Optional[dict] = None) -> subprocess.Popen:
    env = dict(os.environ)
    env["OLLAMA_MODELS"] = discover_ollama_models_dir()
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


def start_ollama_serve() -> subprocess.Popen:
    ollama_bin = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
    env = dict(os.environ)
    env["OLLAMA_MODELS"] = discover_ollama_models_dir()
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


def make_long_prompt() -> str:
    # Deterministic ~2,048-token technical context built from repo source docs (non-personal).
    src = (REPO_ROOT / "engine" / "include" / "md_expert.h").read_text(encoding="utf-8", errors="ignore")
    chunk = (src * 3)[:7600]
    return (
        "Read the following C++ header excerpt carefully and summarize the three main data structures "
        "in 5 concise bullet points:\n\n```cpp\n" + chunk + "\n```\n"
    )


SHORT_PROMPT = (
    "Explain the difference between unified memory architecture (UMA) on Apple Silicon "
    "and discrete GPU PCIe memory hierarchies in 4 concise technical bullet points."
)


def run_exp1_ollama_vs_mako() -> Dict[str, Any]:
    long_prompt = make_long_prompt()
    out: Dict[str, Any] = {"short_prompt_runs": 3, "long_prompt_runs": 3, "systems": {}}

    # ---- 1A. Ollama (llama.cpp Metal) ----
    print("[Exp1] Running Ollama (llama.cpp Metal) baseline...", flush=True)
    oproc = start_ollama_serve()
    obase = f"http://127.0.0.1:{OLLAMA_PORT}"
    try:
        t_cold0 = time.perf_counter()
        _, r0 = http_json(
            obase + "/api/chat",
            "POST",
            {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": SHORT_PROMPT}],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": 128, "num_ctx": 8192},
            },
            timeout=300.0,
        )
        cold_wall_ms = (time.perf_counter() - t_cold0) * 1000.0
        _, ps_resp = http_json(obase + "/api/ps", timeout=10.0)
        models_ps = ps_resp.get("models", [])
        ollama_size_bytes = models_ps[0].get("size", 0) if models_ps else 0
        ollama_vram_bytes = models_ps[0].get("size_vram", 0) if models_ps else 0

        def ollama_bench(prompt: str, runs: int, salt_prefix: str) -> dict:
            ttfts, dec_tps, pref_tps, ptoks, gtoks = [], [], [], [], []
            for idx in range(runs):
                p_run = f"[Run-{salt_prefix}-{idx}] " + prompt
                _, r = http_json(
                    obase + "/api/chat",
                    "POST",
                    {
                        "model": MODEL_ID,
                        "messages": [{"role": "user", "content": p_run}],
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

        # Warm short (N=3) + warm long (N=3; 1 throwaway long warmup first)
        short_res = ollama_bench(SHORT_PROMPT, 3, "S")
        _ = ollama_bench(long_prompt, 1, "warmL")
        long_res = ollama_bench(long_prompt, 3, "L")
        out["systems"]["ollama_llamacpp"] = {
            "cold_first_req_ms": round(cold_wall_ms, 1),
            "load_duration_ms": round(int(r0.get("load_duration", 0)) / 1e6, 1),
            "reported_size_gib": round(ollama_size_bytes / (1024**3), 3),
            "reported_vram_gib": round(ollama_vram_bytes / (1024**3), 3),
            "short": short_res,
            "long": long_res,
        }
        print(f"  [Ollama] vram={ollama_vram_bytes/(1024**3):.2f} GiB short_dec={short_res['decode_tps_mean']} long_pref={long_res['prefill_tps_mean']} long_dec={long_res['decode_tps_mean']}", flush=True)
    finally:
        stop_proc(oproc)
        time.sleep(1.0)

    # ---- 1B. Mako Modes: Full, Soft-MoE 16G (Hybrid), Flash-MoE 12G (Lossless) ----
    mako_configs = [
        ("mako_full", {"memory_mode": "full", "memory_budget_bytes": 0}),
        ("mako_soft_moe_16g", {"memory_mode": "soft_moe", "memory_budget_bytes": 16 * (1024**3), "soft_moe_policy": "hybrid"}),
        ("mako_flash_moe_12g", {"memory_mode": "budget", "memory_budget_bytes": 12 * (1024**3)}),
    ]
    for label, autopilot_cfg in mako_configs:
        print(f"[Exp1] Running Mako config {label}...", flush=True)
        mproc = start_mako_serve()
        mbase = f"http://127.0.0.1:{MAKO_PORT}"
        try:
            http_json(mbase + "/v1/engine/autopilot", "POST", autopilot_cfg, timeout=30.0)
            t_load0 = time.perf_counter()
            http_json(mbase + "/v1/engine/load", "POST", {"model": MODEL_ID, "max_seq_len": 8192}, timeout=300.0)
            load_ms = (time.perf_counter() - t_load0) * 1000.0
            _, st = http_json(mbase + "/v1/engine/status", timeout=10.0)

            def mako_bench(prompt: str, runs: int, salt_prefix: str) -> dict:
                ttfts, dec_tps, pref_tps, ptoks, gtoks, iowaits = [], [], [], [], [], []
                for idx in range(runs):
                    # Unique leading tag defeats prefix cache so prefill is genuinely measured every run.
                    p_run = f"[Run-{salt_prefix}-{idx}] " + prompt
                    _, r = http_json(
                        mbase + "/v1/chat/completions",
                        "POST",
                        {
                            "model": MODEL_ID,
                            "messages": [{"role": "user", "content": p_run}],
                            "max_tokens": 128,
                            "temperature": 0.0,
                            "enable_thinking": False,
                            "stream": False,
                        },
                        timeout=300.0,
                    )
                    nat = r.get("x_mako_native", {})
                    usg = r.get("usage", {})
                    ttfts.append(float(nat.get("ttft_ms", 0.0)))
                    pref_tps.append(float(nat.get("prefill_tps", 0.0)))
                    dec_tps.append(float(nat.get("decode_tps", 0.0)))
                    ptoks.append(int(usg.get("prompt_tokens", 0)))
                    gtoks.append(int(usg.get("completion_tokens", 0)))
                    iowaits.append(float(nat.get("external_io_wait_ms", 0.0)))
                return {
                    "prompt_tokens": int(statistics.mean(ptoks)),
                    "gen_tokens": int(statistics.mean(gtoks)),
                    "ttft_ms_mean": round(statistics.mean(ttfts), 2),
                    "ttft_ms_sd": round(statistics.stdev(ttfts), 2) if len(ttfts) > 1 else 0.0,
                    "prefill_tps_mean": round(statistics.mean(pref_tps), 2),
                    "prefill_tps_sd": round(statistics.stdev(pref_tps), 2) if len(pref_tps) > 1 else 0.0,
                    "decode_tps_mean": round(statistics.mean(dec_tps), 2),
                    "decode_tps_sd": round(statistics.stdev(dec_tps), 2) if len(dec_tps) > 1 else 0.0,
                    "external_io_wait_ms_mean": round(statistics.mean(iowaits), 2),
                }

            _ = mako_bench(SHORT_PROMPT, 1, "warmS")
            short_res = mako_bench(SHORT_PROMPT, 3, "S")
            _ = mako_bench(long_prompt, 1, "warmL")
            long_res = mako_bench(long_prompt, 3, "L")
            _, st_end = http_json(mbase + "/v1/engine/status", timeout=10.0)
            out["systems"][label] = {
                "load_ms": round(load_ms, 1),
                "gpu_bytes_gib": round(total_gpu_bytes(st_end) / (1024**3), 3),
                "gpu_dense_base_gib": round(int(st_end.get("gpu_bytes", 0)) / (1024**3), 3),
                "soft_moe_hot_native_gib": round(int(st_end.get("soft_moe", {}).get("hot_native_bytes", 0)) / (1024**3), 3),
                "soft_moe_cold_q2_gib": round(int(st_end.get("soft_moe", {}).get("cold_q2_bytes", 0)) / (1024**3), 3),
                "cpu_ple_mmap_gib": round(int(st_end.get("cpu_mmap_bytes", 0)) / (1024**3), 3),
                "state_kv_mib": round(int(st_end.get("state_kv_bytes", 0)) / (1024**2), 1),
                "expert_cache_traps_total": int(st_end.get("expert_cache", {}).get("layer_traps", 0)),
                "expert_cache_ssd_read_gib": round(int(st_end.get("expert_cache", {}).get("ssd_read_bytes", 0)) / (1024**3), 3),
                "soft_moe_hot_experts": int(st_end.get("soft_moe", {}).get("hot_native_experts", 0)),
                "soft_moe_cold_q2_experts": int(st_end.get("soft_moe", {}).get("cold_q2_experts", 0)),
                "soft_moe_q2cache_hit": bool(st_end.get("soft_moe", {}).get("q2cache_hit", False)),
                "soft_moe_transcode_ms": round(float(st_end.get("soft_moe", {}).get("transcode_ms", 0.0)), 1),
                "soft_moe_retained_qerr_fraction": round(float(st_end.get("soft_moe", {}).get("retained_qerr_fraction", 0.0)), 6),
                "short": short_res,
                "long": long_res,
            }
            print(f"  [{label}] gpu={st_end['gpu_bytes']/(1024**3):.2f} GiB short_dec={short_res['decode_tps_mean']} long_pref={long_res['prefill_tps_mean']} long_dec={long_res['decode_tps_mean']}", flush=True)
        finally:
            stop_proc(mproc)
            time.sleep(1.0)

    return out


def make_scratch_dir(prefix: str) -> Path:
    if env_tmp := os.environ.get("MAKO_PAPER_TMPDIR", "").strip():
        base = Path(env_tmp)
        base.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    models_parent = Path(discover_ollama_models_dir()).parent
    if models_parent.exists() and os.access(models_parent, os.W_OK):
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(models_parent)))
    return Path(tempfile.mkdtemp(prefix=prefix))


def run_exp2_downstream_24_tasks() -> Dict[str, Any]:
    """Evaluates 24 objective tasks across 5 configurations on real Qwen4-35B-A3B."""
    tmp_dir = make_scratch_dir(".mako_paper_exp2_")
    try:
        # 1. Calibrate an isolated coding-domain .eprof using engine/src/md_flash_kv.mm
        #    so both Soft-MoE Hybrid and Static REAP 50% share the exact same single-domain profile.
        cal_text = (REPO_ROOT / "engine" / "src" / "md_flash_kv.mm").read_text(encoding="utf-8", errors="ignore")[:10000]
        cal_file = tmp_dir / "cal_code.txt"
        cal_file.write_text(cal_text, encoding="utf-8")

        cal_data_dir = tmp_dir / "cal_data"
        cal_data_dir.mkdir(parents=True, exist_ok=True)
        env_base = dict(os.environ)
        env_base["OLLAMA_MODELS"] = discover_ollama_models_dir()
        env_base["MAKO_DATA_DIR"] = str(cal_data_dir)

        print("[Exp2] Building isolated code-domain .eprof via md_qwen4_run...", flush=True)
        subprocess.run(
            [
                str(MAKO_QWEN4_RUN),
                MODEL_ID,
                "--memory-mode", "full",
                "--kv-mode", "full",
                "--no-dflash",
                "--max-seq", "4096",
                "--calibrate", str(cal_file),
            ],
            env=env_base,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        eprofs = sorted((cal_data_dir / "profiles").glob("*.eprof"))
        if not eprofs:
            raise RuntimeError("md_qwen4_run --calibrate did not emit a .eprof file")
        prof_path = eprofs[0]

        # 2. Produce Static REAP 50% pruned model (calibrated on code domain, no anchor, external PLE)
        #    using md_prune (~12s streaming GGUF rewrite).
        models_dir = tmp_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        pruned_path = models_dir / "paper_reap50_code.gguf"
        print("[Exp2] Generating Static REAP 50% (code-calibrated, no anchor) via md_prune...", flush=True)
        subprocess.run(
            [
                str(MAKO_PRUNE),
                "--model", MODEL_ID,
                "--profile", str(prof_path),
                "--keep-ratio", "0.50",
                "--no-anchor",
                "--external-ple",
                "--out", str(pruned_path),
            ],
            env=env_base,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        configs = [
            ("full_35b", MODEL_ID, {"memory_mode": "full", "memory_budget_bytes": 0}, False),
            ("soft_moe_16g_hybrid", MODEL_ID, {"memory_mode": "soft_moe", "memory_budget_bytes": 16 * (1024**3), "soft_moe_policy": "hybrid"}, True),
            ("soft_moe_16g_qerr_zerodata", MODEL_ID, {"memory_mode": "soft_moe", "memory_budget_bytes": 16 * (1024**3), "soft_moe_policy": "qerr"}, False),
            ("soft_moe_uniform_q2", MODEL_ID, {"memory_mode": "soft_moe", "memory_budget_bytes": 16 * (1024**3), "soft_moe_policy": "uniform_q2"}, False),
            ("static_reap_50_code", "mako/paper_reap50_code", {"memory_mode": "full", "memory_budget_bytes": 0}, False),
        ]

        results: Dict[str, Any] = {"total_tasks": len(TASKS), "domains": ["code", "math", "finance", "systems"], "configs": {}}

        for name, model_arg, autopilot_cfg, use_profile in configs:
            print(f"[Exp2] Evaluating 24 tasks on {name}...", flush=True)
            cfg_env = dict(env_base)
            # Isolate profile dir for zero-data vs calibrated runs
            run_data = tmp_dir / f"run_{name}"
            (run_data / "models").mkdir(parents=True, exist_ok=True)
            (run_data / "profiles").mkdir(parents=True, exist_ok=True)
            if pruned_path.exists() and not (run_data / "models" / pruned_path.name).exists():
                os.symlink(pruned_path, run_data / "models" / pruned_path.name)
            if use_profile:
                shutil.copy2(prof_path, run_data / "profiles" / prof_path.name)
            cfg_env["MAKO_DATA_DIR"] = str(run_data)
            cfg_env["MAKO_MODELS_DIR"] = str(run_data / "models")

            mproc = start_mako_serve(cfg_env)
            mbase = f"http://127.0.0.1:{MAKO_PORT}"
            try:
                http_json(mbase + "/v1/engine/autopilot", "POST", autopilot_cfg, timeout=30.0)
                http_json(mbase + "/v1/engine/load", "POST", {"model": model_arg, "max_seq_len": 4096}, timeout=300.0)
                _, st = http_json(mbase + "/v1/engine/status", timeout=10.0)

                domain_pass = {"code": 0, "math": 0, "finance": 0, "systems": 0}
                domain_total = {"code": 0, "math": 0, "finance": 0, "systems": 0}
                decode_tps_list: List[float] = []
                task_outcomes: Dict[str, bool] = {}
                invalid_utf8_tasks = 0

                for task in TASKS:
                    dom = str(task["domain"])
                    domain_total[dom] += 1
                    _, resp = http_json(
                        mbase + "/v1/chat/completions",
                        "POST",
                        {
                            "model": model_arg,
                            "messages": [{"role": "user", "content": str(task["prompt"])}],
                            "max_tokens": 512,
                            "temperature": 0.0,
                            "enable_thinking": False,
                            "stream": False,
                        },
                        timeout=180.0,
                    )
                    reply = resp["choices"][0]["message"].get("content") or ""
                    if "\ufffd" in reply:
                        invalid_utf8_tasks += 1
                    ok = bool(task["verify"](reply))  # type: ignore[operator]
                    if ok:
                        domain_pass[dom] += 1
                    task_outcomes[str(task["id"])] = ok
                    tps = float(resp.get("x_mako_native", {}).get("decode_tps", 0.0))
                    if tps > 0:
                        decode_tps_list.append(tps)

                total_pass = sum(domain_pass.values())
                ood_pass = domain_pass["math"] + domain_pass["finance"] + domain_pass["systems"]
                ood_total = domain_total["math"] + domain_total["finance"] + domain_total["systems"]
                t_gpu_gib = round(total_gpu_bytes(st) / (1024**3), 3)
                results["configs"][name] = {
                    "gpu_bytes_gib": t_gpu_gib,
                    "soft_moe_hot_experts": int(st.get("soft_moe", {}).get("hot_native_experts", 0)),
                    "soft_moe_cold_q2_experts": int(st.get("soft_moe", {}).get("cold_q2_experts", 0)),
                    "total_pass": total_pass,
                    "total_acc_pct": round(100.0 * total_pass / len(TASKS), 2),
                    "in_domain_code_pass": domain_pass["code"],
                    "in_domain_code_total": domain_total["code"],
                    "ood_pass": ood_pass,
                    "ood_total": ood_total,
                    "ood_acc_pct": round(100.0 * ood_pass / ood_total, 2),
                    "invalid_utf8_tasks": invalid_utf8_tasks,
                    "domain_pass": domain_pass,
                    "domain_total": domain_total,
                    "mean_decode_tps": round(statistics.mean(decode_tps_list), 2) if decode_tps_list else 0.0,
                    "task_outcomes": task_outcomes,
                }
                print(
                    f"  [{name}] total={total_pass}/{len(TASKS)} ({100.0*total_pass/len(TASKS):.1f}%) "
                    f"code={domain_pass['code']}/6 ood={ood_pass}/{ood_total} ({100.0*ood_pass/ood_total:.1f}%) "
                    f"utf8_err={invalid_utf8_tasks} gpu={t_gpu_gib:.2f}GiB dec={statistics.mean(decode_tps_list):.1f} tok/s",
                    flush=True,
                )
            finally:
                stop_proc(mproc)
                time.sleep(1.0)
        return results
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    exp2_only = "--exp2-only" in sys.argv
    if exp2_only and RESULTS_PATH.exists():
        out: Dict[str, Any] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        out = {
            "hardware": "Apple Silicon M4 Pro (12C CPU, 16C GPU, 64 GB Unified Memory, ~273 GB/s LPDDR5X)",
            "model": MODEL_ID,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out["exp1_ollama_vs_mako"] = run_exp1_ollama_vs_mako()
        RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Measure exact Soft-MoE 16G total GPU bytes if exp1 recorded base-only bytes
    sm16 = out.get("exp1_ollama_vs_mako", {}).get("systems", {}).get("mako_soft_moe_16g")
    if sm16 and sm16.get("gpu_bytes_gib", 0) < 5.0:
        mproc = start_mako_serve()
        mbase = f"http://127.0.0.1:{MAKO_PORT}"
        try:
            http_json(mbase + "/v1/engine/autopilot", "POST", {
                "memory_mode": "soft_moe", "memory_budget_bytes": 16 * (1024**3), "soft_moe_policy": "hybrid"
            }, timeout=30.0)
            http_json(mbase + "/v1/engine/load", "POST", {"model": MODEL_ID, "max_seq_len": 8192}, timeout=300.0)
            _, st = http_json(mbase + "/v1/engine/status", timeout=10.0)
            sm16["gpu_bytes_gib"] = round(total_gpu_bytes(st) / (1024**3), 3)
            sm16["gpu_dense_base_gib"] = round(int(st.get("gpu_bytes", 0)) / (1024**3), 3)
            sm16["soft_moe_hot_native_gib"] = round(int(st.get("soft_moe", {}).get("hot_native_bytes", 0)) / (1024**3), 3)
            sm16["soft_moe_cold_q2_gib"] = round(int(st.get("soft_moe", {}).get("cold_q2_bytes", 0)) / (1024**3), 3)
            RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            print(f"  [Exp1 GPU Audit] mako_soft_moe_16g true total GPU = {sm16['gpu_bytes_gib']} GiB", flush=True)
        finally:
            stop_proc(mproc)
            time.sleep(1.0)

    out["exp2_downstream_24_tasks"] = run_exp2_downstream_24_tasks()
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"ALL_BENCHMARKS_DONE -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
