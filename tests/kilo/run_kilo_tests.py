#!/usr/bin/env python3
"""Kilo feature + speed test for the ninfer-steal-features worktree.

Kilo only runs this script. It:
  1. runs the unit tests for all four new features (ctest, if a build dir exists),
  2. starts ninfer-serve on port 8090 (never 8080 -- Hermes runs there) once per
     config, measures RAM / VRAM / prefill / decode from the server's own
     `timings` block, and kills only the PID it started,
  3. writes KILO_REPORT.md + KILO_REPORT.json next to this script.

Configs: baseline (kv int8), kv-dtype-skip-layers 4, expert-cache-policy
classlru, and disk tier with --prefix-cache radix --kv-tiered hot-ssd
(the long prompt is sent twice so the second run shows cache_n).

Usage:
  python3 tests/kilo/run_kilo_tests.py [--binary PATH] [--model PATH]
                                       [--build-dir DIR] [--port 8090]
Defaults find the model in ~/ninfer-linux/models and the binary in
./build/apps, ./build-merged/apps or /tmp/ninfer-build/apps.
"""
import argparse, json, os, shutil, signal, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SHORT = "Reply with exactly: NINFER_OK"
PARA = ("The quick brown fox jumps over the lazy dog. " * 40).strip()
LONG = PARA * 6  # ~2.4k tokens of prefill fodder (fits default context)

def find_binary(explicit):
    if explicit: return Path(explicit)
    for cand in [ROOT / "build/apps/ninfer-serve", ROOT / "build-merged/apps/ninfer-serve",
                 Path("/tmp/ninfer-build/apps/ninfer-serve")]:
        if cand.exists(): return cand
    raise SystemExit("ninfer-serve not found; pass --binary")

def find_model(explicit):
    if explicit: return Path(explicit)
    d = Path.home() / "ninfer-linux/models"
    for name in ["Qwen4-35B-A3B-OS-Software-Heretic-V2-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-NInfer-v3.ninfer",
                 "Qwen4-35B-A3B-Heretic-V3-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-MTP-NInfer-v4.ninfer"]:
        if (d / name).exists(): return d / name
    raise SystemExit(f"no Qwen4 model in {d}; pass --model")

def mem_used_mib():
    try:
        kv = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            kv[k] = int(v.split()[0]) // 1024
        return kv.get("MemTotal", 0) - kv.get("MemAvailable", 0)
    except Exception: return None

def vram_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception: return None

def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode} before healthy")
        try:
            h = http_json(f"http://127.0.0.1:{port}/health", timeout=5)
            if h.get("status") == "ok": return time.time() - t0
        except Exception: pass
        time.sleep(2)
    raise RuntimeError("server not healthy in 600s")

def chat(port, prompt, max_tokens=128):
    return http_json(f"http://127.0.0.1:{port}/v1/chat/completions",
                     {"messages": [{"role": "user", "content": prompt}],
                      "max_tokens": max_tokens, "temperature": 0}, timeout=900)

def run_config(name, binary, model, port, extra_args, disk_dir=None, no_ngram=True):
    args = [str(binary), str(model), "--port", str(port), "--max-concurrency", "1",
            *(["--no-ngram-table"] if no_ngram else []),
            "--kv-dtype", "int8", *extra_args]
    ram0, vram0 = mem_used_mib(), vram_used_mib()
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        load_s = wait_health(port, proc)
        # Warm short request (also proves the server answers).
        warm = chat(port, SHORT, max_tokens=16)
        rows = {}
        for label, prompt, mt in [("short", SHORT, 64), ("long", LONG, 128)]:
            r = chat(port, prompt, max_tokens=mt)
            t = r.get("timings", {})
            rows[label] = {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                           "prefill_tok_s": t.get("prompt_per_second"),
                           "decode_tok_s": t.get("predicted_per_second"),
                           "predicted_n": t.get("predicted_n")}
        second = None
        if disk_dir:  # radix/tiered: second long run should hit the disk tier
            r = chat(port, LONG, max_tokens=128)
            t = r.get("timings", {})
            second = {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                      "prefill_tok_s": t.get("prompt_per_second"),
                      "decode_tok_s": t.get("predicted_per_second")}
        return {"config": name, "args": " ".join(extra_args) or "(baseline)",
                "load_seconds": round(load_s, 1),
                "ram_used_mib_before": ram0, "ram_used_mib_peak": mem_used_mib(),
                "vram_used_mib_before": vram0, "vram_used_mib_peak": vram_used_mib(),
                "warm_ok": bool(warm.get("choices")), **rows, "long_second_run": second}
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=90)
        except subprocess.TimeoutExpired: proc.kill()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary"); ap.add_argument("--model")
    ap.add_argument("--build-dir", default="/tmp/ninfer-build")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--skip-unit", action="store_true")
    ap.add_argument("--skip-speed", action="store_true")
    a = ap.parse_args()
    results = {"unit": None, "speed": []}

    if not a.skip_unit:
        bd = Path(a.build_dir)
        if (bd / "tests/ninfer_tests").exists():
            r = subprocess.run(["ctest", "--test-dir", str(bd), "-R",
                                "expert_tier|serve_options|radix|disk_kv_bridge|cli_options",
                                "--output-on-failure"], capture_output=True, text=True, timeout=600)
            results["unit"] = {"rc": r.returncode, "output_tail": "\n".join(r.stdout.splitlines()[-20:])}
        else:
            results["unit"] = {"rc": None, "output_tail": f"no ninfer_tests in {bd} -- build first"}
    if not a.skip_speed:
        binary, model = find_binary(a.binary), find_model(a.model)
        results["model"] = str(model)
        disk = HERE / "disk_kv_test"; shutil.rmtree(disk, ignore_errors=True)
        for name, extra, use_disk in [
            ("baseline", [], False),
            ("kv-dtype-skip-layers 4", ["--kv-dtype-skip-layers", "4"], False),
            ("expert-cache-policy classlru", ["--expert-cache-policy", "classlru"], False),
            ("radix + hot-ssd", ["--disk-kv-path", str(disk), "--disk-kv-restore",
                                 "--prefix-cache", "radix", "--kv-tiered", "hot-ssd"], True)]:
            try:
                results["speed"].append(run_config(name, binary, model, a.port, extra,
                                                   disk if use_disk else None))
            except Exception as e:
                results["speed"].append({"config": name, "error": str(e)})

    (HERE / "KILO_REPORT.json").write_text(json.dumps(results, indent=2))
    md = ["# Kilo feature + speed report", "",
          f"Model: `{results.get('model', '')}`  Port: {a.port} (8080 untouched)", ""]
    if results["unit"]:
        md += [f"## Unit tests — rc={results['unit']['rc']}", "",
               "```", results["unit"]["output_tail"], "```", ""]
    md += ["## Speed / RAM / VRAM", "",
           "| config | load s | RAM peak MiB | VRAM peak MiB | short decode tok/s | long prefill tok/s | long decode tok/s | 2nd long cache_n |",
           "|---|---|---|---|---|---|---|---|"]
    for r in results["speed"]:
        if "error" in r:
            md.append(f"| {r['config']} | ERROR: {r['error']} | | | | | | |"); continue
        sec = r.get("long_second_run") or {}
        md.append(f"| {r['config']} | {r['load_seconds']} | {r['ram_used_mib_peak']} | "
                  f"{r['vram_used_mib_peak']} | {r.get('short', {}).get('decode_tok_s')} | "
                  f"{r.get('long', {}).get('prefill_tok_s')} | {r.get('long', {}).get('decode_tok_s')} | "
                  f"{sec.get('cache_n')} |")
    md += ["", "Notes: prefill/decode from the server `timings` block (prompt_per_second / "
           "predicted_per_second); RAM = MemTotal-MemAvailable, VRAM = nvidia-smi, sampled "
           "after the runs. Disk-tier second run re-sends the long prompt; cache_n > 0 "
           "means the radix/disk tier served it.", ""]
    (HERE / "KILO_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))

if __name__ == "__main__":
    main()