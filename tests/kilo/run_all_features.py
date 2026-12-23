#!/usr/bin/env python3
"""All-features speed/RAM/VRAM test for every local model.

For each model in ~/ninfer-linux/models/*.ninfer: load baseline
(--kv-dtype int8, count policy) and all-features (--kv-dtype int8
--kv-dtype-skip-layers 4 --expert-cache-policy classlru --disk-kv-path
--prefix-cache radix --kv-tiered hot-ssd), one at a time on :8090, and
compare decode/prefill/RAM/VRAM. Verdict per model: NO DEGRADE if
all-features decode and prefill are each within 5% of baseline.

Kilo only runs this script. Writes tests/kilo/ALL_FEATURES_REPORT.md/.json.
"""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kilo_tests import find_binary, run_config

MODELS = [
    "Qwen4-35B-A3B-OS-Software-Heretic-V2-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-NInfer-v3.ninfer",
    "Qwen4-35B-A3B-Heretic-V3-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-MTP-NInfer-v4.ninfer",
    "Qwen4-Engram-IQ4_NL.ninfer",
    "Qwen4-Engram-Q8_0.ninfer",
    "Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer",
    "NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer",
]
ALL = ["--kv-dtype-skip-layers", "4", "--expert-cache-policy", "classlru",
       "--disk-kv-path", str(Path(__file__).resolve().parent / "disk_kv_all"),
       "--disk-kv-restore", "--prefix-cache", "radix", "--kv-tiered", "hot-ssd"]

def main():
    binary = find_binary(None)
    d = Path.home() / "ninfer-linux/models"
    out = []
    for name in MODELS:
        model = d / name
        if not model.exists():
            out.append({"model": name, "error": "missing"}); continue
        disk = Path(__file__).resolve().parent / "disk_kv_all"
        shutil.rmtree(disk, ignore_errors=True)
        try:
            base = run_config("baseline", binary, model, 8090, [])
        except Exception as e:
            out.append({"model": name, "baseline_error": str(e)}); continue
        try:
            allf = run_config("all-features", binary, model, 8090, ALL, disk)
        except Exception as e:
            out.append({"model": name, "baseline": base, "all_features_error": str(e)}); continue
        def pct(a, b): return round(100.0 * (a - b) / b, 1) if a and b else None
        bd, ad = base.get("long", {}).get("decode_tok_s"), allf.get("long", {}).get("decode_tok_s")
        bp, ap = base.get("long", {}).get("prefill_tok_s"), allf.get("long", {}).get("prefill_tok_s")
        out.append({"model": name, "baseline": base, "all_features": allf,
                    "decode_pct": pct(ad, bd), "prefill_pct": pct(ap, bp),
                    "vram_delta_mib": (allf.get("vram_used_mib_peak") or 0) - (base.get("vram_used_mib_peak") or 0),
                    "ram_delta_mib": (allf.get("ram_used_mib_peak") or 0) - (base.get("ram_used_mib_peak") or 0),
                    "verdict": "NO DEGRADE" if (bd and ad and bp and ap and ad >= 0.95 * bd and ap >= 0.95 * bp)
                               else "CHECK"})

    here = Path(__file__).resolve().parent
    (here / "ALL_FEATURES_REPORT.json").write_text(json.dumps(out, indent=2))
    md = ["# All-features speed / RAM / VRAM — every model", "",
          "Baseline: `--kv-dtype int8`. All-features: baseline + `--kv-dtype-skip-layers 4` "
          "`--expert-cache-policy classlru` `--disk-kv-path … --prefix-cache radix --kv-tiered hot-ssd`. "
          "One model at a time on :8090. NO DEGRADE = all-features decode and prefill each within 5% of baseline.", ""]
    for r in out:
        if "error" in r or "baseline_error" in r:
            md.append(f"- **{r['model']}**: ERROR {r.get('error') or r.get('baseline_error')}"); continue
        if "all_features_error" in r:
            md.append(f"- **{r['model']}**: all-features ERROR {r['all_features_error']}"); continue
        b, a = r["baseline"], r["all_features"]
        md += [f"## {r['model']}", "",
               f"Verdict: **{r['verdict']}** (decode {r['decode_pct']}%, prefill {r['prefill_pct']}%, "
               f"VRAM {r['vram_delta_mib']} MiB, RAM {r['ram_delta_mib']} MiB)", "",
               "| | load s | RAM peak MiB | VRAM peak MiB | short decode | long prefill | long decode | 2nd cache_n |",
               "|---|---|---|---|---|---|---|---|",
               f"| baseline | {b['load_seconds']} | {b['ram_used_mib_peak']} | {b['vram_used_mib_peak']} | "
               f"{b.get('short', {}).get('decode_tok_s')} | {b.get('long', {}).get('prefill_tok_s')} | "
               f"{b.get('long', {}).get('decode_tok_s')} | — |",
               f"| all-features | {a['load_seconds']} | {a['ram_used_mib_peak']} | {a['vram_used_mib_peak']} | "
               f"{a.get('short', {}).get('decode_tok_s')} | {a.get('long', {}).get('prefill_tok_s')} | "
               f"{a.get('long', {}).get('decode_tok_s')} | {(a.get('long_second_run') or {}).get('cache_n')} |", ""]
    (here / "ALL_FEATURES_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))

if __name__ == "__main__":
    main()