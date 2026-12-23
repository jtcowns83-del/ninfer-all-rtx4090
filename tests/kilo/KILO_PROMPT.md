# Kilo: NInfer feature + speed test — RUN ONLY, then report

Work in `/mnt/e/ninfer-work/ninfer-steal-features`. Do NOT edit any source file,
do NOT commit, do NOT restart the gateway, do NOT touch port 8080 (Hermes runs
there), do NOT edit `ninfer_settings.json`.

## Steps

1. Build (only if `/tmp/ninfer-build/tests/ninfer_tests` is missing or stale):
   ```bash
   export PATH=/usr/local/cuda-13.4/bin:$PATH
   cmake -S . -B /tmp/ninfer-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DBUILD_TESTING=ON -DNINFER_ARCH_SM89=ON
   cmake --build /tmp/ninfer-build --target ninfer_tests -j6
   ```
   If the media-sources download is missing, run `bash scripts/fetch-media-sources.sh` first.

2. Run the whole test pack (unit + speed, writes the report):
   ```bash
   python3 tests/kilo/run_kilo_tests.py
   ```
   This starts `ninfer-serve` on port **8090** once per config (baseline,
   `--kv-dtype-skip-layers 4`, `--expert-cache-policy classlru`, and
   `--prefix-cache radix --kv-tiered hot-ssd`), measures RAM/VRAM/prefill/decode,
   and kills only the PID it started. It writes `tests/kilo/KILO_REPORT.md`
   and `tests/kilo/KILO_REPORT.json`.

3. STOP. Report back exactly:
   - unit test result (pass/fail per test),
   - the full `KILO_REPORT.md` table,
   - any config that errored, with the error text verbatim.

Do not fix anything, do not add launcher fields, do not continue past the
report — Jeff will send the report back to Hermes to implement the new
launcher fields.