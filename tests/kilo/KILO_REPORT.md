# Kilo feature + speed report

Model: `/home/sduser/ninfer-linux/models/Qwen4-35B-A3B-OS-Software-Heretic-V2-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-NInfer-v3.ninfer`  Port: 8090 (8080 untouched)

## Unit tests — rc=0

```
Test project /tmp/ninfer-build
    Start  8: ninfer_expert_tier_test
1/5 Test  #8: ninfer_expert_tier_test ..........   Passed    0.12 sec
    Start 19: ninfer_disk_kv_bridge_test
2/5 Test #19: ninfer_disk_kv_bridge_test .......   Passed    0.12 sec
    Start 20: ninfer_radix_prefix_cache_test
3/5 Test #20: ninfer_radix_prefix_cache_test ...   Passed    0.09 sec
    Start 90: ninfer_cli_options_test
4/5 Test #90: ninfer_cli_options_test ..........   Passed    0.08 sec
    Start 97: ninfer_serve_options_test
5/5 Test #97: ninfer_serve_options_test ........   Passed    0.15 sec

100% tests passed, 0 tests failed out of 5

Total Test time (real) =   0.57 sec
```

## Speed / RAM / VRAM

| config | load s | RAM peak MiB | VRAM peak MiB | short decode tok/s | long prefill tok/s | long decode tok/s | 2nd long cache_n |
|---|---|---|---|---|---|---|---|
| baseline | 6.0 | 12946 | 18606 | 251.01615618709016 | 13844.091688485623 | 290.4654058126034 | None |
| kv-dtype-skip-layers 4 | 6.0 | 12900 | 18614 | 256.48316893324665 | 14152.13764613824 | 253.37496349156064 | None |
| expert-cache-policy classlru | 6.0 | 13065 | 18606 | 258.54056132986966 | 14309.66121068946 | 282.2135526218857 | None |
| radix + hot-ssd | 6.0 | 13050 | 18606 | 254.14963686002417 | 13737.737854053605 | 289.1359879951102 | 2411 |

Notes: prefill/decode from the server `timings` block (prompt_per_second / predicted_per_second); RAM = MemTotal-MemAvailable, VRAM = nvidia-smi, sampled after the runs. Disk-tier second run re-sends the long prompt; cache_n > 0 means the radix/disk tier served it.
