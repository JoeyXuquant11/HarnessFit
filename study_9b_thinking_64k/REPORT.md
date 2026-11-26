# Qwen3.5-9B Thinking + 64K Full-Grid Experiment (A+B+C, 1,600 Slots) & MTT S5000 (MP31) Inference Optimization

## 1. Experiment Configuration

- **Model**: `Qwen3.5-9B` (`revision c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16 lossless)
- **Dataset**: All 50 tasks from `swe-bench-verified-mini` (30 dev + 20 holdout) × 2 seeds (`0, 1`) × 16 configs (Group A: 6 configs / 600 slots, Group B: 5 configs / 500 slots, Group C: 5 configs / 500 slots) = **1,600 slots**
- **Sampling & Budget**:
  - `enable_thinking = True` (`--reasoning-parser qwen3`, full `reasoning_content` logged to `trace.jsonl`)
  - `context = 65536`, `max_output = 16384`, `total_tokens = 500000`, `turns = 40`, `temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `command_timeout = 90`, `stall = 6`
- **Hardware**: Single-node 8× Moore Threads MTT S5000 (MP31, 80 GiB) on `worker35080`, 64 concurrent isolated `overlay2` Docker sandboxes (`pack.threads=2` under `--pids-limit=512`).
- **Raw Artifacts**: `/datapool/xuyijie/harnessfit/exp_thinking_64k/runs/{A,B,C}/qwen9b` (excluded from Git per `.gitignore`; SHA-256 manifest recorded in `summary_1600.json`).

## 2. MTT S5000 (MP31) Inference Optimization Summary

Pure MUSA C++ fused ops (`s5000_opt/mp31_ops/hfit_mp31_kernels_prod.mu`, compiled with `mcc --offload-arch=mp_31 -O3 -std=c++17 -fmusa-flush-denormals-to-zero`) + runtime patch (`s5000_opt/patch_mp31/sitecustomize.py`):

- **Fused Kernels** (all numerically verified lossless vs PyTorch reference):
  - `gemma_rms_norm` & `gemma_fused_add_rms_norm`: `135.8 us -> 7.46 us` (**18.2x**, `max_diff = 0.0`)
  - `fused_qkv_qknorm_rope` (`D=256, rot=64`): `~764 us -> 11.36 us` (**~67x**, `max_diff = 0.0`) + `mul_sigmoid_inplace` (`4.91 us`)
  - `rms_norm_gated_d128_strided` (zero-copy strided `z` from merged `qkvzba`): `53.2 us -> 6.67 us` (**8.0x**, `max_diff = 0.0`)
  - `gdn_packed_decode` (`NV=32, W=2`, barrier-free `float4`): `355.2 us -> 76.4 us` @ `bs=16` (**4.65x**, `0.93 TB/s` @ `bs=24`)
  - `gdn_varlen_decode` (`NV=16, W=2`, register-resident across spec steps): `0.89 TB/s` @ `bs=24`
  - `causal_conv1d_update_w4_t1` & `spec`: `36.7 us -> 4.89 us` (**7.5x**, `max_diff = 0.0`)
- **Framework Patches**: Zero-extra-VRAM `in_proj_qkvz + in_proj_ba` weight merge into single GEMM; removed `einops.rearrange`; fixed Triton-MUSA `eagle_prepare_next_token_padded_kernel` type mismatch and MUDNN `torch.argsort(bool)`.
- **Single-GPU A/B Throughput (64K ctx, BF16, thinking mode)**:

| Config | `bs=1` (tok/s) | `conc=8` (tok/s) | `conc=16` (tok/s) | `conc=24` (tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (vLLM eager + prefix cache) | 27.4 | 188.5 | 378.3 | 556.2 |
| **MP31 MUSA C++ (production, `MTP=0`)** | **57.1 (2.09x)** | **357.3 (1.90x)** | **716.6 (1.89x)** | **1,058.5 (1.90x)** |
| MP31 MUSA C++ + `Qwen3_5MTP` (`K=3`) | 90.3 (3.30x) | — | — | 1,569.8 (2.82x) |

- **Production Stability Note (vLLM 0.19.1)**: Combining `--speculative-config mtp` with `--enable-prefix-caching --mamba-cache-mode align` triggers intermittent request freezes under sustained multi-turn load. Setting `HFIT_MTP_K=0` while retaining MP31 MUSA C++ ops + `prefix_caching (align)` + `--no-async-scheduling` ran all 1,100 A+B slots in **315.9 min (5h 16m)** with **0 errors**, **0 stalls**, and **1,605.9 tok/s** sustained 8-GPU average generation throughput (~78–88% prefix cache hit rate).

## 3. Full 16-Config Results (1,600 / 1,600 SHA-256 Verified)

Verification: `verified=1600/1600`, `missing=0`, `infra_errors=0`, `bad_sha256=0`, `reasoning_content_captured=1600/1600`.

| Group | Config | Done | Submitted | Non-Empty Patch | Turn Limit | Budget Limit | Context Limit | Avg Prompt Tok | Avg Comp Tok | Max Comp Tok | Avg Steps | Avg Sec |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `00000` | 100 | 9 | 47 | 63 | 24 | 4 | 314,994 | 40,899 | 449,041 | 36.4 | 1,194.5 |
| A | `00011` | 100 | 7 | 47 | 79 | 14 | 0 | 314,982 | 31,166 | 355,873 | 38.9 | 916.5 |
| A | `00101` | 100 | 3 | 19 | 66 | 25 | 6 | 306,300 | 44,016 | 448,942 | 36.4 | 1,273.5 |
| A | `01010` | 100 | 0 | 14 | 93 | 7 | 0 | 172,217 | 24,296 | 458,752 | 39.5 | 689.7 |
| A | `11101` | 100 | 0 | 9 | 97 | 3 | 0 | 194,518 | 24,438 | 461,216 | 39.8 | 702.5 |
| A | `11110` | 100 | 0 | 2 | 99 | 1 | 0 | 144,609 | 10,300 | 403,986 | 39.9 | 290.2 |
| **A Subtotal** | **6 cfgs** | **600** | **19** | **138** | **497** | **74** | **10** | **241,270** | **29,186** | **461,216** | **38.5** | **844.5** |
| B | `00110` | 100 | 5 | 25 | 64 | 30 | 1 | 340,721 | 38,799 | 383,607 | 37.5 | 1,145.0 |
| B | `01001` | 100 | 0 | 46 | 87 | 13 | 0 | 259,825 | 31,317 | 406,677 | 39.4 | 902.4 |
| B | `10001` | 100 | 1 | 50 | 97 | 2 | 0 | 197,541 | 24,023 | 468,095 | 39.7 | 693.3 |
| B | `10100` | 100 | 0 | 15 | 97 | 3 | 0 | 206,960 | 20,629 | 346,024 | 39.8 | 611.8 |
| B | `11011` | 100 | 1 | 15 | 96 | 3 | 0 | 135,550 | 14,494 | 345,102 | 39.8 | 409.6 |
| **B Subtotal** | **5 cfgs** | **500** | **7** | **151** | **441** | **51** | **1** | **228,119** | **25,852** | **468,095** | **39.2** | **752.4** |
| C | `01100` | 100 | 1 | 17 | 91 | 8 | 0 | 269,839 | 8,680 | 224,234 | 39.4 | 234.7 |
| C | `01111` | 100 | 1 | 6 | 97 | 2 | 0 | 165,920 | 6,342 | 107,612 | 39.9 | 175.4 |
| C | `10010` | 100 | 2 | 43 | 97 | 1 | 0 | 209,624 | 11,154 | 175,681 | 39.5 | 304.8 |
| C | `10111` | 100 | 0 | 10 | 100 | 0 | 0 | 203,264 | 10,151 | 109,476 | 40.0 | 257.8 |
| C | `11000` | 100 | 1 | 38 | 99 | 0 | 0 | 199,222 | 7,071 | 60,417 | 39.9 | 175.4 |
| **C Subtotal** | **5 cfgs** | **500** | **5** | **114** | **484** | **11** | **0** | **209,574** | **8,680** | **224,234** | **39.7** | **229.6** |
| **All Total** | **16 cfgs** | **1,600** | **31** | **403** | **1,422** | **136** | **11** | **227,255** | **21,736** | **468,095** | **39.1** | **623.6** |

## 4. Official SWE-bench 4.1.0 Grading Results (1,600 / 1,600 Graded)

- **Grader**: `swebench==4.1.0` via `dataset_tools.py grade --timeout 1800` on pinned local Docker images (`worker35080`, gold control `django__django-12155` verified `resolved=1, error=0`).
- **Overall**: **220 / 1,600 (13.75%)** resolved — Dev (30 tasks × 2 seeds × 16 cfgs): **165 / 960 (17.19%)**, Holdout (20 tasks × 2 seeds × 16 cfgs): **55 / 640 (8.59%)**.
- **Breakdown**: `resolved=220`, `unresolved=171`, `empty_patch=1197`, `evaluation_error=12`; non-empty patch precision: **220 / 403 (54.59%)**.
- **Timeout Note**: All 12 `evaluation_error` slots timed out at 1800s — 10 are offline `test_build_linkcheck.py` external-URL timeouts (`sphinx-8269` ×6, `sphinx-8475` ×4), and 2 are `sphinx-10435` / `sphinx-7590` test timeouts.

### Per-Config Resolve Rate (Sorted by Total Resolved)

| Rank | Group | Config | Resolved (/100) | Dev (/60) | Holdout (/40) | Non-Empty Patch | Patch Precision | Unresolved | Empty | Eval Timeout |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | A | `00011` | **26%** (26/100) | 19/60 (31.7%) | 7/40 (17.5%) | 47 | 55.3% | 20 | 53 | 1 |
| 2 | A | `00000` | **24%** (24/100) | 17/60 (28.3%) | 7/40 (17.5%) | 47 | 51.1% | 21 | 53 | 2 |
| 3 | B | `10001` | **22%** (22/100) | 17/60 (28.3%) | 5/40 (12.5%) | 50 | 44.0% | 27 | 50 | 1 |
| 4 | C | `11000` | **22%** (22/100) | 17/60 (28.3%) | 5/40 (12.5%) | 38 | 57.9% | 15 | 62 | 1 |
| 5 | C | `10010` | **20%** (20/100) | 15/60 (25.0%) | 5/40 (12.5%) | 43 | 46.5% | 20 | 57 | 3 |
| 6 | B | `00110` | **19%** (19/100) | 14/60 (23.3%) | 5/40 (12.5%) | 25 | 76.0% | 5 | 75 | 1 |
| 7 | B | `01001` | **19%** (19/100) | 13/60 (21.7%) | 6/40 (15.0%) | 46 | 41.3% | 25 | 54 | 2 |
| 8 | A | `00101` | **14%** (14/100) | 10/60 (16.7%) | 4/40 (10.0%) | 19 | 73.7% | 5 | 81 | 0 |
| 9 | C | `01100` | **10%** (10/100) | 8/60 (13.3%) | 2/40 (5.0%) | 17 | 58.8% | 6 | 83 | 1 |
| 10 | B | `11011` | **10%** (10/100) | 6/60 (10.0%) | 4/40 (10.0%) | 15 | 66.7% | 5 | 85 | 0 |
| 11 | C | `10111` | **9%** (9/100) | 8/60 (13.3%) | 1/40 (2.5%) | 10 | 90.0% | 1 | 90 | 0 |
| 12 | B | `10100` | **7%** (7/100) | 7/60 (11.7%) | 0/40 (0.0%) | 15 | 46.7% | 8 | 85 | 0 |
| 13 | A | `01010` | **7%** (7/100) | 6/60 (10.0%) | 1/40 (2.5%) | 14 | 50.0% | 7 | 86 | 0 |
| 14 | A | `11101` | **6%** (6/100) | 4/60 (6.7%) | 2/40 (5.0%) | 9 | 66.7% | 3 | 91 | 0 |
| 15 | C | `01111` | **3%** (3/100) | 2/60 (3.3%) | 1/40 (2.5%) | 6 | 50.0% | 3 | 94 | 0 |
| 16 | A | `11110` | **2%** (2/100) | 2/60 (3.3%) | 0/40 (0.0%) | 2 | 100.0% | 0 | 98 | 0 |

### Main Effects Across the Balanced 16-Config Grid (`2^(5-1)`)

| Factor (bit) | Mean when `0` | Mean when `1` | Effect (`1 - 0`) |
| :--- | ---: | ---: | ---: |
| `context` (bit 0) | 15.25% | 12.25% | **-3.00 pp** |
| `planning` (bit 1) | 17.62% | 9.88% | **-7.75 pp** |
| `acceptance` (bit 2) | 18.75% | 8.75% | **-10.00 pp** |
| `tools` (bit 3) | 15.50% | 12.00% | **-3.50 pp** |
| `retry` (bit 4) | 13.88% | 13.62% | **-0.25 pp** |
