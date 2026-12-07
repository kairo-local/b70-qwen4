# Results

Hardware: 1x Intel Arc Pro B70 (32 GB GDDR6, 608 GB/s, PCIe 4.0 x16), Core i7-14700K, 30 GB DDR4, Ubuntu 26.04, kernel 7.0.
Model: Qwen4-35B-A3B UD-Q4_K_M GGUF. Build: this repo's patches on llama.cpp `e339c7d`, `MMID_SCHED=3`, `FA_ONEDNN=1`.
Every run printed the device as `Intel Arc Pro B70 Graphics`. Box idle. First (cold) run dropped. Temperature 0.7.

## Decode speed, reproduced from this repo

Clean run of this repo end to end: image built from the README, `build.sh`, and `run.sh`'s exact environment. llama-bench `-p 0 -n 128 -ngl 99 -t 20 -ot per_layer_token_embd=CPU`, median.

| depth | KV | ubatch | sparse FA | reps | tok/s |
|---|---|---|---|---|---|
| 0 (short) | F16 | 4096 | off | 5 | 76.93 (76.89-76.98) |
| 32K | q8_0 | 4096 | on | 3 | 67.11 (67.05-67.36) |
| 128K | q8_0 | 4096 | on | 3 | 61.27 (61.25-61.80) |
| 256K | q8_0 | 4096 | on | 3 | 56.63 (56.60-57.18) |
| 500K | q8_0 | 1024 | on | 3 | 49.22 (49.09-50.15) |

The same production binary in our original image measured 78.11 short (5 reps, 78.09-78.18). The ~1 tok/s gap is the image rebuild.

## Earlier measurements (development runs on the same card)

| test | KV | ubatch | sparse FA | tok/s |
|---|---|---|---|---|
| decode, short (tg128) | q8_0 | 4096 | off | 71.72 (71.56-71.83) |
| prefill 32K (pp32768), round 1 | F16 | 4096 | off | 2213.1 (warm median) |
| prefill 32K (pp32768), round 2 | F16 | 4096 | off | 1976.7 (warm median) |
| prefill 32K | q8_0 | 512 | off | 1591 (1442-1742) |
| decode at 32K depth, sparse off | q8_0 | 4096 | off | 61.99 |
| decode at 128K depth, sparse off | q8_0 | 4096 | off | 46.66 |
| decode at 256K depth, sparse off | q8_0 | 4096 | off | 36.00 |
| decode at 500K depth, sparse off | q8_0 | 1024 | off | 21.63 |

Deep decode uses `-d <depth> -p 0 -n 128`. (`-p <ctx> -n 128` measures decode at depth 0, a common mistake.)

Prefill swings run to run (single-rep range 1571-2191 at 32K), so we report interleaved warm medians.

## Live server, long documents (q8_0 KV, sparse FA on)

| profile | tokens | cold read | decode | slot size | save / restore | first answer after restore | needle recall |
|---|---|---|---|---|---|---|---|
| 128K | 105,899 | 83.3 s (1,287 t/s) | 62.7 | - | - | - | 1/1 |
| 256K | 220,708 | 275 s (802 t/s) | 56.65 | 3.21 GB | 0.87 s / 0.86 s | 1.0 s | 1/1 (85% depth) |
| 500K | 474,511 | 1,069.3 s (443.8 t/s) | 50.3 | 6.68 GB | 1.85 s / 1.77 s | 0.9 s | 3/3 (10/50/90% depth) |

## Correctness

`test-backend-ops`, SYCL vs CPU:

| op | result |
|---|---|
| IM2COL (patch 01) | 113/113. A deliberately broken copy failed 103/113, so the test does catch errors. |
| MUL_MAT at FG_MAX_N 64 / 256 / 1024 / 4096 | 2479/2479 each |
| MUL_MAT_ID (MMID_SCHED=3) | 1116/1116 |

## Quality

Perplexity, 92 chunks at 512 context:
- baseline (`MMID_SCHED=1`, ubatch 2048): 7.4751
- this recipe (`MMID_SCHED=3`, ubatch 4096): 7.4923 (+0.23%)

28-case task set (math 8, tool calls 5, format 3, honesty 3, needle 9), temperature 0.7, three runs each:

| run | baseline | this recipe |
|---|---|---|
| 1 | 27/28 (a format case) | 27/28 (a needle case) |
| 2 | 28/28 | 28/28 |
| 3 | 28/28 | 28/28 |

Misses land on different cases each time: run-to-run randomness at temperature 0.7, not a regression.

## Things that looked like wins and weren't

- A single run at 2309.81 tok/s prefill never reproduced in interleaved testing (about 2,000). Use interleaved warm medians.
- `GGML_SYCL_FG_MAX_N=1024` was +24.9% on a build without oneDNN. With oneDNN on, 64 (the default) was fastest.
- `GGML_SYCL_XMX_MAX_COLS=2048` was +41% at pp4096 without oneDNN and **-51%** with it.
- Thread count: flat from 8 to 32.
- A tiled kernel for the lightning indexer: flat (-0.5%) and noisier. Reverted.
