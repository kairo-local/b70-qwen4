# Qwen4-35B-A3B on one Intel Arc Pro B70

A tested llama.cpp SYCL recipe for running **Qwen4-35B-A3B** on a single **Intel Arc Pro B70 (32 GB)**, from short chat up to **500K context** on one card.

No CUDA. Two small patches, a handful of environment variables, and a container so the host stays untouched.

| | |
|---|---|
| Decode, short context | **77 tok/s** (78 in our original image) |
| Decode at 128K / 256K / 500K | **61 / 57 / 49 tok/s** |
| Prefill, 32K prompt | **~2,000 tok/s** |
| Read a 474K-token document, cold | 444 tok/s (17 min 49 s) |
| Restore that document from disk | **1.8 s** (first answer 0.9 s later) |
| Quality vs unpatched baseline | same: 27/28, 28/28, 28/28 on both |

Those numbers use no speculative decoding. Optional: up to ~98 tok/s on code with MTP, see [Speculative decoding](#optional-speculative-decoding-patch-04). Full tables and how each number was measured: [RESULTS.md](RESULTS.md).

---

## What you need

- 1x Intel Arc Pro B70 (BMG-G31, 32 GB), PCIe 4.0 x16 is enough
- Linux with the `xe` kernel driver (tested: Ubuntu 26.04, kernel 7.0)
- Docker
- ~30 GB system RAM (about 11.5 GB of per-layer embeddings stay on the CPU)
- The model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q4_K_M` (2 shards, 32.76 GiB total):

```bash
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir $HOME/models
```

## Container

Everything builds and runs inside a container with a matched Intel stack. The host's own Intel packages are never touched.

| component | version |
|---|---|
| oneAPI base | 2026.1.2 |
| compute-runtime | 26.31.39395.13 |
| IGC | v2.40.13 |
| Level Zero | 1.32.0 |
| gmmlib | 22.10.0 |
| oneDNN | 2026.1 (do **not** mix in 2026.2 libraries, it breaks oneDNN flash attention) |

The image is the `full` target of [snailium/llama.cpp-sycl-intel-b70](https://github.com/snailium/llama.cpp-sycl-intel-b70) (commit `fe2e8d0` or later), built with the versions above instead of its newer defaults:

```bash
git clone https://github.com/snailium/llama.cpp-sycl-intel-b70 b70-image && cd b70-image
docker build -f .devops/intel.Dockerfile --target full -t b70-sycl:2026.1 \
  --build-arg ONEAPI_VERSION=2026.1.2-devel-ubuntu26.04 \
  --build-arg COMPUTE_RUNTIME_VERSION=26.31.39395.13 \
  --build-arg COMPUTE_RUNTIME_VERSION_FULL=26.31.39395.13-0 \
  --build-arg IGC_VERSION=v2.40.13 \
  --build-arg IGC_VERSION_FULL=2_2.40.13+22418 \
  --build-arg IGDGMM_VERSION=22.10.0 \
  --build-arg LEVEL_ZERO_VERSION=1.32.0 \
  --build-arg LEVEL_ZERO_UBUNTU_VERSION=u24.04 .
```

We only use this image as the toolchain and GPU runtime. The llama.cpp copy it ships in `/app` is not used; `build.sh` compiles its own.

The runtime image has oneDNN 2026.1 libraries but not its CMake files, which the build needs. Copy them out of Intel's devel image (it ships oneDNN 2026.1, v3.13.2, under `dnnl/2026.1`):

```bash
docker create --name dnnl-src intel/oneapi:2026.2.0-devel-ubuntu24.04
docker cp dnnl-src:/opt/intel/oneapi/dnnl/2026.1 ./onednn-2026.1 && docker rm dnnl-src
```

Then confirm the card is visible:

```bash
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" --entrypoint sycl-ls b70-sycl:2026.1
```

You should see `Intel(R) Arc(TM) Pro B70 Graphics`. If you see zero devices, see Troubleshooting.

## Build

```bash
git clone https://github.com/kairo-local/b70-qwen4 b70-qwen4 && cd b70-qwen4
docker run --rm -it --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v "$PWD":/recipe -v "$HOME/llama.cpp":/src -v /path/to/onednn-2026.1:/onednn:ro \
  -e DNNL_DIR=/onednn/lib/cmake/dnnl \
  --entrypoint bash b70-sycl:2026.1 /recipe/scripts/build.sh
```

`build.sh` checks out llama.cpp at `e339c7d`, applies the patches, and builds with:

- `-DGGML_SYCL=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_DEVICE_ARCH=bmg-g31` (ahead-of-time compile for the B70)
- `-DCMAKE_CXX_FLAGS=-fsycl-id-queries-range=size_t`. **Without this flag, anything past ~128K context overflows a 32-bit index and crashes.** This one flag is what makes 256K and 500K possible.

## Run

```bash
SRC_DIR=$HOME/llama.cpp MODELS_DIR=$HOME/models ./scripts/run.sh daily   # or 128k, 256k, 500k
curl -s http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0.7}'
```

| profile | context | KV cache | ubatch | sparse FA | use it for |
|---|---|---|---|---|---|
| `daily` | 32K | F16 | 4096 | off | chat, fastest short replies |
| `128k` | 128K | q8_0 | 4096 | on | agents and long chats |
| `256k` | 256K | q8_0 | 4096 | on | long documents + slot save |
| `500k` | 512K | q8_0 | **512** | on | whole books / codebases + slot save |

Only one profile runs at a time. `run.sh` replaces the old one.

## The settings that matter

| setting | value | why |
|---|---|---|
| `GGML_SYCL_MMID_SCHED` | `3` | Sends the 256-expert MoE layers down the grouped XMX matrix path. The biggest prefill gain. |
| `-ub` | `4096` | Tested best for prefill. Use `512` at 500K. |
| `GGML_SYCL_FA_ONEDNN` | `1` | oneDNN flash attention, which uses the XMX units. |
| `-fa 1` on the command line | **don't** | It overrides the env path above and drops prefill ~20%. |
| `GGML_SYCL_SPARSE_FA` | `1` past 32K | Decode at 500K goes from 21.6 to 49.2 tok/s. |
| `-ctk q8_0 -ctv q8_0` | long context | Fits 512K. Perplexity unchanged at 512 context. |
| `-ot per_layer_token_embd=CPU` | always | Keeps ~11.5 GB of per-layer embeddings off the 32 GB card. |
| `SYCL_CACHE_PERSISTENT` | `0` | `1` segfaults on Xe2. |
| `GGML_SYCL_FG_MAX_N` | `64` (default) | Patch 02 makes this tunable. 64 was fastest for prefill, and `1024` costs ~5 tok/s of decode (73.3 vs 78.0). |
| `LD_LIBRARY_PATH` | as in `run.sh` | Put your build's `bin` first and include the mkl and umf folders. With only the oneAPI, compiler and dnnl folders, the same build measured 72.8 instead of 76.9. |
| `GGML_SYCL_XMX_MAX_COLS` | `80` (default) | 2048 looked faster on a non-oneDNN build and halved pp4096 on the real one. |
| threads `-t` | `20` | Flat from 8 to 32 threads. Doesn't matter. |
| temperature | `0.7` | Model card value. Never run it at 0. |

## The patches

| file | what it does | effect |
|---|---|---|
| `01-im2col-1d-tiled.patch` | Shared-memory tiled kernel for Qwen4's 1D conv state (`IM2COL`). | +1.2% prefill (the op is ~2.5% of the time). Passes `test-backend-ops` 113/113. |
| `02-fg-max-n-env-knob.patch` | Turns the fused dequant GEMM width cap into an env var (`GGML_SYCL_FG_MAX_N`, default 64). | No change at the default. Lets you test other widths without rebuilding. |
| `03-optional-op-profiler.patch` | Per-op GPU timing, off unless `GGML_SYCL_OP_PROFILE=1`. | None when off. Useful for finding the next slow op. |
| `04-sycl-small-batch-mmid-mmvq.patch` | Extends fused MoE `MUL_MAT_ID` MMVQ kernel to small batches (`GGML_SYCL_MMID_MMVQ_MAX_N`, default `1`). | None at default (`1`). At `8`: cuts `n=2..8` verify latency by **27–30%** at `d=256` (`23.0 → 16.3 ms` at `pp2`), **23.6%** at 32K, **11.0–11.4%** at 128K. Passes `test-backend-ops -o MUL_MAT_ID` 1116/1116 (planted-broken control fails 211/1116). |

Correctness after patching: `MUL_MAT` 2479/2479 (at FG 64, 256, 1024, 4096), `MUL_MAT_ID` 1116/1116 (at `MMID_MMVQ_MAX_N=1` and `8`), `IM2COL` 113/113.

## Optional: Speculative decoding (Patch 04)

Without Patch 04, `ggml-sycl` drops all 120 MoE `MUL_MAT_ID` ops out of its fused `MMVQ` decode kernel the moment batch size hits `n >= 2`, adding ~7 ms per verification step and making prose speculative decoding slower than baseline. Setting `GGML_SYCL_MMID_MMVQ_MAX_N=8` keeps small verify batches (`n <= 8`) on the fused MMVQ path.

Upstream: the same fix was found on its own and is in review as [llama.cpp PR #33903](https://github.com/ggml-org/llama.cpp/pull/33903) (fixed at 8, no env var, plus new tests). We tested it on the B70 against Patch 04: same perplexity (7.7298), same quality (83/84), and its speed (one run, rows below) falls inside the spread of our own runs. Once it merges, use upstream and drop Patch 04. Related upstream reports: MTP showed no gain or a net loss on Arc in [#23533](https://github.com/ggml-org/llama.cpp/issues/23533) and [#32324](https://github.com/ggml-org/llama.cpp/issues/32324) (A770); this fallback is one reason.

1x Intel Arc Pro B70, `-c 32768`, `n=256`, `temp=0.7`. Each run = a fresh server launch with 5 warm reps. Speed = median of the run medians, with min-max across every rep of every run. **Faster** means every run's median beat the best single baseline rep (74.97 code, 72.67 prose); anything else is **within noise**.

| config | runs | code tok/s | prose tok/s | result |
|---|---:|---|---|---|
| Baseline (`--spec-type none`) | 5 | 73.1 (71.9-75.0) | 72.0 (70.9-72.7) | - |
| **MTP `Q4_K_M`, `n_max=1`, `MAX_N=8`** *(best all-round)* | 2 | **91.8** (59.7-96.1); runs 89.7, 93.8 | **78.7** (76.1-82.0); runs 76.8, 80.7 | faster on code AND prose |
| MTP `Q4_K_M`, `n_max=2`, `MAX_N=8` | 2 | **97.6** (93.0-103.3); runs 98.0, 97.3 | 72.6 (67.8-83.2); runs 75.7, 69.6 | faster on code, prose within noise |
| **DFlash2 `Q8_0`, `n_max=3`, `MAX_N=8`** *(fastest code)* | 3 | **110.9** (60.0-127.8); runs 112.6, 110.9, 110.8 | 65.1 (45.7-71.6); runs 65.1, 68.6, 64.3 | faster on code, slower on prose |
| DFlash2 `Q8_0`, `n_max=3`, `MAX_N=1` *(no Patch 04)* | 2 | 94.7 (75.6-104.3); runs 87.6, 101.8 | 56.0 (54.2-61.6); runs 56.4, 55.6 | faster on code, slower on prose |
| DFlash2 `Q4_K_M` (230 MB), `n_max=3`, `MAX_N=8` | 1 | 109.7 (108.2-125.5) | 64.3 (62.1-67.8) | one run, not repeated |
| Upstream PR #33903, MTP `n_max=1` | 1 | 89.2 (85.6-93.0) | 76.9 (75.9-80.7) | one run, not repeated |
| Upstream PR #33903, MTP `n_max=2` | 1 | 100.4 (95.8-116.0) | 76.6 (75.5-80.0) | one run, not repeated |

The low ends of some ranges (59.7, 60.0, 45.7) are single slow reps; the run medians are what repeat. Prose gains depend on how many drafted tokens get accepted, which swings a lot at `temp=0.7`. Use MTP `n_max=1` for mixed chat, DFlash2 or MTP `n_max=2` for code. A smaller DFlash2 (`Q4_K_M`) saves 182 MB but did not help prose: the limit is acceptance, not draft size.

- **MTP `Q4_K_M`** (`1.2 GB`): quantized from [`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) (unsloth/Qwen4-35B-A3B-GGUF, commit `85a5118`, sha256 `397b01d2...b571f89`) via `llama-quantize --allow-requantize ... Q4_K_M`, run with `-e GGML_SYCL_MMID_MMVQ_MAX_N=8` and `--spec-type draft-mtp -md <mtp.gguf> -ngld 99 --spec-draft-n-max 2`.
- **DFlash2 `Q8_0`** (`412 MB`): [foobarbif/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) (`RadixArk/Qwen4-35B-A3B-Dflash2`), run with `-e GGML_SYCL_MMID_MMVQ_MAX_N=8` and `--spec-type draft-dflash2 -md <dflash2.gguf> -ngld 99`.

> **Stability & output-equivalence disclosure (audited):** Output-equivalence is **NOT** preserved. At greedy temperature 0 (seed 42) the model is deterministic per-build, but the `MAX_N=8` mmvq kernel produces different output than the baseline `MAX_N=1` kernel on the same prompts (~10–40% of tokens match before divergence), and the MTP draft path adds further divergence (worse on arithmetic). Task quality is preserved: 3x 28-case `131K` quality set (`temp=0.7`, `q8_0` KV, `SPARSE_FA=1`) scored **83/84** on MTP `n_max=2` + `MAX_N=8` (`24/24` math, `15/15` tool, `9/9` honesty, `27/27` needle at 16K/64K/120K; one stochastic `temp=0.7` format miss) vs **84/84** baseline, and perplexity (`-b 4 -ub 4`) measured **7.73 vs 7.70** (±0.63, within noise). **This speedup does not produce token-identical output.** Use it where output determinism isn't required; do not claim equivalence.

## 500K documents: read once, reload in seconds

Reading 474K tokens takes ~18 minutes. Do it once, save the slot, and restore it whenever you need it.

```bash
# 1. read the document once (slot 0, cache on)
curl -s localhost:8080/completion -d '{"prompt": "<full document>", "id_slot": 0, "cache_prompt": true, "n_predict": 1}'
# 2. save it (474K tokens = 6.68 GB on disk)
curl -s -X POST "localhost:8080/slots/0?action=save" -H "Content-Type: application/json" -d '{"filename":"doc.bin"}'
# 3. later, on a fresh server: restore (1.8 s)
curl -s -X POST "localhost:8080/slots/0?action=restore" -H "Content-Type: application/json" -d '{"filename":"doc.bin"}'
# 4. ask: send the SAME full document again with your question appended
curl -s localhost:8080/completion -d '{"prompt": "<full document>\n\nQuestion: ...", "id_slot": 0, "cache_prompt": true}'
```

Step 4 is the trap: if you send only the question, the server sees a different prefix and throws the restored cache away. Send the full document plus the question, and only the question gets read.

## Not tested

- **Reasoning over long documents.** At 106K-474K we tested fact lookup (needle recall: all passed), not summaries or multi-step reasoning.
- Speculative decoding with n-gram or past 128K context.
- Multiple users at once (`-np > 1`).
- Context past 512K (q4_0 KV should go further, untested).
- Other quants.
- Perplexity at long context (measured at 512 only).

## Troubleshooting

- **Container sees no B70** (`No device of requested type`, `urAdapterGet -> 0 adapters`): pass the render group with `--group-add $(stat -c %g /dev/dri/renderD128)`, and make sure `/opt/intel/oneapi/2026.1/lib` is in `LD_LIBRARY_PATH` (it provides `libumf.so.1`). `UR_LOG_LOADER=level:debug` shows the missing library.
- **Crash past 128K:** your build is missing `-fsycl-id-queries-range=size_t`.
- **Out of memory at 500K:** use `-ub 512`.
- **Flash attention slow or broken:** check you're on oneDNN 2026.1 only, and that you didn't pass `-fa 1`.
- **Log shows `load_backend: loaded CPU backend from /app/...`:** you are running from the image's default `/app`, which holds the image's own bundled libraries. Run with `-w /src` (as `run.sh` does) so only your build is loaded.
- **Benchmarks:** drop the first run (it compiles kernels), use the median of the rest, and keep the box idle.

## Share what you find

Got a faster setting, a fix, or a result on a different card? Open an issue or a pull request. Every number needs its exact command, environment and raw output, so others can reproduce it. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, same as llama.cpp. The container recipe is [snailium/llama.cpp-sycl-intel-b70](https://github.com/snailium/llama.cpp-sycl-intel-b70)'s; thanks to its maintainers for the B70 stack work. The patches are against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) commit `e339c7d`. The model is Qwen4-35B-A3B by the Qwen team (Apache 2.0).
