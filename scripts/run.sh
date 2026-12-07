#!/usr/bin/env bash
# Start llama-server for Qwen4-35B-A3B on one Arc Pro B70, as a detached container.
#
#   ./scripts/run.sh daily | 128k | 256k | 500k
#
# Only ONE profile can run at a time (they all use the same port). The script stops the old one first.
#
#   SRC_DIR     llama.cpp checkout with build-b70/ inside   (required)
#   MODELS_DIR  folder holding the GGUF                      (required)
#   SLOTS_DIR   folder for saved 256K/500K slots             (default: $HOME/llama-slots, survives reboot)
#   PORT        host port                                    (default: 8080)
#   IMAGE       SYCL container image                         (default: b70-sycl:2026.1)
#   RENDER_GID  group id of /dev/dri/renderD* on the host    (default: read from the host)
set -euo pipefail

PROFILE="${1:?usage: run.sh daily|128k|256k|500k}"
SRC_DIR="${SRC_DIR:?set SRC_DIR}"
MODELS_DIR="${MODELS_DIR:?set MODELS_DIR}"
SLOTS_DIR="${SLOTS_DIR:-$HOME/llama-slots}"
PORT="${PORT:-8080}"
IMAGE="${IMAGE:-b70-sycl:2026.1}"
RENDER_GID="${RENDER_GID:-$(stat -c %g /dev/dri/renderD128)}"
# The GGUF comes in 2 shards; point at shard 1 and llama.cpp loads both. Keep them in the same folder.
MODEL="${MODEL:-UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
NAME=qwen4-b70

case "$PROFILE" in
  daily) CTX=32768;  UB=4096; KV="";                      SPARSE=0; SLOTS="" ;;
  128k)  CTX=131072; UB=4096; KV="-ctk q8_0 -ctv q8_0";   SPARSE=1; SLOTS="" ;;
  256k)  CTX=262144; UB=4096; KV="-ctk q8_0 -ctv q8_0";   SPARSE=1; SLOTS="--slot-save-path /slots" ;;
  500k)  CTX=524288; UB=512;  KV="-ctk q8_0 -ctv q8_0";   SPARSE=1; SLOTS="--slot-save-path /slots" ;;
  *) echo "unknown profile: $PROFILE" >&2; exit 1 ;;
esac
# 500K needs -ub 512: the compute buffer grows with ubatch x context. -ub 4096 asks ~6 GB and OOMs.

mkdir -p "$SLOTS_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true

# -w /src matters: the image's default workdir /app holds the community build's own ggml libraries,
# and llama.cpp scans the working dir for backends. Running from /app loads THEIR CPU backend.
docker run -d --name "$NAME" --restart unless-stopped \
  -w /src \
  --entrypoint /src/build-b70/bin/llama-server \
  --device /dev/dri --group-add "$RENDER_GID" --group-add video \
  -p "$PORT":8080 \
  -v "$SRC_DIR":/src:ro \
  -v "$MODELS_DIR":/models:ro \
  -v "$SLOTS_DIR":/slots \
  -e LD_LIBRARY_PATH=/src/build-b70/bin:/opt/intel/oneapi/2026.1/lib:/opt/intel/oneapi/compiler/2026.1/lib:/opt/intel/oneapi/mkl/2026.1/lib:/opt/intel/oneapi/umf/1.0/lib:/opt/intel/oneapi/dnnl/2026.1/lib \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  -e SYCL_CACHE_PERSISTENT=0 \
  -e GGML_SYCL_FA_ONEDNN=1 \
  -e GGML_SYCL_MMID_SCHED=3 \
  -e GGML_SYCL_FG_MAX_N=64 \
  -e GGML_SYCL_XMX_MAX_COLS=80 \
  -e GGML_SYCL_SPARSE_FA="$SPARSE" \
  "$IMAGE" \
  -m /models/"$MODEL" \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -t 20 -c "$CTX" -ub "$UB" $KV \
  -ot per_layer_token_embd=CPU \
  $SLOTS \
  --temp 0.7

echo "started $NAME ($PROFILE) on port $PORT. Check the device:"
echo "  docker logs $NAME 2>&1 | grep -i 'B70'"
