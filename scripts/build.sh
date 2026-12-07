#!/usr/bin/env bash
# Build the patched llama.cpp SYCL binary for Intel Arc Pro B70 (BMG-G31).
# Run INSIDE the SYCL container (see README, "Container"), with this repo mounted.
#
#   SRC_DIR   where llama.cpp gets cloned          (default: /src)
#   DNNL_DIR  oneDNN 2026.1 CMake config dir       (must match the container's oneDNN 2026.1)
set -euo pipefail

SRC_DIR="${SRC_DIR:-/src}"
DNNL_DIR="${DNNL_DIR:?set DNNL_DIR to the oneDNN 2026.1 lib/cmake/dnnl directory}"
COMMIT=e339c7d31d5c8eeba9d874277289071a4600c6f3
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$SRC_DIR/build-b70"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$SRC_DIR"
fi
git -C "$SRC_DIR" fetch --depth 1 origin "$COMMIT"
git -C "$SRC_DIR" checkout "$COMMIT"

# Patches 01 + 02 are the base recipe. 03 is an optional profiler (off unless GGML_SYCL_OP_PROFILE=1).
# 04 extends fused MoE MMVQ to small batches for speculative decoding (off unless GGML_SYCL_MMID_MMVQ_MAX_N > 1).
for p in "$REPO_DIR"/patches/0[1-4]-*.patch; do
  git -C "$SRC_DIR" apply --check "$p"
  git -C "$SRC_DIR" apply "$p"
  echo "applied $(basename "$p")"
done

# Always configure in a CLEAN build dir: a stale cache can silently flip GGML_SYCL back to OFF.
rm -rf "$BUILD_DIR"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_DEVICE_ARCH=bmg-g31 -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icx \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx \
  -DCMAKE_CXX_COMPILER_AR=/opt/intel/oneapi/compiler/2026.1/bin/compiler/llvm-ar \
  -DCMAKE_CXX_COMPILER_RANLIB=/opt/intel/oneapi/compiler/2026.1/bin/compiler/llvm-ranlib \
  -DCMAKE_CXX_FLAGS=-fsycl-id-queries-range=size_t \
  -DDNNL_DIR="$DNNL_DIR"

cmake --build "$BUILD_DIR" -j "$(nproc)"
echo "built: $BUILD_DIR/bin/llama-server"
