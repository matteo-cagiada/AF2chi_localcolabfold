#!/bin/bash
# Builds libaf2chi_relax.so, AF2chi's native GPU relax (af2chi_relax.cu), with nvcc (CUDA 12.x; 12.8+ for Blackwell).
#
#   bash build.sh [output.so]
#
# Environment:
#   NVCC=<path>        the compiler (default: nvcc on the PATH, else $CUDA_HOME/bin/nvcc)
#   CCBIN=<path>       the host C++ compiler nvcc uses (default: nvcc's own choice, g++ on the PATH)
#   ARCH="80 86"       compute capabilities to build for (default: this machine's GPU when nvidia-smi sees one,
#                      else 75 80 86 89 90, the T4 to the H100, which takes longer to build)
set -euo pipefail

# (CDPATH= and >/dev/null: with CDPATH set, cd also prints the folder, which would end up in HERE)
HERE=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)
OUT=${1:-"$HERE/libaf2chi_relax.so"}

NVCC=${NVCC:-}
if [ -z "$NVCC" ]; then
    if command -v nvcc >/dev/null 2>&1; then NVCC=$(command -v nvcc)
    elif [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then NVCC="$CUDA_HOME/bin/nvcc"
    else echo "[af2chi-relax] ERROR: nvcc not found (set NVCC= or CUDA_HOME=, or install cuda-nvcc)" >&2; exit 1; fi
fi

if [ -n "${ARCH:-}" ]; then
    archs="$ARCH"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    archs="native"
else
    archs="75 80 86 89 90"
fi

archflags=()
if [ "$archs" = "native" ]; then
    archflags=(-arch=native)
else
    last=""
    for a in $archs; do archflags+=("-gencode=arch=compute_${a},code=sm_${a}"); last=$a; done
    archflags+=("-gencode=arch=compute_${last},code=compute_${last}")   # (PTX for newer cards)
fi

ccbin=()
if [ -n "${CCBIN:-}" ]; then ccbin=(-ccbin "$CCBIN"); fi

echo "[af2chi-relax] $("$NVCC" --version | tail -n 1)"
echo "[af2chi-relax] building $OUT for: $archs"
"$NVCC" ${ccbin[@]+"${ccbin[@]}"} -O3 -std=c++17 "${archflags[@]}" -shared -Xcompiler -fPIC -I"$HERE" -o "$OUT" "$HERE/af2chi_relax.cu"
echo "[af2chi-relax] done: $OUT"
