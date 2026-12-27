#!/bin/sh
# Needs clang and wasm-ld 16 or newer. Two versions: with relaxed instructions (Chrome 114 and later) and without.
cd "$(dirname "$0")" && mkdir -p ../dist
F="--target=wasm32 -O3 -ffast-math -fno-finite-math-only -nostdlib -msimd128 -mbulk-memory -mnontrapping-fptoint -fno-builtin-memset -fno-builtin-memcpy -Wl,--no-entry -Wl,--initial-memory=2097152 -Wl,-z,stack-size=65536 -Wl,--strip-all"
clang $F -mrelaxed-simd -o ../dist/engine.relaxed.wasm engine.c && clang $F -o ../dist/engine.simd.wasm engine.c && ls -l ../dist/*.wasm
