#!/usr/bin/env bash
set -euo pipefail

if ! command -v rustup >/dev/null 2>&1; then
  echo "rustup is required to install the wasm32 target." >&2
  exit 1
fi

rustup target add wasm32-unknown-unknown

cargo build --release --target wasm32-unknown-unknown

cp target/wasm32-unknown-unknown/release/numpy_wasm.wasm ./numpy_wasm.wasm

echo "Build complete: numpy_wasm.wasm (not committed; build artifact)"
