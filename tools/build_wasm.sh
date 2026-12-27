#!/usr/bin/env bash
set -e

# 確保 wasm-pack 可用
if ! command -v wasm-pack &> /dev/null; then
  echo "找不到 wasm-pack，正在安裝..."
  cargo install wasm-pack
fi

# 編譯 core-physics（會自動帶入 core-math），輸出到 public/wasm 供 Vite 直接載入
wasm-pack build crates/core-physics --target web --out-dir ../../public/wasm --release

echo "✅ WASM 編譯完成：public/wasm/"
