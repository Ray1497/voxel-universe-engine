#!/usr/bin/env bash
set -e

# 自動載入 Rust / Cargo 環境變數
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi

# 若尚未安裝 Rust，自動安裝
if ! command -v cargo &> /dev/null; then
  echo "找不到 cargo，正在安裝 Rust..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env"
fi

# 確保已安裝 wasm32 編譯目標
rustup target add wasm32-unknown-unknown

# 確保 wasm-pack 可用
if ! command -v wasm-pack &> /dev/null; then
  echo "找不到 wasm-pack，正在安裝..."
  cargo install wasm-pack
fi

# 編譯 core-physics，輸出到 public/wasm 供 Vite 直接載入
wasm-pack build crates/core-physics --target web --out-dir ../../public/wasm --release

echo "✅ WASM 編譯完成：public/wasm/"
rm -f public/wasm/.gitignore