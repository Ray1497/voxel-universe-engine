use wasm_bindgen::prelude::*;

mod fea_stress;

/// 測試 WASM 是否正常連線
#[wasm_bindgen]
pub fn physics_version() -> String {
    "core-physics v0.1.0 (WASM ready)".to_string()
}

/// 供 JS/TS 呼叫的 FEA 結構應力崩塌檢測
#[wasm_bindgen]
pub fn analyze_collapse(
    voxels: &[u32],
    w: usize,
    h: usize,
    d: usize,
    max_cantilever: u8,
) -> Vec<u32> {
    fea_stress::find_unsupported_voxels(voxels, w, h, d, max_cantilever)
}
