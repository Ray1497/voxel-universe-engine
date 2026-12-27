use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use wasm_bindgen::prelude::*;

mod fea_stress;

const DIRS: [(isize, isize, isize); 6] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
];

/// 只有固體材質能傳遞結構載重（空氣 0 與水 4 視為無支撐）
#[inline]
fn is_structural(mat: u32) -> bool {
    mat != 0 && mat != 4
}

/// 依材質與傳遞方向計算應力衰減成本（放大 10 倍避免浮點誤差）
/// dy == 1：垂直向上受壓（可堆疊高塔/橋墩）
/// dy == 0：水平懸臂受彎（石橋跨度 > 木頭 > 泥土/樹葉）
/// dy == -1：向下懸掛受拉
#[inline]
fn material_step_cost(mat: u32, dy: isize) -> u32 {
    if dy == 1 {
        match mat {
            3 => 1,      // 岩石
            5 => 1,      // 樹幹/木材
            1 | 2 => 2,  // 草地/泥土
            6 => 4,      // 樹葉
            _ => 2,
        }
    } else if dy == 0 {
        match mat {
            3 => 6,      // 岩石
            5 => 9,      // 樹幹/木材
            1 | 2 => 12, // 草地/泥土
            6 => 12,     // 樹葉
            _ => 10,
        }
    } else {
        match mat {
            3 => 12,     // 岩石
            5 => 14,     // 樹幹/木材
            6 => 14,     // 樹葉
            1 | 2 => 18, // 草地/泥土
            _ => 15,
        }
    }
}

/// 測試 WASM 是否正常連線
#[wasm_bindgen]
pub fn physics_version() -> String {
    "core-physics v0.2.0 (clustered FEA ready)".to_string()
}

/// 舊版 API（保留向下相容）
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

/// 材質承重權重 + 連通分群崩塌檢測
/// 回傳扁平陣列，每 4 個 u32 代表一顆失去支撐的體素：[x, y, z, cluster_id]
/// - anchor_edges: 若分析範圍比整座長橋小，可設為 true 將左右邊界視為錨點
#[wasm_bindgen]
pub fn analyze_collapse_clusters(
    voxels: &[u32],
    w: usize,
    h: usize,
    d: usize,
    base_cantilever: u8,
    anchor_edges: bool,
) -> Vec<u32> {
    let wh = match w.checked_mul(h) {
        Some(v) => v,
        None => return Vec::new(),
    };
    let total = match wh.checked_mul(d) {
        Some(v) if v > 0 && voxels.len() >= v => v,
        _ => return Vec::new(),
    };

    let budget = (base_cantilever as u32).saturating_mul(10);
    let mut dist = vec![u32::MAX; total];
    let mut heap = BinaryHeap::new();

    // 1. 播種地面錨點（y == 0）與選用的側邊錨點
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let idx = x + y * w + z * wh;
                if !is_structural(voxels[idx]) {
                    continue;
                }
                let on_edge = anchor_edges && (x == 0 || x + 1 == w || z == 0 || z + 1 == d);
                if y == 0 || on_edge {
                    dist[idx] = 0;
                    heap.push(Reverse((0u32, idx)));
                }
            }
        }
    }

    // 2. 材質權重 Dijkstra：找出預算內仍可導通至錨點的穩定體素
    while let Some(Reverse((cost, idx))) = heap.pop() {
        if cost > dist[idx] {
            continue;
        }
        let x = idx % w;
        let rem = idx / w;
        let y = rem % h;
        let z = rem / h;

        for (dx, dy, dz) in DIRS {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            let nz = z as isize + dz;
            if nx < 0 || ny < 0 || nz < 0 || nx >= w as isize || ny >= h as isize || nz >= d as isize {
                continue;
            }
            let n_idx = nx as usize + ny as usize * w + nz as usize * wh;
            let mat = voxels[n_idx];
            if !is_structural(mat) {
                continue;
            }
            let next_cost = cost.saturating_add(material_step_cost(mat, dy));
            if next_cost <= budget && next_cost < dist[n_idx] {
                dist[n_idx] = next_cost;
                heap.push(Reverse((next_cost, n_idx)));
            }
        }
    }

    // 3. 對失去支撐的體素做 6 鄰居 BFS 連通分群
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let mut out = Vec::new();
    let mut cluster_id: u32 = 0;

    for idx in 0..total {
        if visited[idx] || !is_structural(voxels[idx]) || dist[idx] <= budget {
            continue;
        }
        visited[idx] = true;
        queue.push_back(idx);

        while let Some(cur) = queue.pop_front() {
            let x = cur % w;
            let rem = cur / w;
            let y = rem % h;
            let z = rem / h;

            out.push(x as u32);
            out.push(y as u32);
            out.push(z as u32);
            out.push(cluster_id);

            for (dx, dy, dz) in DIRS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                let nz = z as isize + dz;
                if nx < 0 || ny < 0 || nz < 0 || nx >= w as isize || ny >= h as isize || nz >= d as isize {
                    continue;
                }
                let n_idx = nx as usize + ny as usize * w + nz as usize * wh;
                if !visited[n_idx] && is_structural(voxels[n_idx]) && dist[n_idx] > budget {
                    visited[n_idx] = true;
                    queue.push_back(n_idx);
                }
            }
        }

        cluster_id = cluster_id.saturating_add(1);
    }

    out
}