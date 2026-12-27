use std::collections::VecDeque;

/// 計算局部網格中失去支撐（應該斷裂崩塌）的體素座標
/// - `voxels`: 長度為 w * h * d 的體素 ID 陣列（0 = 空氣）
/// - `max_cantilever`: 最大懸臂承重步數（例如 6 格；超過就會應力斷裂）
/// - 回傳扁平座標陣列 `[x0, y0, z0, x1, y1, z1, ...]`
pub fn find_unsupported_voxels(
    voxels: &[u32],
    w: usize,
    h: usize,
    d: usize,
    max_cantilever: u8,
) -> Vec<u32> {
    let total = w * h * d;
    if voxels.len() < total {
        return Vec::new();
    }

    let idx = |x: usize, y: usize, z: usize| x + y * w + z * w * h;
    // 紀錄每個體素的最小應力距離（u8::MAX 代表未受支撐）
    let mut stress = vec![u8::MAX; total];
    let mut queue = VecDeque::new();

    // 1. 將最底層 (y = 0) 的所有實心體素設為「穩定錨點（應力 0）」
    for z in 0..d {
        for x in 0..w {
            let i = idx(x, 0, z);
            if voxels[i] != 0 {
                stress[i] = 0;
                queue.push_back((x, 0usize, z));
            }
        }
    }

    // 2. 六方向應力傳導（BFS）：往上成本 1，水平懸臂成本 2
    let dirs: [(isize, isize, isize, u8); 6] = [
        (0, 1, 0, 1),   // 上（抗壓較強）
        (0, -1, 0, 2),  // 下
        (1, 0, 0, 2),   // +X（懸臂抗剪較弱）
        (-1, 0, 0, 2),  // -X
        (0, 0, 1, 2),   // +Z
        (0, 0, -1, 2),  // -Z
    ];

    while let Some((x, y, z)) = queue.pop_front() {
        let cur_stress = stress[idx(x, y, z)];
        for (dx, dy, dz, cost) in dirs {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            let nz = z as isize + dz;
            if nx < 0 || ny < 0 || nz < 0 {
                continue;
            }
            let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
            if nx >= w || ny >= h || nz >= d {
                continue;
            }
            let ni = idx(nx, ny, nz);
            if voxels[ni] == 0 {
                continue;
            }
            let next_stress = cur_stress.saturating_add(cost);
            if next_stress <= max_cantilever && next_stress < stress[ni] {
                stress[ni] = next_stress;
                queue.push_back((nx, ny, nz));
            }
        }
    }

    // 3. 收集所有「實心但應力超標/懸空」的體素座標
    let mut collapsed = Vec::new();
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let i = idx(x, y, z);
                if voxels[i] != 0 && stress[i] == u8::MAX {
                    collapsed.push(x as u32);
                    collapsed.push(y as u32);
                    collapsed.push(z as u32);
                }
            }
        }
    }

    collapsed
}
