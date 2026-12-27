// 單一星區邊長（公尺）：1024m，2 的次方方便未來對齊 Chunk / Octree
export const SECTOR_SIZE = 1024.0;

/**
 * 跨光年大世界座標：
 * - sx, sy, sz: 整數星區索引 (BigInt)，理論上可表達無限星系距離
 * - lx, ly, lz: 星區內區域偏移量 (範圍恆維持在 [0, SECTOR_SIZE))
 */
export interface WorldPos {
  sx: bigint;
  sy: bigint;
  sz: bigint;
  lx: number;
  ly: number;
  lz: number;
}

export function createWorldPos(
  lx = 0,
  ly = 0,
  lz = 0,
  sx = 0n,
  sy = 0n,
  sz = 0n
): WorldPos {
  return normalizeWorldPos({ sx, sy, sz, lx, ly, lz });
}

/** 將溢位的 local 座標自動進位／借位到 sector */
export function normalizeWorldPos(p: WorldPos): WorldPos {
  const fx = Math.floor(p.lx / SECTOR_SIZE);
  const fy = Math.floor(p.ly / SECTOR_SIZE);
  const fz = Math.floor(p.lz / SECTOR_SIZE);

  p.sx += BigInt(fx);
  p.sy += BigInt(fy);
  p.sz += BigInt(fz);

  p.lx -= fx * SECTOR_SIZE;
  p.ly -= fy * SECTOR_SIZE;
  p.lz -= fz * SECTOR_SIZE;

  return p;
}

/** 原地平移 WorldPos（用於飛船／相機移動） */
export function addOffset(p: WorldPos, dx: number, dy: number, dz: number): WorldPos {
  p.lx += dx;
  p.ly += dy;
  p.lz += dz;
  return normalizeWorldPos(p);
}

/**
 * 浮動原點（Floating Origin）核心轉換：
 * 計算 target 相對於 camera 的局部 f32 座標，直接送進 WebGPU 著色器。
 * 只要兩者在附近，無論離宇宙原點多遠，精準度都跟在 (0,0,0) 一模一樣。
 */
export function toRelativeF32(target: WorldPos, camera: WorldPos): [number, number, number] {
  const dsx = Number(target.sx - camera.sx);
  const dsy = Number(target.sy - camera.sy);
  const dsz = Number(target.sz - camera.sz);

  return [
    dsx * SECTOR_SIZE + (target.lx - camera.lx),
    dsy * SECTOR_SIZE + (target.ly - camera.ly),
    dsz * SECTOR_SIZE + (target.lz - camera.lz),
  ];
}

/** 格式化座標給 HUD 除錯顯示 */
export function formatWorldPos(p: WorldPos): string {
  return `S[${p.sx}, ${p.sy}, ${p.sz}] L[${p.lx.toFixed(1)}, ${p.ly.toFixed(1)}, ${p.lz.toFixed(1)}]`;
}