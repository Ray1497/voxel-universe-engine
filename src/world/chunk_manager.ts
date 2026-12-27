export const CHUNK_SIZE = 32;
export const CHUNK_VOXEL_COUNT = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE; // 32,768

// 宏觀世界網格尺寸（單位：Chunk 數量）
// 總世界體素尺寸 = (8*32) x (4*32) x (8*32) = 256 x 128 x 256
export const WORLD_CHUNKS_X = 8;
export const WORLD_CHUNKS_Y = 4;
export const WORLD_CHUNKS_Z = 8;
export const EMPTY_CHUNK = 0xffffffff;

// 簡單的確定性 2D 雜湊 (回傳 0.0 ~ 1.0)
function hash2D(x: number, z: number): number {
  let n = Math.imul(x, 374761393) + Math.imul(z, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export class ChunkManager {
  /** 宏觀索引表：存每個 Chunk 在 pool 中的 slot 索引，或 EMPTY_CHUNK (-1) */
  public readonly macroGrid: Uint32Array;
  /** 實體區塊池：只儲存非空的 Chunk 資料 */
  public readonly chunkPool: Uint32Array;
  public readonly maxChunks: number;

  private freeSlots: number[] = [];
  private activeCount = 0;

  // 目前串流視窗的左下角 Chunk 座標 (全域)
  private currentOriginCX: number | null = null;
  private currentOriginCZ: number | null = null;

  constructor(maxChunks = 64) {
    this.maxChunks = maxChunks;
    this.macroGrid = new Uint32Array(WORLD_CHUNKS_X * WORLD_CHUNKS_Y * WORLD_CHUNKS_Z);
    this.macroGrid.fill(EMPTY_CHUNK);

    this.chunkPool = new Uint32Array(maxChunks * CHUNK_VOXEL_COUNT);
    for (let i = maxChunks - 1; i >= 0; i--) {
      this.freeSlots.push(i);
    }
  }

  public get activeChunkCount(): number {
    return this.activeCount;
  }

  private getMacroIndex(cx: number, cy: number, cz: number): number {
    return cx + cy * WORLD_CHUNKS_X + cz * WORLD_CHUNKS_X * WORLD_CHUNKS_Y;
  }

  /** 清空所有 Chunk 並歸還所有 Slot */
  public clearAll() {
    this.macroGrid.fill(EMPTY_CHUNK);
    this.freeSlots.length = 0;
    for (let i = this.maxChunks - 1; i >= 0; i--) {
      this.freeSlots.push(i);
    }
    this.activeCount = 0;
  }

  /** 讀取世界體素座標 (wx, wy, wz) */
  public getVoxel(wx: number, wy: number, wz: number): number {
    const cx = wx >> 5;
    const cy = wy >> 5;
    const cz = wz >> 5;
    if (
      cx < 0 || cy < 0 || cz < 0 ||
      cx >= WORLD_CHUNKS_X || cy >= WORLD_CHUNKS_Y || cz >= WORLD_CHUNKS_Z
    ) {
      return 0;
    }

    const slot = this.macroGrid[this.getMacroIndex(cx, cy, cz)];
    if (slot === EMPTY_CHUNK) return 0;

    const lx = wx & 31;
    const ly = wy & 31;
    const lz = wz & 31;
    return this.chunkPool[slot * CHUNK_VOXEL_COUNT + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE];
  }

  /** 寫入世界體素座標，若該區塊原本是空的會自動配置新 Slot */
  public setVoxel(wx: number, wy: number, wz: number, id: number): boolean {
    const cx = wx >> 5;
    const cy = wy >> 5;
    const cz = wz >> 5;
    if (
      cx < 0 || cy < 0 || cz < 0 ||
      cx >= WORLD_CHUNKS_X || cy >= WORLD_CHUNKS_Y || cz >= WORLD_CHUNKS_Z
    ) {
      return false;
    }

    const mIdx = this.getMacroIndex(cx, cy, cz);
    let slot = this.macroGrid[mIdx];

    if (slot === EMPTY_CHUNK) {
      if (id === 0) return false;
      if (this.freeSlots.length === 0) return false;
      slot = this.freeSlots.pop()!;
      this.macroGrid[mIdx] = slot;
      this.activeCount++;
      this.chunkPool.fill(0, slot * CHUNK_VOXEL_COUNT, (slot + 1) * CHUNK_VOXEL_COUNT);
    }

    const lx = wx & 31;
    const ly = wy & 31;
    const lz = wz & 31;
    const pIdx = slot * CHUNK_VOXEL_COUNT + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE;
    if (this.chunkPool[pIdx] === id) return false;
    this.chunkPool[pIdx] = id;
    return true;
  }

  /**
   * 根據「全域 Chunk 座標 (originCX, originCZ)」串流生成 256×128×256 的浮島視野
   * 若座標沒有改變則不做任何事，回傳 false
   */
  public streamAround(originCX: number, originCZ: number): boolean {
    if (this.currentOriginCX === originCX && this.currentOriginCZ === originCZ) {
      return false;
    }
    this.currentOriginCX = originCX;
    this.currentOriginCZ = originCZ;

    this.clearAll();

    // 以 3×3 個鄰近宏觀區塊為種子，確定性地產生不會在邊界被切斷的無限浮島
    const cellSize = 64; // 每 64 格有機會長出一座浮島
    const worldMinX = originCX * CHUNK_SIZE;
    const worldMinZ = originCZ * CHUNK_SIZE;
    const worldMaxX = worldMinX + WORLD_CHUNKS_X * CHUNK_SIZE;
    const worldMaxZ = worldMinZ + WORLD_CHUNKS_Z * CHUNK_SIZE;

    const minCellX = Math.floor((worldMinX - 48) / cellSize);
    const maxCellX = Math.floor((worldMaxX + 48) / cellSize);
    const minCellZ = Math.floor((worldMinZ - 48) / cellSize);
    const maxCellZ = Math.floor((worldMaxZ + 48) / cellSize);

    for (let cz = minCellZ; cz <= maxCellZ; cz++) {
      for (let cx = minCellX; cx <= maxCellX; cx++) {
        // 約 55% 機率在這個格子長出一座浮島
        if (hash2D(cx, cz) > 0.55) continue;

        const r = 18 + Math.floor(hash2D(cx + 17, cz - 31) * 22); // 半徑 18 ~ 40
        const h = 14 + Math.floor(hash2D(cx - 53, cz + 11) * 20); // 高度 14 ~ 34
        const offX = (hash2D(cx + 91, cz + 7) - 0.5) * 20;
        const offZ = (hash2D(cx - 13, cz - 79) - 0.5) * 20;
        const baseY = 6 + Math.floor(hash2D(cx + 3, cz + 41) * 18); // 浮島海拔起伏

        const islWorldX = cx * cellSize + cellSize * 0.5 + offX;
        const islWorldZ = cz * cellSize + cellSize * 0.5 + offZ;

        // 轉成目前視窗的局部座標 (0 ~ 255)
        const localCX = islWorldX - worldMinX;
        const localCZ = islWorldZ - worldMinZ;

        const minX = Math.max(0, Math.floor(localCX - r));
        const maxX = Math.min(WORLD_CHUNKS_X * CHUNK_SIZE - 1, Math.ceil(localCX + r));
        const minZ = Math.max(0, Math.floor(localCZ - r));
        const maxZ = Math.min(WORLD_CHUNKS_Z * CHUNK_SIZE - 1, Math.ceil(localCZ + r));

        for (let z = minZ; z <= maxZ; z++) {
          for (let x = minX; x <= maxX; x++) {
            const dx = x - localCX;
            const dz = z - localCZ;
            const d = Math.hypot(dx, dz) / r;
            if (d >= 1.0) continue;

            const wx = worldMinX + x;
            const wz = worldMinZ + z;
            const wave = Math.sin(wx * 0.14) * Math.cos(wz * 0.14) * 3.5;
            const topY = Math.floor((1.0 - d * d) * h + wave + baseY);
            const bottomY = Math.max(2, Math.floor(baseY - (1.0 - d * d) * 6));

            for (let y = bottomY; y <= topY; y++) {
              let mat = 3; // 岩石
              if (y === topY) mat = 1; // 草地
              else if (y >= topY - 3) mat = 2; // 泥土
              this.setVoxel(x, y, z, mat);
            }

            if (topY < baseY + 2 && baseY <= 12) {
              for (let y = topY + 1; y <= baseY + 2; y++) {
                this.setVoxel(x, y, z, 4); // 水
              }
            }
          }
        }
      }
    }

    return true;
  }

  /** 原本的靜態多島嶼群島地形（保留備用） */
  public generateArchipelago() {
    const islands = [
      { cx: 128, cz: 128, r: 42, h: 28 },
      { cx: 64,  cz: 76,  r: 24, h: 18 },
      { cx: 192, cz: 84,  r: 22, h: 22 },
      { cx: 180, cz: 190, r: 26, h: 16 },
    ];

    for (const isl of islands) {
      const minX = Math.max(0, isl.cx - isl.r);
      const maxX = Math.min(WORLD_CHUNKS_X * CHUNK_SIZE - 1, isl.cx + isl.r);
      const minZ = Math.max(0, isl.cz - isl.r);
      const maxZ = Math.min(WORLD_CHUNKS_Z * CHUNK_SIZE - 1, isl.cz + isl.r);

      for (let z = minZ; z <= maxZ; z++) {
        for (let x = minX; x <= maxX; x++) {
          const dx = x - isl.cx;
          const dz = z - isl.cz;
          const d = Math.hypot(dx, dz) / isl.r;
          if (d >= 1.0) continue;

          const wave = Math.sin(x * 0.14) * Math.cos(z * 0.14) * 3.5;
          const topY = Math.floor((1.0 - d * d) * isl.h + wave + 8);
          const bottomY = Math.max(2, Math.floor(8 - (1.0 - d * d) * 6));

          for (let y = bottomY; y <= topY; y++) {
            let mat = 3;
            if (y === topY) mat = 1;
            else if (y >= topY - 3) mat = 2;
            this.setVoxel(x, y, z, mat);
          }

          if (topY < 10) {
            for (let y = topY + 1; y <= 10; y++) {
              this.setVoxel(x, y, z, 4);
            }
          }
        }
      }
    }
  }
}