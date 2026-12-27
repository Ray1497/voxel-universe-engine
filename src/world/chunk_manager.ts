export const CHUNK_SIZE = 32;
export const CHUNK_VOXEL_COUNT = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE; // 32,768

// 宏觀世界網格尺寸（單位：Chunk 數量）
// 總世界體素尺寸 = (8*32) x (4*32) x (8*32) = 256 x 128 x 256
export const WORLD_CHUNKS_X = 8;
export const WORLD_CHUNKS_Y = 4;
export const WORLD_CHUNKS_Z = 8;
export const EMPTY_CHUNK = 0xffffffff;

export class ChunkManager {
  /** 宏觀索引表：存每個 Chunk 在 pool 中的 slot 索引，或 EMPTY_CHUNK (-1) */
  public readonly macroGrid: Uint32Array;
  /** 實體區塊池：只儲存非空的 Chunk 資料 */
  public readonly chunkPool: Uint32Array;
  public readonly maxChunks: number;

  private freeSlots: number[] = [];
  private activeCount = 0;

  constructor(maxChunks = 64) {
    this.maxChunks = maxChunks;
    this.macroGrid = new Uint32Array(WORLD_CHUNKS_X * WORLD_CHUNKS_Y * WORLD_CHUNKS_Z);
    this.macroGrid.fill(EMPTY_CHUNK);

    this.chunkPool = new Uint32Array(maxChunks * CHUNK_VOXEL_COUNT);
    // 預先將所有 slot 放入空閒堆疊（從後面 pop 比較快）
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

  /** 讀取世界體素座標 (wx, wy, wz) */
  public getVoxel(wx: number, wy: number, wz: number): number {
    const cx = wx >> 5; // 除以 32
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

    const lx = wx & 31; // 對 32 取餘數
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
      if (id === 0) return false; // 原本就是空氣，寫入空氣不用做事
      if (this.freeSlots.length === 0) return false; // 區塊池已滿
      slot = this.freeSlots.pop()!;
      this.macroGrid[mIdx] = slot;
      this.activeCount++;
      // 清空舊資料確保乾淨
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

  /** 產生一個多島嶼星際群島地形，展示稀疏區塊的擴展性 */
  public generateArchipelago() {
    const islands = [
      { cx: 128, cz: 128, r: 42, h: 28 }, // 中央主島
      { cx: 64,  cz: 76,  r: 24, h: 18 }, // 西北浮島
      { cx: 192, cz: 84,  r: 22, h: 22 }, // 東北浮島
      { cx: 180, cz: 190, r: 26, h: 16 }, // 東南浮島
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

          // 地形高度 + 簡單波浪
          const wave = Math.sin(x * 0.14) * Math.cos(z * 0.14) * 3.5;
          const topY = Math.floor((1.0 - d * d) * isl.h + wave + 8);
          const bottomY = Math.max(2, Math.floor(8 - (1.0 - d * d) * 6));

          for (let y = bottomY; y <= topY; y++) {
            let mat = 3; // 岩石
            if (y === topY) mat = 1; // 草地
            else if (y >= topY - 3) mat = 2; // 泥土
            this.setVoxel(x, y, z, mat);
          }

          // 在主島低漥處鋪一點水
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