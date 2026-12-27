export const CHUNK_SIZE = 32;
export const CHUNK_VOXEL_COUNT = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE; // 32,768

export const WORLD_CHUNKS_X = 8;
export const WORLD_CHUNKS_Y = 4;
export const WORLD_CHUNKS_Z = 8;
export const EMPTY_CHUNK = 0xffffffff;

function hash2D(x: number, z: number): number {
  let n = Math.imul(x, 374761393) + Math.imul(z, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export class ChunkManager {
  public readonly macroGrid: Uint32Array;
  public readonly chunkPool: Uint32Array;
  public readonly maxChunks: number;

  private freeSlots: number[] = [];
  private activeCount = 0;

  private currentOriginCX: number | null = null;
  private currentOriginCZ: number | null = null;

  // 地形破壞記憶：紀錄被玩家修改/炸毀的全域體素座標 "wx,wy,wz" -> matId
  private deltaEdits = new Map<string, number>();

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

  public get editCount(): number {
    return this.deltaEdits.size;
  }

  private getMacroIndex(cx: number, cy: number, cz: number): number {
    return cx + cy * WORLD_CHUNKS_X + cz * WORLD_CHUNKS_X * WORLD_CHUNKS_Y;
  }

  public clearAll() {
    this.macroGrid.fill(EMPTY_CHUNK);
    this.freeSlots.length = 0;
    for (let i = this.maxChunks - 1; i >= 0; i--) {
      this.freeSlots.push(i);
    }
    this.activeCount = 0;
  }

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

  /** 內部寫入（不記錄到玩家破壞記憶，供地形生成使用） */
  private setVoxelInternal(wx: number, wy: number, wz: number, id: number): boolean {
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

  /** 對外寫入（自動寫入破壞記憶 Delta Cache） */
  public setVoxel(wx: number, wy: number, wz: number, id: number): boolean {
    const changed = this.setVoxelInternal(wx, wy, wz, id);
    if (changed && this.currentOriginCX !== null && this.currentOriginCZ !== null) {
      const gx = this.currentOriginCX * CHUNK_SIZE + wx;
      const gz = this.currentOriginCZ * CHUNK_SIZE + wz;
      this.deltaEdits.set(`${gx},${wy},${gz}`, id);
    }
    return changed;
  }

  /** 在指定局部座標種一棵體素小樹 (樹幹=5, 樹葉=6) */
  private placeTree(x: number, baseY: number, z: number, height: number) {
    for (let y = 1; y <= height; y++) {
      this.setVoxelInternal(x, baseY + y, z, 5); // 樹幹
    }
    const crownY = baseY + height;
    for (let dy = -1; dy <= 2; dy++) {
      const r = dy === 2 ? 1 : 2;
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          if (Math.abs(dx) === 2 && Math.abs(dz) === 2 && dy === -1) continue;
          if (dy === 2 && Math.abs(dx) + Math.abs(dz) > 1) continue;
          this.setVoxelInternal(x + dx, crownY + dy, z + dz, 6); // 樹葉
        }
      }
    }
  }

  public streamAround(originCX: number, originCZ: number): boolean {
    if (this.currentOriginCX === originCX && this.currentOriginCZ === originCZ) {
      return false;
    }
    this.currentOriginCX = originCX;
    this.currentOriginCZ = originCZ;

    this.clearAll();

    const cellSize = 64;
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
        if (hash2D(cx, cz) > 0.55) continue;

        const r = 18 + Math.floor(hash2D(cx + 17, cz - 31) * 22);
        const h = 14 + Math.floor(hash2D(cx - 53, cz + 11) * 20);
        const offX = (hash2D(cx + 91, cz + 7) - 0.5) * 20;
        const offZ = (hash2D(cx - 13, cz - 79) - 0.5) * 20;
        const baseY = 6 + Math.floor(hash2D(cx + 3, cz + 41) * 18);

        const islWorldX = cx * cellSize + cellSize * 0.5 + offX;
        const islWorldZ = cz * cellSize + cellSize * 0.5 + offZ;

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
              let mat = 3;
              if (y === topY) mat = 1;
              else if (y >= topY - 3) mat = 2;
              this.setVoxelInternal(x, y, z, mat);
            }

            if (topY < baseY + 2 && baseY <= 12) {
              for (let y = topY + 1; y <= baseY + 2; y++) {
                this.setVoxelInternal(x, y, z, 4);
              }
            } else if (d < 0.72 && topY >= baseY + 3 && hash2D(wx * 3, wz * 3) > 0.968) {
              // 在島嶼高處草地稀疏地長出體素樹木
              const treeH = 4 + Math.floor(hash2D(wx + 19, wz - 23) * 3);
              this.placeTree(x, topY, z, treeH);
            }
          }
        }
      }
    }

    // 重新套用目前視窗範圍內的玩家破壞/修改記憶
    if (this.deltaEdits.size > 0) {
      for (const [key, matId] of this.deltaEdits) {
        const parts = key.split(',');
        const gx = Number(parts[0]);
        const gy = Number(parts[1]);
        const gz = Number(parts[2]);
        const lx = gx - worldMinX;
        const lz = gz - worldMinZ;
        if (lx >= 0 && lx < WORLD_CHUNKS_X * CHUNK_SIZE && lz >= 0 && lz < WORLD_CHUNKS_Z * CHUNK_SIZE) {
          this.setVoxelInternal(lx, gy, lz, matId);
        }
      }
    }

    return true;
  }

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
            this.setVoxelInternal(x, y, z, mat);
          }

          if (topY < 10) {
            for (let y = topY + 1; y <= 10; y++) {
              this.setVoxelInternal(x, y, z, 4);
            }
          }
        }
      }
    }
  }
}
