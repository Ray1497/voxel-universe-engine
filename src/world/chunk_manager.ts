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

  // Dirty Chunk 局部上傳追蹤
  private dirtySlots = new Set<number>();
  private macroDirty = false;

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

  /** 取得自上次同步以來有變動的 Chunk Slot，並重置髒標記 */
  public consumeDirtyUpdates(): { macroDirty: boolean; dirtySlots: number[] } {
    const updates = {
      macroDirty: this.macroDirty,
      dirtySlots: Array.from(this.dirtySlots),
    };
    this.macroDirty = false;
    this.dirtySlots.clear();
    return updates;
  }

  public clearAll() {
    this.macroGrid.fill(EMPTY_CHUNK);
    this.freeSlots.length = 0;
    for (let i = this.maxChunks - 1; i >= 0; i--) {
      this.freeSlots.push(i);
    }
    this.activeCount = 0;
    this.dirtySlots.clear();
    this.macroDirty = true;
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
      this.macroDirty = true;
      this.chunkPool.fill(0, slot * CHUNK_VOXEL_COUNT, (slot + 1) * CHUNK_VOXEL_COUNT);
      this.dirtySlots.add(slot);
    }

    const lx = wx & 31;
    const ly = wy & 31;
    const lz = wz & 31;
    const pIdx = slot * CHUNK_VOXEL_COUNT + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE;
    if (this.chunkPool[pIdx] === id) return false;
    this.chunkPool[pIdx] = id;
    this.dirtySlots.add(slot);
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
      this.setVoxelInternal(x, baseY + y, z, 5);
    }
    const crownY = baseY + height;
    for (let dy = -1; dy <= 2; dy++) {
      const r = dy === 2 ? 1 : 2;
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          if (Math.abs(dx) === 2 && Math.abs(dz) === 2 && dy === -1) continue;
          if (dy === 2 && Math.abs(dx) + Math.abs(dz) > 1) continue;
          this.setVoxelInternal(x + dx, crownY + dy, z + dz, 6);
        }
      }
    }
  }

  /** 在全域 (128, 128) 生成測試地標：三層石造觀測塔 + 雙柱石橋 + 運河 */
  private placeTestLandmarks(worldMinX: number, worldMinZ: number) {
    const maxW = WORLD_CHUNKS_X * CHUNK_SIZE;
    const maxD = WORLD_CHUNKS_Z * CHUNK_SIZE;

    const setGlobal = (gx: number, gy: number, gz: number, id: number) => {
      const lx = gx - worldMinX;
      const lz = gz - worldMinZ;
      if (lx < 0 || lx >= maxW || lz < 0 || lz >= maxD) return;
      this.setVoxelInternal(lx, gy, lz, id);
    };

    // 若整個地標區都不在目前視窗內就跳過
    if (
      152 < worldMinX || 104 >= worldMinX + maxW ||
      142 < worldMinZ || 114 >= worldMinZ + maxD
    ) {
      return;
    }

    // 1. 平整基座平台 (gx: 104..152, gz: 114..142, topY = 14)
    for (let gz = 114; gz <= 142; gz++) {
      for (let gx = 104; gx <= 152; gx++) {
        const isCanal = gx >= 123 && gx <= 133 && gz >= 120 && gz <= 136;
        if (isCanal) {
          for (let y = 6; y <= 9; y++) setGlobal(gx, y, gz, 3);
          for (let y = 10; y <= 12; y++) setGlobal(gx, y, gz, 4); // 運河水
          continue;
        }
        for (let y = 6; y <= 13; y++) setGlobal(gx, y, gz, 3);
        setGlobal(gx, 14, gz, 1); // 草地表面
      }
    }

    // 2. 雙柱石橋（橋墩 gx: 120..122 與 134..136，跨距 11 格，搭配 maxCantilever=5）
    for (let gz = 126; gz <= 130; gz++) {
      for (let y = 9; y <= 19; y++) {
        for (let gx = 120; gx <= 122; gx++) setGlobal(gx, y, gz, 3);
        for (let gx = 134; gx <= 136; gx++) setGlobal(gx, y, gz, 3);
      }
    }
    // 橋面石板 (y=20)、木質橋道 (y=21) 與石護欄
    for (let gx = 118; gx <= 138; gx++) {
      for (let gz = 126; gz <= 130; gz++) {
        setGlobal(gx, 20, gz, 3);
        if (gz === 126 || gz === 130) {
          setGlobal(gx, 21, gz, 3);
          if ((gx - 121) % 4 === 0) setGlobal(gx, 22, gz, 3);
        } else {
          setGlobal(gx, 21, gz, 5);
        }
      }
    }

    // 3. 右側階梯引道 (gx: 139..144)
    for (let i = 0; i < 6; i++) {
      const gx = 139 + i;
      const top = 19 - i;
      for (let gz = 126; gz <= 130; gz++) {
        for (let y = 14; y <= top; y++) {
          const isDeck = y === top && gz >= 127 && gz <= 129;
          setGlobal(gx, y, gz, isDeck ? 5 : 3);
        }
      }
    }

    // 4. 左側三層石造觀測塔 (中心 114, 128；範圍 gx: 111..117, gz: 125..131)
    const tcx = 114;
    const tcz = 128;
    for (let dz = -3; dz <= 3; dz++) {
      for (let dx = -3; dx <= 3; dx++) {
        const gx = tcx + dx;
        const gz = tcz + dz;
        const onWall = Math.abs(dx) === 3 || Math.abs(dz) === 3;
        const isOpening = dx === 0 || dz === 0;

        setGlobal(gx, 14, gz, 3); // 塔基

        for (let y = 15; y <= 32; y++) {
          const isFloor = y === 20 || y === 26 || y === 32;
          if (isFloor) {
            setGlobal(gx, y, gz, 3);
          } else if (onWall) {
            const isDoorHeight =
              (y >= 15 && y <= 18) ||
              (y >= 21 && y <= 24) ||
              (y >= 27 && y <= 30);
            if (!(isOpening && isDoorHeight)) {
              setGlobal(gx, y, gz, 3);
            }
          }
        }

        // 頂樓垛口
        if (onWall && ((dx + dz) & 1) === 0) {
          setGlobal(gx, 33, gz, 3);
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

    // 先生成測試地標，確保不受隨機島嶼擠佔 Chunk 配額
    this.placeTestLandmarks(worldMinX, worldMinZ);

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
            const wx = worldMinX + x;
            const wz = worldMinZ + z;
            // 避開測試地標區域
            if (wx >= 104 && wx <= 152 && wz >= 114 && wz <= 142) continue;

            const dx = x - localCX;
            const dz = z - localCZ;
            const d = Math.hypot(dx, dz) / r;
            if (d >= 1.0) continue;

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
            } else if (
              d < 0.72 &&
              topY >= baseY + 3 &&
              !(wx >= 102 && wx <= 154 && wz >= 112 && wz <= 144) &&
              hash2D(wx * 3, wz * 3) > 0.968
            ) {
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