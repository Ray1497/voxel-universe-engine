import {
  DEBRIS_STRIDE_FLOATS,
  HEADER_INTS,
  MAX_DEBRIS,
} from './shared_state';

interface DebrisParticle {
  x: number; y: number; z: number;
  vx: number; vy: number; vz: number;
  size: number;
  id: number;
  life: number;
}

const CHUNK_SIZE = 32;
const CHUNK_VOXELS = 32 * 32 * 32; // 32768
const WORLD_CX = 8;
const WORLD_CY = 4;
const WORLD_CZ = 8;
const WORLD_W = 256;
const WORLD_H = 128;
const WORLD_D = 256;
const EMPTY_CHUNK = 0xffffffff;

// 相容舊版單層與新版雙層稀疏網格
let useSparse = false;
let gridSize = 64;
let voxels: Uint32Array | null = null;
let macroGrid: Uint32Array | null = null;
let chunkPool: Uint32Array | null = null;

let debrisOut: Float32Array | null = null;
let header: Int32Array | null = null;
let pool: DebrisParticle[] = [];
let tickId = 0;

function getVoxel(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);

  if (useSparse && macroGrid && chunkPool) {
    if (ix < 0 || iy < 0 || iz < 0 || ix >= WORLD_W || iy >= WORLD_H || iz >= WORLD_D) {
      return 0;
    }
    const cx = ix >> 5;
    const cy = iy >> 5;
    const cz = iz >> 5;
    const slot = macroGrid[cx + cy * WORLD_CX + cz * WORLD_CX * WORLD_CY];
    if (slot === EMPTY_CHUNK) return 0;

    const lx = ix & 31;
    const ly = iy & 31;
    const lz = iz & 31;
    return chunkPool[slot * CHUNK_VOXELS + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE];
  }

  if (!voxels || ix < 0 || iy < 0 || iz < 0 || ix >= gridSize || iy >= gridSize || iz >= gridSize) {
    return 0;
  }
  return voxels[ix + iy * gridSize + iz * gridSize * gridSize];
}

function stepPhysics(dt: number) {
  if ((!voxels && !chunkPool) || !debrisOut || !header) return;

  const gravity = -28.0;
  const active: DebrisParticle[] = [];

  for (const p of pool) {
    p.life -= dt;
    if (p.life <= 0) continue;

    p.vy += gravity * dt;

    // 依速度決定子步數，避免高速碎片直接穿過薄體素層
    const speed = Math.hypot(p.vx, p.vy, p.vz);
    const steps = Math.min(4, Math.max(1, Math.ceil((speed * dt) / 0.45)));
    const subDt = dt / steps;
    const r = Math.max(0.15, p.size * 0.85);

    for (let s = 0; s < steps; s++) {
      // Y 軸碰撞
      const nextY = p.y + p.vy * subDt;
      const checkY = p.vy < 0 ? nextY - r : nextY + r;
      if (getVoxel(p.x, checkY, p.z) !== 0) {
        if (p.vy < 0) {
          p.y = Math.floor(checkY) + 1.0 + r;
        }
        p.vy = Math.abs(p.vy) < 1.2 ? 0 : -p.vy * 0.42;
        p.vx *= 0.82;
        p.vz *= 0.82;
      } else {
        p.y = nextY;
      }

      // X 軸碰撞
      const nextX = p.x + p.vx * subDt;
      const checkX = p.vx < 0 ? nextX - r : nextX + r;
      if (getVoxel(checkX, p.y, p.z) !== 0) {
        p.vx = -p.vx * 0.45;
      } else {
        p.x = nextX;
      }

      // Z 軸碰撞
      const nextZ = p.z + p.vz * subDt;
      const checkZ = p.vz < 0 ? nextZ - r : nextZ + r;
      if (getVoxel(p.x, p.y, checkZ) !== 0) {
        p.vz = -p.vz * 0.45;
      } else {
        p.z = nextZ;
      }
    }

    active.push(p);
  }

  pool = active;

  // 零拷貝直接寫入 SharedArrayBuffer
  for (let i = 0; i < MAX_DEBRIS; i++) {
    const base = i * DEBRIS_STRIDE_FLOATS;
    if (i < active.length) {
      const p = active[i];
      const fade = Math.min(1, p.life);
      debrisOut[base + 0] = p.x;
      debrisOut[base + 1] = p.y;
      debrisOut[base + 2] = p.z;
      debrisOut[base + 3] = p.size * fade;
      debrisOut[base + 4] = p.id;
      debrisOut[base + 5] = 1.0;
    } else {
      debrisOut[base + 5] = 0.0;
    }
  }

  tickId = (tickId + 1) | 0;
  Atomics.store(header, 0, active.length);
  Atomics.store(header, 1, tickId);
}

self.onmessage = (e: MessageEvent) => {
  const msg = e.data;
  if (msg.type === 'init') {
    if (msg.macroGridSab && msg.chunkPoolSab) {
      useSparse = true;
      macroGrid = new Uint32Array(msg.macroGridSab);
      chunkPool = new Uint32Array(msg.chunkPoolSab);
    } else {
      useSparse = false;
      gridSize = msg.gridSize ?? 64;
      voxels = new Uint32Array(msg.voxelSab);
    }

    debrisOut = new Float32Array(msg.debrisSab);
    header = new Int32Array(msg.headerSab, 0, HEADER_INTS);

    // 固定 60Hz 物理 Tick，與螢幕刷新率完全解耦
    const fixedDt = 1 / 60;
    setInterval(() => stepPhysics(fixedDt), 1000 / 60);
  } else if (msg.type === 'spawn') {
    for (const p of msg.particles as DebrisParticle[]) {
      if (pool.length < MAX_DEBRIS) {
        pool.push(p);
      }
    }
  }
};