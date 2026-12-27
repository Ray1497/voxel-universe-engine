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
  // 四元數姿勢與角速度 (rad/s)，若 spawn 時未帶入會自動預設為單位四元數與 0
  qx?: number; qy?: number; qz?: number; qw?: number;
  avx?: number; avy?: number; avz?: number;
}

interface ActiveDebris {
  x: number; y: number; z: number;
  vx: number; vy: number; vz: number;
  size: number;
  id: number;
  life: number;
  qx: number; qy: number; qz: number; qw: number;
  avx: number; avy: number; avz: number;
}

const CHUNK_SIZE = 32;
const CHUNK_VOXELS = 32 * 32 * 32; // 32768
const WORLD_CX = 8;
const WORLD_CY = 4;
const WORLD_W = 256;
const WORLD_H = 128;
const WORLD_D = 256;
const EMPTY_CHUNK = 0xffffffff;

// Instanced Cube 半徑與 posSize.w 一致
const SIZE_TO_RADIUS = 1.0;

const GRAVITY = -20.0;
const FLOOR_BOUNCE = 0.18;
const WALL_BOUNCE = 0.20;
const GROUND_FRICTION = 0.78;
const ANGULAR_DAMPING = 0.72;
const STOP_VY_THRESHOLD = 2.0;

let useSparse = false;
let gridSize = 64;
let voxels: Uint32Array | null = null;
let macroGrid: Uint32Array | null = null;
let chunkPool: Uint32Array | null = null;

let debrisOut: Float32Array | null = null;
let header: Int32Array | null = null;
let pool: ActiveDebris[] = [];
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

function normalizeQuat(p: ActiveDebris) {
  const len = Math.hypot(p.qx, p.qy, p.qz, p.qw);
  if (len < 1e-6) {
    p.qx = 0;
    p.qy = 0;
    p.qz = 0;
    p.qw = 1;
    return;
  }
  const inv = 1 / len;
  p.qx *= inv;
  p.qy *= inv;
  p.qz *= inv;
  p.qw *= inv;
}

function insertParticle(raw: DebrisParticle) {
  const p: ActiveDebris = {
    x: raw.x,
    y: raw.y,
    z: raw.z,
    vx: raw.vx,
    vy: raw.vy,
    vz: raw.vz,
    size: raw.size,
    id: raw.id,
    life: raw.life,
    qx: raw.qx ?? 0,
    qy: raw.qy ?? 0,
    qz: raw.qz ?? 0,
    qw: raw.qw ?? 1,
    avx: raw.avx ?? 0,
    avy: raw.avy ?? 0,
    avz: raw.avz ?? 0,
  };
  normalizeQuat(p);

  if (pool.length < MAX_DEBRIS) {
    pool.push(p);
    return;
  }
  // 池滿時優先覆蓋剩餘壽命最短的舊粒子
  let oldestIdx = 0;
  let minLife = pool[0].life;
  for (let i = 1; i < pool.length; i++) {
    if (pool[i].life < minLife) {
      minLife = pool[i].life;
      oldestIdx = i;
    }
  }
  pool[oldestIdx] = p;
}

function stepPhysics(dt: number) {
  if ((!voxels && !chunkPool) || !debrisOut || !header) return;

  const active: ActiveDebris[] = [];

  for (const p of pool) {
    p.life -= dt;
    if (p.life <= 0) continue;

    p.vy += GRAVITY * dt;

    const speed = Math.hypot(p.vx, p.vy, p.vz);
    const steps = Math.min(4, Math.max(1, Math.ceil((speed * dt) / 0.45)));
    const subDt = dt / steps;
    const r = Math.max(0.12, p.size * SIZE_TO_RADIUS);

    for (let s = 0; s < steps; s++) {
      // Y 軸碰撞
      const nextY = p.y + p.vy * subDt;
      const checkY = p.vy < 0 ? nextY - r : nextY + r;
      if (getVoxel(p.x, checkY, p.z) !== 0) {
        if (p.vy < 0) {
          p.y = Math.floor(checkY) + 1.0 + r;
          p.vy = Math.abs(p.vy) < STOP_VY_THRESHOLD ? 0 : -p.vy * FLOOR_BOUNCE;
          p.vx *= GROUND_FRICTION;
          p.vz *= GROUND_FRICTION;
          p.avx *= ANGULAR_DAMPING;
          p.avy *= ANGULAR_DAMPING;
          p.avz *= ANGULAR_DAMPING;
          if (Math.hypot(p.avx, p.avy, p.avz) < 0.25) {
            p.avx = 0;
            p.avy = 0;
            p.avz = 0;
          }
        } else {
          p.y = Math.floor(checkY) - r;
          p.vy = -p.vy * FLOOR_BOUNCE;
        }
      } else {
        p.y = nextY;
      }

      // X 軸碰撞
      const nextX = p.x + p.vx * subDt;
      const checkX = p.vx < 0 ? nextX - r : nextX + r;
      if (getVoxel(checkX, p.y, p.z) !== 0) {
        p.x = p.vx < 0 ? Math.floor(checkX) + 1.0 + r : Math.floor(checkX) - r;
        p.vx = Math.abs(p.vx) < 0.5 ? 0 : -p.vx * WALL_BOUNCE;
      } else {
        p.x = nextX;
      }

      // Z 軸碰撞
      const nextZ = p.z + p.vz * subDt;
      const checkZ = p.vz < 0 ? nextZ - r : nextZ + r;
      if (getVoxel(p.x, p.y, checkZ) !== 0) {
        p.z = p.vz < 0 ? Math.floor(checkZ) + 1.0 + r : Math.floor(checkZ) - r;
        p.vz = Math.abs(p.vz) < 0.5 ? 0 : -p.vz * WALL_BOUNCE;
      } else {
        p.z = nextZ;
      }
    }

    // 四元數角速度積分：dq/dt = 0.5 * ω ⊗ q
    if (p.avx !== 0 || p.avy !== 0 || p.avz !== 0) {
      const halfDt = 0.5 * dt;
      const wx = p.avx;
      const wy = p.avy;
      const wz = p.avz;
      const qx = p.qx;
      const qy = p.qy;
      const qz = p.qz;
      const qw = p.qw;

      p.qx += (wy * qz - wz * qy + wx * qw) * halfDt;
      p.qy += (wz * qx - wx * qz + wy * qw) * halfDt;
      p.qz += (wx * qy - wy * qx + wz * qw) * halfDt;
      p.qw += (-wx * qx - wy * qy - wz * qz) * halfDt;
      normalizeQuat(p);
    }

    active.push(p);
  }

  pool = active;

  // 零拷貝直接寫入 SharedArrayBuffer (12 floats = 3 x vec4f)
  for (let i = 0; i < MAX_DEBRIS; i++) {
    const base = i * DEBRIS_STRIDE_FLOATS;
    if (i < active.length) {
      const p = active[i];
      const fade = Math.min(1, p.life);
      const visSize = p.size * fade;
      const sinkOffset = (p.size - visSize) * SIZE_TO_RADIUS;

      debrisOut[base + 0] = p.x;
      debrisOut[base + 1] = p.y - sinkOffset;
      debrisOut[base + 2] = p.z;
      debrisOut[base + 3] = visSize;
      debrisOut[base + 4] = p.qx;
      debrisOut[base + 5] = p.qy;
      debrisOut[base + 6] = p.qz;
      debrisOut[base + 7] = p.qw;
      debrisOut[base + 8] = p.id;
      debrisOut[base + 9] = 1.0;
      debrisOut[base + 10] = 0.0;
      debrisOut[base + 11] = 0.0;
    } else {
      debrisOut[base + 9] = 0.0;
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

    const fixedDt = 1 / 60;
    setInterval(() => stepPhysics(fixedDt), 1000 / 60);
  } else if (msg.type === 'spawn') {
    for (const p of msg.particles as DebrisParticle[]) {
      insertParticle(p);
    }
  }
};