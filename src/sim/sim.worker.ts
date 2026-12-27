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

let gridSize = 64;
let voxels: Uint32Array | null = null;
let debrisOut: Float32Array | null = null;
let header: Int32Array | null = null;
let pool: DebrisParticle[] = [];
let tickId = 0;

function getVoxel(x: number, y: number, z: number): number {
  if (!voxels || x < 0 || y < 0 || z < 0 || x >= gridSize || y >= gridSize || z >= gridSize) {
    return 0;
  }
  return voxels[x + y * gridSize + z * gridSize * gridSize];
}

function stepPhysics(dt: number) {
  if (!voxels || !debrisOut || !header) return;

  const gravity = -28.0;
  const active: DebrisParticle[] = [];

  for (const p of pool) {
    p.life -= dt;
    if (p.life <= 0) continue;

    p.vy += gravity * dt;

    // Y 軸與體素地面碰撞彈跳
    const nextY = p.y + p.vy * dt;
    if (getVoxel(Math.floor(p.x), Math.floor(nextY - p.size), Math.floor(p.z)) !== 0) {
      p.vy = -p.vy * 0.45;
      p.vx *= 0.78;
      p.vz *= 0.78;
    } else {
      p.y = nextY;
    }

    // X / Z 軸側邊碰撞
    const nextX = p.x + p.vx * dt;
    if (getVoxel(Math.floor(nextX), Math.floor(p.y), Math.floor(p.z)) !== 0) {
      p.vx = -p.vx * 0.5;
    } else {
      p.x = nextX;
    }

    const nextZ = p.z + p.vz * dt;
    if (getVoxel(Math.floor(p.x), Math.floor(p.y), Math.floor(nextZ)) !== 0) {
      p.vz = -p.vz * 0.5;
    } else {
      p.z = nextZ;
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
    gridSize = msg.gridSize;
    voxels = new Uint32Array(msg.voxelSab);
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