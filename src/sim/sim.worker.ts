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

interface ClusterBlock {
  ox: number; oy: number; oz: number; // 相對於質心的局部座標偏移
  id: number;
}

interface ClusterSpawn {
  cx: number; cy: number; cz: number;
  vx: number; vy: number; vz: number;
  avx: number; avy: number; avz: number;
  blocks: ClusterBlock[];
}

interface RigidCluster {
  cx: number; cy: number; cz: number;
  vx: number; vy: number; vz: number;
  qx: number; qy: number; qz: number; qw: number;
  avx: number; avy: number; avz: number;
  blocks: ClusterBlock[];
  colliders: ClusterBlock[]; // 精簡碰撞採樣點（極端角點 + 底部 + 均勻取樣）
  invInertia: number;        // 1 / I_avg（質量因子於衝量中互相消去）
  maxRadius: number;
  age: number;
  restTime: number;
}

const CHUNK_SIZE = 32;
const CHUNK_VOXELS = 32 * 32 * 32; // 32768
const WORLD_CX = 8;
const WORLD_CY = 4;
const WORLD_W = 256;
const WORLD_H = 128;
const WORLD_D = 256;
const EMPTY_CHUNK = 0xffffffff;

const SIZE_TO_RADIUS = 1.0;
const CLUSTER_BLOCK_RADIUS = 0.495; // 保持整塊結構緊密拼接
const BLOCK_HALF = 0.49;

const GRAVITY = -20.0;
const FLOOR_BOUNCE = 0.18;
const WALL_BOUNCE = 0.20;
const GROUND_FRICTION = 0.78;
const ANGULAR_DAMPING = 0.72;
const STOP_VY_THRESHOLD = 2.0;

// 剛體二次碎裂參數
const CLUSTER_SHATTER_GRACE = 0.08;   // 剛分離時的防誤觸緩衝 (秒)
const CLUSTER_SHATTER_SPEED = 5.2;    // 落地法向衝擊門檻（約自由落下 0.7 格以上）
const CLUSTER_MAX_INTACT_TIME = 3.5;  // 逾時強制解體避免卡死在斜坡
const CLUSTER_MAX_REST_TIME = 0.35;   // 低速停穩後解體
const CLUSTER_MAX_ANG_SPEED = 8.0;

let useSparse = false;
let gridSize = 64;
let voxels: Uint32Array | null = null;
let macroGrid: Uint32Array | null = null;
let chunkPool: Uint32Array | null = null;

let debrisOut: Float32Array | null = null;
let header: Int32Array | null = null;
let pool: ActiveDebris[] = [];
let clusters: RigidCluster[] = [];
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

function normalizeQuat(q: { qx: number; qy: number; qz: number; qw: number }) {
  const len = Math.hypot(q.qx, q.qy, q.qz, q.qw);
  if (len < 1e-6) {
    q.qx = 0;
    q.qy = 0;
    q.qz = 0;
    q.qw = 1;
    return;
  }
  const inv = 1 / len;
  q.qx *= inv;
  q.qy *= inv;
  q.qz *= inv;
  q.qw *= inv;
}

function integrateQuat(
  body: { qx: number; qy: number; qz: number; qw: number; avx: number; avy: number; avz: number },
  dt: number
) {
  if (body.avx === 0 && body.avy === 0 && body.avz === 0) return;
  const halfDt = 0.5 * dt;
  const wx = body.avx, wy = body.avy, wz = body.avz;
  const qx = body.qx, qy = body.qy, qz = body.qz, qw = body.qw;

  body.qx += (wy * qz - wz * qy + wx * qw) * halfDt;
  body.qy += (wz * qx - wx * qz + wy * qw) * halfDt;
  body.qz += (wx * qy - wy * qx + wz * qw) * halfDt;
  body.qw += (-wx * qx - wy * qy - wz * qz) * halfDt;
  normalizeQuat(body);
}

// 與 debris_instanced.wgsl 的 quatRotate 完全一致
function rotateByQuat(
  qx: number, qy: number, qz: number, qw: number,
  vx: number, vy: number, vz: number
): [number, number, number] {
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function clampAngVel(body: { avx: number; avy: number; avz: number }, maxSpeed: number) {
  const mag = Math.hypot(body.avx, body.avy, body.avz);
  if (mag > maxSpeed) {
    const s = maxSpeed / mag;
    body.avx *= s;
    body.avy *= s;
    body.avz *= s;
  }
}

function insertParticle(raw: DebrisParticle) {
  const p: ActiveDebris = {
    x: raw.x, y: raw.y, z: raw.z,
    vx: raw.vx, vy: raw.vy, vz: raw.vz,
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

function buildColliders(blocks: ClusterBlock[]): ClusterBlock[] {
  if (blocks.length <= 48) return blocks;

  const picked = new Set<number>();
  let minX = 0, maxX = 0, minY = 0, maxY = 0, minZ = 0, maxZ = 0;
  for (let i = 1; i < blocks.length; i++) {
    const b = blocks[i];
    if (b.ox < blocks[minX].ox) minX = i;
    if (b.ox > blocks[maxX].ox) maxX = i;
    if (b.oy < blocks[minY].oy) minY = i;
    if (b.oy > blocks[maxY].oy) maxY = i;
    if (b.oz < blocks[minZ].oz) minZ = i;
    if (b.oz > blocks[maxZ].oz) maxZ = i;
  }
  picked.add(minX); picked.add(maxX);
  picked.add(minY); picked.add(maxY);
  picked.add(minZ); picked.add(maxZ);

  // 優先保留最底層的方塊，避免傾倒觸地漏判
  const byHeight = blocks.map((_, i) => i).sort((a, b) => blocks[a].oy - blocks[b].oy);
  for (let i = 0; i < Math.min(24, byHeight.length); i++) {
    picked.add(byHeight[i]);
  }

  // 其餘額度均勻取樣到上限 64 點
  const target = 64;
  const stride = Math.max(1, Math.floor(blocks.length / (target - picked.size + 1)));
  for (let i = 0; i < blocks.length && picked.size < target; i += stride) {
    picked.add(i);
  }

  const out: ClusterBlock[] = [];
  for (const idx of picked) out.push(blocks[idx]);
  return out;
}

function totalClusterBlocks(): number {
  let sum = 0;
  for (const c of clusters) sum += c.blocks.length;
  return sum;
}

function insertCluster(raw: ClusterSpawn) {
  if (!raw.blocks || raw.blocks.length === 0) return;

  // 防止大量連續倒塌塞爆 1024 上限，優先移除最舊的剛體群組
  while (clusters.length > 0 && totalClusterBlocks() + raw.blocks.length > MAX_DEBRIS) {
    clusters.shift();
  }

  let sumInertia = 0;
  let maxRadius = 0.5;
  for (const b of raw.blocks) {
    const rSq = b.ox * b.ox + b.oy * b.oy + b.oz * b.oz;
    // 平行軸定理對任意轉軸的各向平均 + 單位方塊自身慣量 1/6
    sumInertia += (2 / 3) * rSq + 1 / 6;
    const r = Math.sqrt(rSq);
    if (r > maxRadius) maxRadius = r;
  }
  const avgInertia = Math.max(1.0, sumInertia / raw.blocks.length);

  const cluster: RigidCluster = {
    cx: raw.cx, cy: raw.cy, cz: raw.cz,
    vx: raw.vx, vy: raw.vy, vz: raw.vz,
    qx: 0, qy: 0, qz: 0, qw: 1,
    avx: raw.avx, avy: raw.avy, avz: raw.avz,
    blocks: raw.blocks,
    colliders: buildColliders(raw.blocks),
    invInertia: 1.0 / avgInertia,
    maxRadius,
    age: 0,
    restTime: 0,
  };
  clusters.push(cluster);
}

function shatterCluster(c: RigidCluster, impactSpeed: number) {
  const intensity = Math.min(2.2, Math.max(0.25, impactSpeed / 8.0));

  for (const b of c.blocks) {
    const [rx, ry, rz] = rotateByQuat(c.qx, c.qy, c.qz, c.qw, b.ox, b.oy, b.oz);
    let wx = c.cx + rx;
    let wy = c.cy + ry;
    let wz = c.cz + rz;

    // 剛體表面點速度：v_p = v_cm + ω × r
    const vpx = c.vx + (c.avy * rz - c.avz * ry);
    const vpy = c.vy + (c.avz * rx - c.avx * rz);
    const vpz = c.vz + (c.avx * ry - c.avy * rx);

    const hLen = Math.hypot(rx, rz);
    const oxDir = hLen > 0.05 ? rx / hLen : (Math.random() - 0.5) * 2;
    const ozDir = hLen > 0.05 ? rz / hLen : (Math.random() - 0.5) * 2;
    const pSize = 0.36 + Math.random() * 0.11;

    // 避免觸地當下部分方塊卡進地面下方消失
    if (getVoxel(wx, wy, wz) !== 0) {
      wy = Math.floor(wy) + 1.0 + pSize;
    }

    insertParticle({
      x: wx, y: wy, z: wz,
      vx: vpx * 0.45 + oxDir * (1.1 + intensity * 2.2) + (Math.random() - 0.5) * 2.8,
      vy: Math.max(0.8, Math.abs(vpy) * 0.25 + intensity * 2.0 + Math.random() * 2.4),
      vz: vpz * 0.45 + ozDir * (1.1 + intensity * 2.2) + (Math.random() - 0.5) * 2.8,
      size: pSize,
      id: b.id,
      life: 2.2 + Math.random() * 1.4,
      qx: c.qx, qy: c.qy, qz: c.qz, qw: c.qw,
      avx: c.avx + (Math.random() - 0.5) * 10,
      avy: c.avy + (Math.random() - 0.5) * 10,
      avz: c.avz + (Math.random() - 0.5) * 10,
    });
  }
}

function stepClusters(dt: number) {
  const surviving: RigidCluster[] = [];

  for (const c of clusters) {
    c.age += dt;
    if (c.cy < -20) continue;

    const angSpeed = Math.hypot(c.avx, c.avy, c.avz);
    const tipSpeed = Math.hypot(c.vx, c.vy, c.vz) + angSpeed * c.maxRadius;
    const steps = Math.min(4, Math.max(1, Math.ceil((tipSpeed * dt) / 0.45)));
    const subDt = dt / steps;
    let shattered = false;

    for (let s = 0; s < steps; s++) {
      const prevCx = c.cx;
      const prevCz = c.cz;

      c.vy += GRAVITY * subDt;
      c.cx += c.vx * subDt;
      c.cy += c.vy * subDt;
      c.cz += c.vz * subDt;
      integrateQuat(c, subDt);

      // 輕微空氣阻尼維持旋轉手感穩定
      c.avx *= 0.996;
      c.avy *= 0.996;
      c.avz *= 0.996;

      let floorHits = 0;
      let maxPen = 0;
      let sumRx = 0, sumRy = 0, sumRz = 0;
      let sumVpy = 0;
      let maxDownImpact = 0;

      let wallHits = 0;
      let maxWallSpeed = 0;

      for (const b of c.colliders) {
        const [rx, ry, rz] = rotateByQuat(c.qx, c.qy, c.qz, c.qw, b.ox, b.oy, b.oz);
        const wx = c.cx + rx;
        const wy = c.cy + ry;
        const wz = c.cz + rz;

        const vpx = c.vx + (c.avy * rz - c.avz * ry);
        const vpy = c.vy + (c.avz * rx - c.avx * rz);
        const vpz = c.vz + (c.avx * ry - c.avy * rx);

        const footY = wy - BLOCK_HALF;
        if (getVoxel(wx, footY, wz) !== 0) {
          const floorTop = Math.floor(footY) + 1.0;
          const pen = floorTop - footY;
          if (pen > 0 && pen <= 1.25) {
            floorHits++;
            if (pen > maxPen) maxPen = pen;
            sumRx += rx;
            sumRy += ry;
            sumRz += rz;
            sumVpy += vpy;
            if (vpy < 0 && -vpy > maxDownImpact) maxDownImpact = -vpy;
            continue;
          }
        }

        if (c.age >= CLUSTER_SHATTER_GRACE && getVoxel(wx, wy, wz) !== 0) {
          wallHits++;
          const spd = Math.hypot(vpx, vpy, vpz);
          if (spd > maxWallSpeed) maxWallSpeed = spd;
        }
      }

      if (floorHits > 0) {
        // 先推回地面之上，再決定解體或剛體反彈
        c.cy += maxPen;

        const impactSpeed = Math.max(maxDownImpact, maxWallSpeed * 0.85);
        const hitHard =
          c.age >= CLUSTER_SHATTER_GRACE &&
          (impactSpeed >= CLUSTER_SHATTER_SPEED || (floorHits >= 3 && maxDownImpact >= 2.8));

        if (hitHard || c.age >= CLUSTER_MAX_INTACT_TIME || c.restTime >= CLUSTER_MAX_REST_TIME) {
          shatterCluster(c, impactSpeed);
          shattered = true;
          break;
        }

        // 輕微觸地／刮到邊緣：依平均接觸點施加法向衝量與槓桿力矩 (r × (0,1,0) = (-rz, 0, rx))
        const avgRx = sumRx / floorHits;
        const avgRz = sumRz / floorHits;
        const avgVpy = sumVpy / floorHits;

        if (avgVpy < 0) {
          const rnX = -avgRz;
          const rnZ = avgRx;
          const rnSq = rnX * rnX + rnZ * rnZ;
          const j = (-(1 + 0.16) * avgVpy) / (1 + rnSq * c.invInertia);

          c.vy += j;
          c.avx += j * rnX * c.invInertia;
          c.avz += j * rnZ * c.invInertia;
          clampAngVel(c, CLUSTER_MAX_ANG_SPEED);
        }

        c.vx *= 0.85;
        c.vz *= 0.85;
        c.avx *= 0.88;
        c.avy *= 0.88;
        c.avz *= 0.88;

        if (Math.abs(c.vy) < 1.2 && Math.hypot(c.vx, c.vz) < 1.5) {
          c.restTime += subDt;
        } else {
          c.restTime = 0;
        }
      } else if (wallHits > 0 && c.age >= CLUSTER_SHATTER_GRACE) {
        c.cx = prevCx;
        c.cz = prevCz;

        if (maxWallSpeed >= CLUSTER_SHATTER_SPEED * 1.15) {
          shatterCluster(c, maxWallSpeed * 0.8);
          shattered = true;
          break;
        }
        c.vx = -c.vx * 0.25;
        c.vz = -c.vz * 0.25;
        c.avx *= 0.8;
        c.avz *= 0.8;
        c.restTime = 0;
      } else {
        c.restTime = 0;
        if (c.age >= CLUSTER_MAX_INTACT_TIME) {
          shatterCluster(c, Math.hypot(c.vx, c.vy, c.vz));
          shattered = true;
          break;
        }
      }
    }

    if (!shattered) {
      surviving.push(c);
    }
  }

  clusters = surviving;
}

function stepPhysics(dt: number) {
  if ((!voxels && !chunkPool) || !debrisOut || !header) return;

  // 先步進剛體群組（觸地解體的方塊會直接寫入 pool，同一幀立即接續模擬）
  stepClusters(dt);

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

    integrateQuat(p, dt);
    active.push(p);
  }

  pool = active;

  // 零拷貝輸出到 SharedArrayBuffer：優先渲染完整剛體群組，剩餘額度給獨立飛散碎片
  let cursor = 0;
  for (const c of clusters) {
    for (const b of c.blocks) {
      if (cursor >= MAX_DEBRIS) break;
      const [rx, ry, rz] = rotateByQuat(c.qx, c.qy, c.qz, c.qw, b.ox, b.oy, b.oz);
      const base = cursor * DEBRIS_STRIDE_FLOATS;

      debrisOut[base + 0] = c.cx + rx;
      debrisOut[base + 1] = c.cy + ry;
      debrisOut[base + 2] = c.cz + rz;
      debrisOut[base + 3] = CLUSTER_BLOCK_RADIUS;
      debrisOut[base + 4] = c.qx;
      debrisOut[base + 5] = c.qy;
      debrisOut[base + 6] = c.qz;
      debrisOut[base + 7] = c.qw;
      debrisOut[base + 8] = b.id;
      debrisOut[base + 9] = 1.0;
      debrisOut[base + 10] = 0.0;
      debrisOut[base + 11] = 0.0;
      cursor++;
    }
    if (cursor >= MAX_DEBRIS) break;
  }

  const startPoolIdx = Math.max(0, active.length - (MAX_DEBRIS - cursor));
  for (let i = startPoolIdx; i < active.length && cursor < MAX_DEBRIS; i++) {
    const p = active[i];
    const base = cursor * DEBRIS_STRIDE_FLOATS;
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
    cursor++;
  }

  for (let i = cursor; i < MAX_DEBRIS; i++) {
    debrisOut[i * DEBRIS_STRIDE_FLOATS + 9] = 0.0;
  }

  tickId = (tickId + 1) | 0;
  Atomics.store(header, 0, cursor);
  Atomics.store(header, 1, tickId);
  Atomics.store(header, 2, clusters.length);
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
  } else if (msg.type === 'spawn_cluster') {
    for (const c of msg.clusters as ClusterSpawn[]) {
      insertCluster(c);
    }
  }
};