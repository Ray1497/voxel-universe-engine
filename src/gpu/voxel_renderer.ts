import type { GpuContext } from './context';
import { createStorageBuffer, createUniformBuffer } from './buffers';
import {
  CHUNK_SIZE,
  CHUNK_VOXEL_COUNT,
  ChunkManager,
  WORLD_CHUNKS_X,
  WORLD_CHUNKS_Y,
  WORLD_CHUNKS_Z,
} from '../world/chunk_manager';
import {
  createSharedSimBuffers,
  DEBRIS_STRIDE_FLOATS,
  MAX_DEBRIS,
} from '../sim/shared_state';
import {
  createWorldPos,
  formatWorldPos,
  toRelativeF32,
  type WorldPos,
} from '../math/world_pos';
import rayDdaWgsl from './shaders/ray_dda.wgsl?raw';

type WasmPhysics = {
  physics_version: () => string;
  analyze_collapse: (
    voxels: Uint32Array,
    w: number,
    h: number,
    d: number,
    maxCantilever: number
  ) => Uint32Array;
  analyze_collapse_clusters?: (
    voxels: Uint32Array,
    w: number,
    h: number,
    d: number,
    baseCantilever: number,
    anchorEdges: boolean
  ) => Uint32Array;
};

type DebrisSpawn = {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  size: number;
  id: number;
  life: number;
};

type CollapseNode = {
  x: number;
  y: number;
  z: number;
  id: number;
  exposed: boolean;
};

const WORLD_W = WORLD_CHUNKS_X * CHUNK_SIZE; // 256
const WORLD_H = WORLD_CHUNKS_Y * CHUNK_SIZE; // 128
const WORLD_D = WORLD_CHUNKS_Z * CHUNK_SIZE; // 256

const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (v: number[]) => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

export class VoxelRenderer {
  private gpu: GpuContext;
  private pipeline: GPURenderPipeline;
  private bindGroup: GPUBindGroup;
  private uniformBuffer: GPUBuffer;
  private macroBuffer: GPUBuffer;
  private chunkPoolBuffer: GPUBuffer;
  private debrisBuffer: GPUBuffer;

  private chunks: ChunkManager;
  private macroGridShared: Uint32Array;
  private chunkPoolShared: Uint32Array;
  private debrisGpuData: Float32Array;
  private simHeader: Int32Array;
  private worker: Worker;
  private wasmPhysics: WasmPhysics | null = null;

  // 128-bit 星區原點與串流中心 (單位: Chunk = 32 格)
  private originCX = 0;
  private originCZ = 0;
  private islandOrigin: WorldPos = createWorldPos(0, 0, 0, 1000n, 0n, -500n);
  private hudCoordEl: HTMLElement | null = null;
  private lastHudUpdate = 0;

  // 對應 WGSL Uniforms: 36 floats (144 bytes，含 debrisMin / debrisMax)
  private uniformData = new Float32Array(36);
  private blastPos: [number, number, number] = [0, 0, 0];
  private blastIntensity = 0;

  // 相機觀察中心相對於目前 256x128x256 視窗的偏移量
  private targetOffset = [WORLD_W * 0.5, 22, WORLD_D * 0.5];
  private moveKeys = new Set<string>();
  private lastTime = 0;

  private yaw = 0.7;
  private pitch = 0.48;
  private dist = 260;
  private dragging = false;
  private moved = false;
  private lastX = 0;
  private lastY = 0;
  private downX = 0;
  private downY = 0;

  public readonly voxelCount: number;

  constructor(gpu: GpuContext) {
    this.gpu = gpu;
    const { device, format, canvas } = gpu;

    const hud = document.getElementById('hud');
    const showError = (msg: string) => {
      if (hud) {
        hud.style.color = '#ff6b6b';
        hud.innerHTML += `<br>[GPU錯誤] ${msg}`;
      }
    };

    if (hud) {
      const coordDiv = document.createElement('div');
      coordDiv.style.fontSize = '11px';
      coordDiv.style.opacity = '0.85';
      coordDiv.style.marginTop = '4px';
      hud.appendChild(coordDiv);
      this.hudCoordEl = coordDiv;
    }

    // 1. 建立兩層式稀疏體素管理器，啟用無限世界串流與測試地標
    this.chunks = new ChunkManager(64);
    this.chunks.streamAround(this.originCX, this.originCZ);
    this.voxelCount = WORLD_W * WORLD_H * WORLD_D;

    // 2. 初始化 SharedArrayBuffer 與物理 Worker
    const { voxelSab, debrisSab, headerSab } = createSharedSimBuffers(16);
    this.debrisGpuData = new Float32Array(debrisSab);
    this.simHeader = new Int32Array(headerSab);

    const macroGridSab = new SharedArrayBuffer(this.chunks.macroGrid.byteLength);
    this.macroGridShared = new Uint32Array(macroGridSab);
    this.macroGridShared.set(this.chunks.macroGrid);

    const chunkPoolSab = new SharedArrayBuffer(this.chunks.chunkPool.byteLength);
    this.chunkPoolShared = new Uint32Array(chunkPoolSab);
    this.chunkPoolShared.set(this.chunks.chunkPool);

    this.worker = new Worker(new URL('../sim/sim.worker.ts', import.meta.url), { type: 'module' });
    this.worker.postMessage({
      type: 'init',
      gridSize: 4,
      voxelSab,
      macroGridSab,
      chunkPoolSab,
      debrisSab,
      headerSab,
    });

    // 非同步載入 Rust/WASM 物理核心（從網頁根目錄解析，避免誤抓 /assets/wasm/）
    const wasmUrl = new URL('./wasm/core_physics.js', window.location.href).href;
    import(/* @vite-ignore */ wasmUrl)
      .then(async (mod) => {
        await mod.default();
        this.wasmPhysics = mod;
        console.log('✅ WASM 載入成功:', mod.physics_version());
      })
      .catch((err) => {
        console.warn('WASM 尚未編譯或載入失敗，將略過 FEA 結構崩塌:', err);
      });

    // 3. 上傳初始 macroGrid 與 chunkPool 到 WebGPU Storage Buffer，並清空初始髒標記
    this.macroBuffer = createStorageBuffer(device, this.chunks.macroGrid);
    this.chunkPoolBuffer = createStorageBuffer(device, this.chunks.chunkPool);
    this.chunks.consumeDirtyUpdates();

    this.uniformBuffer = createUniformBuffer(device, this.uniformData.byteLength);
    this.debrisBuffer = device.createBuffer({
      size: this.debrisGpuData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // 4. 編譯 WGSL 並攔截錯誤
    const shaderModule = device.createShaderModule({ code: rayDdaWgsl });
    shaderModule.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === 'error') {
          showError(`第 ${m.lineNum} 行: ${m.message}`);
        }
      }
    });

    device.pushErrorScope('validation');
    this.pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: shaderModule, entryPoint: 'vs_main' },
      fragment: { module: shaderModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.macroBuffer } },
        { binding: 2, resource: { buffer: this.chunkPoolBuffer } },
        { binding: 3, resource: { buffer: this.debrisBuffer } },
      ],
    });
    device.popErrorScope().then((err) => {
      if (err) showError(err.message);
    });

    // 5. 相機旋轉與點擊破壞
    canvas.style.cursor = 'grab';
    canvas.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.moved = false;
      this.downX = e.clientX;
      this.downY = e.clientY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.style.cursor = 'grabbing';
    });
    window.addEventListener('pointerup', (e) => {
      if (this.dragging && !this.moved) {
        this.blastAtScreenPos(e.clientX, e.clientY, 4.0);
      }
      this.dragging = false;
      canvas.style.cursor = 'grab';
    });
    window.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      if (Math.hypot(e.clientX - this.downX, e.clientY - this.downY) > 6) {
        this.moved = true;
      }
      this.yaw -= (e.clientX - this.lastX) * 0.006;
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - this.lastY) * 0.006));
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });
    canvas.addEventListener(
      'wheel',
      (e) => {
        this.dist = Math.max(40, Math.min(480, this.dist + e.deltaY * 0.25));
      },
      { passive: true }
    );

    // 6. 鍵盤漫遊控制 (WASD / 方向鍵 / Q / E)
    window.addEventListener('keydown', (e) => this.moveKeys.add(e.key.toLowerCase()));
    window.addEventListener('keyup', (e) => this.moveKeys.delete(e.key.toLowerCase()));

    // 7. 手機螢幕漫遊方向鍵
    this.mountMobileControls();
  }

  private mountMobileControls() {
    const pad = document.createElement('div');
    pad.style.cssText = [
      'position:fixed',
      'right:16px',
      'bottom:24px',
      'display:grid',
      'grid-template-columns:44px 44px 44px',
      'grid-template-rows:44px 44px',
      'gap:6px',
      'z-index:20',
      'user-select:none',
      'touch-action:none',
    ].join(';');

    const makeBtn = (label: string, key: string, col: number, row: number) => {
      const btn = document.createElement('button');
      btn.textContent = label;
      btn.style.cssText = [
        `grid-column:${col}`,
        `grid-row:${row}`,
        'background:rgba(12,24,48,0.65)',
        'color:#fff',
        'border:1px solid rgba(120,190,255,0.45)',
        'border-radius:10px',
        'font-size:16px',
        'backdrop-filter:blur(4px)',
      ].join(';');
      const down = (e: Event) => {
        e.preventDefault();
        e.stopPropagation();
        this.moveKeys.add(key);
      };
      const up = (e: Event) => {
        e.preventDefault();
        e.stopPropagation();
        this.moveKeys.delete(key);
      };
      btn.addEventListener('pointerdown', down);
      btn.addEventListener('pointerup', up);
      btn.addEventListener('pointerleave', up);
      btn.addEventListener('pointercancel', up);
      return btn;
    };

    pad.appendChild(makeBtn('↑', 'w', 2, 1));
    pad.appendChild(makeBtn('←', 'a', 1, 2));
    pad.appendChild(makeBtn('↓', 's', 2, 2));
    pad.appendChild(makeBtn('→', 'd', 3, 2));
    document.body.appendChild(pad);
  }

  /** 只同步有變動的 Chunk Slot，避免每次爆炸整池重傳 8 MB */
  private syncWorldBuffers() {
    const { macroDirty, dirtySlots } = this.chunks.consumeDirtyUpdates();
    if (macroDirty) {
      this.macroGridShared.set(this.chunks.macroGrid);
      this.gpu.device.queue.writeBuffer(
        this.macroBuffer,
        0,
        this.chunks.macroGrid.buffer,
        this.chunks.macroGrid.byteOffset,
        this.chunks.macroGrid.byteLength
      );
    }

    const chunkBytes = CHUNK_VOXEL_COUNT * 4;
    for (const slot of dirtySlots) {
      const startElem = slot * CHUNK_VOXEL_COUNT;
      const byteOffset = startElem * 4;
      this.chunkPoolShared.set(
        this.chunks.chunkPool.subarray(startElem, startElem + CHUNK_VOXEL_COUNT),
        startElem
      );
      this.gpu.device.queue.writeBuffer(
        this.chunkPoolBuffer,
        byteOffset,
        this.chunks.chunkPool.buffer,
        this.chunks.chunkPool.byteOffset + byteOffset,
        chunkBytes
      );
    }
  }

  private updateMovementAndStreaming(dt: number) {
    let fwd = 0;
    let strafe = 0;
    let vert = 0;

    if (this.moveKeys.has('w') || this.moveKeys.has('arrowup')) fwd += 1;
    if (this.moveKeys.has('s') || this.moveKeys.has('arrowdown')) fwd -= 1;
    if (this.moveKeys.has('d') || this.moveKeys.has('arrowright')) strafe += 1;
    if (this.moveKeys.has('a') || this.moveKeys.has('arrowleft')) strafe -= 1;
    if (this.moveKeys.has('e') || this.moveKeys.has(' ')) vert += 1;
    if (this.moveKeys.has('q') || this.moveKeys.has('shift')) vert -= 1;

    if (fwd === 0 && strafe === 0 && vert === 0) return;

    const speed = 75 * dt;
    const dirX = -Math.sin(this.yaw);
    const dirZ = -Math.cos(this.yaw);
    const rightX = Math.cos(this.yaw);
    const rightZ = -Math.sin(this.yaw);

    this.targetOffset[0] += (dirX * fwd + rightX * strafe) * speed;
    this.targetOffset[2] += (dirZ * fwd + rightZ * strafe) * speed;
    this.targetOffset[1] = Math.max(4, Math.min(96, this.targetOffset[1] + vert * speed * 0.6));

    // Floating Origin：當偏移超過 32 格（一個 Chunk）時，平移星區並觸發動態串流
    let shiftX = 0;
    let shiftZ = 0;
    const center = WORLD_W * 0.5;
    while (this.targetOffset[0] - center >= CHUNK_SIZE) {
      this.targetOffset[0] -= CHUNK_SIZE;
      shiftX += 1;
    }
    while (this.targetOffset[0] - center <= -CHUNK_SIZE) {
      this.targetOffset[0] += CHUNK_SIZE;
      shiftX -= 1;
    }
    while (this.targetOffset[2] - center >= CHUNK_SIZE) {
      this.targetOffset[2] -= CHUNK_SIZE;
      shiftZ += 1;
    }
    while (this.targetOffset[2] - center <= -CHUNK_SIZE) {
      this.targetOffset[2] += CHUNK_SIZE;
      shiftZ -= 1;
    }

    if (shiftX !== 0 || shiftZ !== 0) {
      this.originCX += shiftX;
      this.originCZ += shiftZ;
      this.islandOrigin = createWorldPos(
        0,
        0,
        0,
        1000n + BigInt(this.originCX),
        0n,
        -500n + BigInt(this.originCZ)
      );

      if (this.chunks.streamAround(this.originCX, this.originCZ)) {
        this.syncWorldBuffers();
      }
    }
  }

  private getCameraBasis() {
    const target = this.targetOffset;
    const camLocal = [
      target[0] + Math.cos(this.pitch) * Math.sin(this.yaw) * this.dist,
      target[1] + Math.sin(this.pitch) * this.dist,
      target[2] + Math.cos(this.pitch) * Math.cos(this.yaw) * this.dist,
    ];

    const cameraWorld = createWorldPos(
      this.islandOrigin.lx + camLocal[0],
      this.islandOrigin.ly + camLocal[1],
      this.islandOrigin.lz + camLocal[2],
      this.islandOrigin.sx,
      this.islandOrigin.sy,
      this.islandOrigin.sz
    );
    const relCam = toRelativeF32(cameraWorld, this.islandOrigin);

    const camFwd = norm(sub(target, relCam));
    const camRight = norm(cross(camFwd, [0, 1, 0]));
    const camUp = cross(camRight, camFwd);
    return { camPos: relCam, camFwd, camRight, camUp, cameraWorld };
  }

  private raycastVoxel(ro: number[], rd: number[], maxSteps = 384): [number, number, number] | null {
    const bounds = [WORLD_W, WORLD_H, WORLD_D];
    const invD = rd.map((c) => 1 / (Math.abs(c) < 1e-6 ? 1e-6 : c));
    let tmin = -Infinity;
    let tmax = Infinity;
    for (let i = 0; i < 3; i++) {
      const t0 = (0 - ro[i]) * invD[i];
      const t1 = (bounds[i] - ro[i]) * invD[i];
      tmin = Math.max(tmin, Math.min(t0, t1));
      tmax = Math.min(tmax, Math.max(t0, t1));
    }
    if (tmax < Math.max(tmin, 0)) return null;

    const tStart = Math.max(tmin, 0) + 0.0001;
    const sp = [ro[0] + rd[0] * tStart, ro[1] + rd[1] * tStart, ro[2] + rd[2] * tStart];

    let mx = Math.floor(Math.max(0, Math.min(WORLD_W - 0.001, sp[0])));
    let my = Math.floor(Math.max(0, Math.min(WORLD_H - 0.001, sp[1])));
    let mz = Math.floor(Math.max(0, Math.min(WORLD_D - 0.001, sp[2])));

    const sx = rd[0] < 0 ? -1 : 1;
    const sy = rd[1] < 0 ? -1 : 1;
    const sz = rd[2] < 0 ? -1 : 1;

    const ddx = Math.abs(1 / Math.max(Math.abs(rd[0]), 1e-6));
    const ddy = Math.abs(1 / Math.max(Math.abs(rd[1]), 1e-6));
    const ddz = Math.abs(1 / Math.max(Math.abs(rd[2]), 1e-6));

    let sdx = (rd[0] < 0 ? sp[0] - mx : mx + 1 - sp[0]) * ddx;
    let sdy = (rd[1] < 0 ? sp[1] - my : my + 1 - sp[1]) * ddy;
    let sdz = (rd[2] < 0 ? sp[2] - mz : mz + 1 - sp[2]) * ddz;

    for (let i = 0; i < maxSteps; i++) {
      if (mx < 0 || my < 0 || mz < 0 || mx >= WORLD_W || my >= WORLD_H || mz >= WORLD_D) break;
      if (this.chunks.getVoxel(mx, my, mz) !== 0) return [mx, my, mz];

      if (sdx < sdy) {
        if (sdx < sdz) { sdx += ddx; mx += sx; }
        else           { sdz += ddz; mz += sz; }
      } else {
        if (sdy < sdz) { sdy += ddy; my += sy; }
        else           { sdz += ddz; mz += sz; }
      }
    }
    return null;
  }

  private blastAtScreenPos(clientX: number, clientY: number, radius: number) {
    const rect = this.gpu.canvas.getBoundingClientRect();
    const uvX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const uvY = ((clientY - rect.top) / rect.height) * 2 - 1;
    const aspect = rect.width / rect.height;
    const sx = uvX * aspect;
    const sy = -uvY;

    const { camPos, camFwd, camRight, camUp } = this.getCameraBasis();
    const rd = norm([
      camFwd[0] + sx * camRight[0] * 0.65 + sy * camUp[0] * 0.65,
      camFwd[1] + sx * camRight[1] * 0.65 + sy * camUp[1] * 0.65,
      camFwd[2] + sx * camRight[2] * 0.65 + sy * camUp[2] * 0.65,
    ]);

    const hit = this.raycastVoxel(camPos, rd, 384);
    if (!hit) return;

    const [hx, hy, hz] = hit;
    this.blastPos = [hx + 0.5, hy + 0.5, hz + 0.5];
    this.blastIntensity = 1.0;

    const rCeil = Math.ceil(radius);
    const rSq = radius * radius;
    let changed = false;
    const newParticles: DebrisSpawn[] = [];

    for (let z = Math.max(0, hz - rCeil); z <= Math.min(WORLD_D - 1, hz + rCeil); z++) {
      for (let y = Math.max(0, hy - rCeil); y <= Math.min(WORLD_H - 1, hy + rCeil); y++) {
        for (let x = Math.max(0, hx - rCeil); x <= Math.min(WORLD_W - 1, hx + rCeil); x++) {
          const dx = x - hx, dy = y - hy, dz = z - hz;
          if (dx * dx + dy * dy + dz * dz <= rSq) {
            const matId = this.chunks.getVoxel(x, y, z);
            if (matId !== 0) {
              this.chunks.setVoxel(x, y, z, 0);
              changed = true;

              if (newParticles.length < MAX_DEBRIS && Math.random() < 0.6) {
                const len = Math.hypot(dx, dy, dz) || 1;
                newParticles.push({
                  x: x + 0.5,
                  y: y + 0.5,
                  z: z + 0.5,
                  vx: (dx / len) * (5 + Math.random() * 8) + (Math.random() - 0.5) * 4,
                  vy: Math.max(3, (dy / len) * 8 + 8 + Math.random() * 6),
                  vz: (dz / len) * (5 + Math.random() * 8) + (Math.random() - 0.5) * 4,
                  // Shader 以 size 當半徑：實際邊長 0.44 ~ 0.72 格
                  size: 0.22 + Math.random() * 0.14,
                  id: matId,
                  life: 2.2 + Math.random() * 1.3,
                });
              }
            }
          }
        }
      }
    }

    // 呼叫 Rust/WASM 材質承重 FEA + 連通分群：各群組獨立計算質心與傾倒方向
    if (changed && this.wasmPhysics) {
      const boxR = 14;
      const boxH = 34;
      const minX = Math.max(0, hx - boxR);
      const maxX = Math.min(WORLD_W - 1, hx + boxR);
      const minY = Math.max(0, hy - 4);
      const maxY = Math.min(WORLD_H - 1, hy + boxH);
      const minZ = Math.max(0, hz - boxR);
      const maxZ = Math.min(WORLD_D - 1, hz + boxR);

      const w = maxX - minX + 1;
      const h = maxY - minY + 1;
      const d = maxZ - minZ + 1;
      const localVoxels = new Uint32Array(w * h * d);

      for (let lz = 0; lz < d; lz++) {
        for (let ly = 0; ly < h; ly++) {
          for (let lx = 0; lx < w; lx++) {
            localVoxels[lx + ly * w + lz * w * h] = this.chunks.getVoxel(
              minX + lx,
              minY + ly,
              minZ + lz
            );
          }
        }
      }

      const clusters = new Map<number, CollapseNode[]>();

      const isAirOrOut = (x: number, y: number, z: number) => {
        if (x < 0 || y < 0 || z < 0 || x >= WORLD_W || y >= WORLD_H || z >= WORLD_D) return true;
        return this.chunks.getVoxel(x, y, z) === 0;
      };

      const pushNode = (wx: number, wy: number, wz: number, cid: number) => {
        const matId = this.chunks.getVoxel(wx, wy, wz);
        if (matId === 0) return;
        const exposed =
          isAirOrOut(wx + 1, wy, wz) || isAirOrOut(wx - 1, wy, wz) ||
          isAirOrOut(wx, wy + 1, wz) || isAirOrOut(wx, wy - 1, wz) ||
          isAirOrOut(wx, wy, wz + 1) || isAirOrOut(wx, wy, wz - 1);
        let list = clusters.get(cid);
        if (!list) {
          list = [];
          clusters.set(cid, list);
        }
        list.push({ x: wx, y: wy, z: wz, id: matId, exposed });
      };

      if (this.wasmPhysics.analyze_collapse_clusters) {
        const packed = this.wasmPhysics.analyze_collapse_clusters(localVoxels, w, h, d, 5, false);
        for (let i = 0; i < packed.length; i += 4) {
          pushNode(minX + packed[i], minY + packed[i + 1], minZ + packed[i + 2], packed[i + 3]);
        }
      } else {
        const flat = this.wasmPhysics.analyze_collapse(localVoxels, w, h, d, 5);
        for (let i = 0; i < flat.length; i += 3) {
          pushNode(minX + flat[i], minY + flat[i + 1], minZ + flat[i + 2], 0);
        }
      }

      // 先同幀清除所有失去支撐的靜態體素，再依各群組外殼比例分配碎塊配額
      const surfaces: Array<{ nodes: CollapseNode[]; surface: CollapseNode[] }> = [];
      let totalSurface = 0;
      for (const nodes of clusters.values()) {
        for (const it of nodes) {
          this.chunks.setVoxel(it.x, it.y, it.z, 0);
        }
        const surf = nodes.filter((it) => it.exposed);
        surfaces.push({ nodes, surface: surf });
        totalSurface += surf.length;
      }

      const totalBudget = Math.max(0, MAX_DEBRIS - newParticles.length);
      for (const { nodes, surface } of surfaces) {
        if (surface.length === 0 || totalSurface === 0) continue;

        let sumX = 0;
        let sumZ = 0;
        for (const it of nodes) {
          sumX += it.x;
          sumZ += it.z;
        }
        const cx = sumX / nodes.length;
        const cz = sumZ / nodes.length;

        // 傾倒方向：朝向缺口側；若像樹木一樣對稱在炸點正上方，就順著射線方向倒下
        let tx = hx - cx;
        let tz = hz - cz;
        if (Math.hypot(tx, tz) < 0.8) {
          tx = rd[0];
          tz = rd[2];
        }
        const tLen = Math.hypot(tx, tz) || 1;
        tx /= tLen;
        tz /= tLen;

        const remaining = Math.max(0, MAX_DEBRIS - newParticles.length);
        const quota = Math.min(
          remaining,
          Math.max(1, Math.ceil((totalBudget * surface.length) / totalSurface))
        );
        const step = surface.length > quota ? surface.length / quota : 1;

        for (let i = 0; i < quota && Math.floor(i * step) < surface.length; i++) {
          const it = surface[Math.floor(i * step)];
          const hRel = Math.max(0, it.y - hy);
          const sideOffset = (it.x - cx) * tx + (it.z - cz) * tz;

          newParticles.push({
            x: it.x + 0.5,
            y: it.y + 0.5,
            z: it.z + 0.5,
            vx: tx * (0.8 + hRel * 0.16),
            vy: -1.5 - Math.max(0, sideOffset) * 0.22,
            vz: tz * (0.8 + hRel * 0.16),
            // Shader 以 size 當半徑：0.49 => 實際邊長 0.98 格
            size: 0.49,
            id: it.id,
            life: 3.0,
          });
        }
      }
    }

    if (changed) {
      this.syncWorldBuffers();
    }

    if (newParticles.length > 0) {
      this.worker.postMessage({ type: 'spawn', particles: newParticles });
    }
  }

  public render(timeSec: number) {
    const dt = this.lastTime > 0 ? Math.min(0.1, timeSec - this.lastTime) : 0.016;
    this.lastTime = timeSec;
    this.updateMovementAndStreaming(dt);

    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp, cameraWorld } = this.getCameraBasis();

    if (this.hudCoordEl && timeSec - this.lastHudUpdate > 0.1) {
      this.lastHudUpdate = timeSec;
      const tick = Atomics.load(this.simHeader, 1);
      const wasmStatus = this.wasmPhysics ? 'WASM:ON' : 'WASM:OFF';
      this.hudCoordEl.textContent = `${formatWorldPos(cameraWorld)} | Chunks: ${this.chunks.activeChunkCount}/${this.chunks.maxChunks} | Tick: ${tick} | ${wasmStatus}`;
    }

    // 計算碎塊群外包圍盒（Global AABB），讓 GPU 可跳過沒對準碎塊區的像素
    const activeDebrisCount = Atomics.load(this.simHeader, 0);
    const clampedCount = Math.min(Math.max(activeDebrisCount, 0), MAX_DEBRIS);
    let dMinX = 1e9, dMinY = 1e9, dMinZ = 1e9;
    let dMaxX = -1e9, dMaxY = -1e9, dMaxZ = -1e9;

    if (clampedCount > 0) {
      for (let i = 0; i < clampedCount; i++) {
        const base = i * DEBRIS_STRIDE_FLOATS;
        if (this.debrisGpuData[base + 5] < 0.5) continue;
        const r = this.debrisGpuData[base + 3];
        if (r <= 0.001) continue;
        const x = this.debrisGpuData[base + 0];
        const y = this.debrisGpuData[base + 1];
        const z = this.debrisGpuData[base + 2];
        if (x - r < dMinX) dMinX = x - r;
        if (y - r < dMinY) dMinY = y - r;
        if (z - r < dMinZ) dMinZ = z - r;
        if (x + r > dMaxX) dMaxX = x + r;
        if (y + r > dMaxY) dMaxY = y + r;
        if (z + r > dMaxZ) dMaxZ = z + r;
      }

      device.queue.writeBuffer(
        this.debrisBuffer,
        0,
        this.debrisGpuData.buffer,
        this.debrisGpuData.byteOffset,
        clampedCount * DEBRIS_STRIDE_FLOATS * 4
      );
    }

    if (dMinX > dMaxX) {
      dMinX = 0; dMinY = 0; dMinZ = 0;
      dMaxX = -1; dMaxY = -1; dMaxZ = -1;
    }

    if (this.blastIntensity > 0) {
      this.blastIntensity = Math.max(0, this.blastIntensity - 0.06);
    }

    const u = this.uniformData;
    u[0] = canvas.width;
    u[1] = canvas.height;
    u[2] = timeSec;
    u[3] = clampedCount;
    u[4] = camPos[0]; u[5] = camPos[1]; u[6] = camPos[2];
    u[8] = camRight[0]; u[9] = camRight[1]; u[10] = camRight[2];
    u[12] = camUp[0]; u[13] = camUp[1]; u[14] = camUp[2];
    u[16] = camFwd[0]; u[17] = camFwd[1]; u[18] = camFwd[2];
    u[20] = WORLD_W; u[21] = WORLD_H; u[22] = WORLD_D;
    u[24] = this.blastPos[0];
    u[25] = this.blastPos[1];
    u[26] = this.blastPos[2];
    u[27] = this.blastIntensity;
    u[28] = dMinX; u[29] = dMinY; u[30] = dMinZ; u[31] = 0;
    u[32] = dMaxX; u[33] = dMaxY; u[34] = dMaxZ; u[35] = 0;

    device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1.0 },
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}