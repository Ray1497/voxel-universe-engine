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
import debrisInstancedWgsl from './shaders/debris_instanced.wgsl?raw';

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
  qx?: number;
  qy?: number;
  qz?: number;
  qw?: number;
  avx?: number;
  avy?: number;
  avz?: number;
};

type CollapseNode = {
  x: number;
  y: number;
  z: number;
  id: number;
  exposed: boolean;
};

type ClusterSpawn = {
  cx: number;
  cy: number;
  cz: number;
  vx: number;
  vy: number;
  vz: number;
  avx: number;
  avy: number;
  avz: number;
  blocks: Array<{ ox: number; oy: number; oz: number; id: number }>;
};

const WORLD_W = WORLD_CHUNKS_X * CHUNK_SIZE; // 256
const WORLD_H = WORLD_CHUNKS_Y * CHUNK_SIZE; // 128
const WORLD_D = WORLD_CHUNKS_Z * CHUNK_SIZE; // 256

// 兩個 Shader 共用同一組投影參數，保證 frag_depth 與光柵化立方體精準對齊
const Z_NEAR = 0.5;
const Z_FAR = 1200.0;
const FOV_TAN = 0.65;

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
  private debrisPipeline: GPURenderPipeline;
  private debrisBindGroup: GPUBindGroup;
  private depthTexture: GPUTexture | null = null;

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

  private originCX = 0;
  private originCZ = 0;
  private islandOrigin: WorldPos = createWorldPos(0, 0, 0, 1000n, 0n, -500n);
  private hudCoordEl: HTMLElement | null = null;
  private lastHudUpdate = 0;

  // 對應 WGSL Uniforms: 28 floats (112 bytes)
  private uniformData = new Float32Array(28);
  private blastPos: [number, number, number] = [0, 0, 0];
  private blastIntensity = 0;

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

    // 3. 建立 GPU Buffers
    this.macroBuffer = createStorageBuffer(device, this.chunks.macroGrid);
    this.chunkPoolBuffer = createStorageBuffer(device, this.chunks.chunkPool);
    this.chunks.consumeDirtyUpdates();

    this.uniformBuffer = createUniformBuffer(device, this.uniformData.byteLength);
    this.debrisBuffer = device.createBuffer({
      size: this.debrisGpuData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // 4. 編譯兩組 WGSL 並檢查錯誤
    const rayDdaModule = device.createShaderModule({ code: rayDdaWgsl });
    rayDdaModule.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === 'error') {
          showError(`[ray_dda] 第 ${m.lineNum} 行: ${m.message}`);
        }
      }
    });

    const debrisModule = device.createShaderModule({ code: debrisInstancedWgsl });
    debrisModule.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === 'error') {
          showError(`[debris_instanced] 第 ${m.lineNum} 行: ${m.message}`);
        }
      }
    });

    device.pushErrorScope('validation');

    // Pass 1：全螢幕體素 Ray DDA，直接寫入 frag_depth
    this.pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: rayDdaModule, entryPoint: 'vs_main' },
      fragment: { module: rayDdaModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
    });

    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.macroBuffer } },
        { binding: 2, resource: { buffer: this.chunkPoolBuffer } },
      ],
    });

    // Pass 2：硬體加速 Instanced Cube Pass，支援四元數旋轉與深度遮蔽
    this.debrisPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: debrisModule, entryPoint: 'vs_main' },
      fragment: { module: debrisModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'back',
        frontFace: 'ccw',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    this.debrisBindGroup = device.createBindGroup({
      layout: this.debrisPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.debrisBuffer } },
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

  private ensureDepthTexture(width: number, height: number): GPUTexture {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    if (!this.depthTexture || this.depthTexture.width !== w || this.depthTexture.height !== h) {
      this.depthTexture?.destroy();
      this.depthTexture = this.gpu.device.createTexture({
        size: [w, h],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    return this.depthTexture;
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
      camFwd[0] + sx * camRight[0] * FOV_TAN + sy * camUp[0] * FOV_TAN,
      camFwd[1] + sx * camRight[1] * FOV_TAN + sy * camUp[1] * FOV_TAN,
      camFwd[2] + sx * camRight[2] * FOV_TAN + sy * camUp[2] * FOV_TAN,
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
    const newClusters: ClusterSpawn[] = [];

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
                  size: 0.22 + Math.random() * 0.14,
                  id: matId,
                  life: 2.2 + Math.random() * 1.3,
                  // 爆炸碎片隨機翻滾角速度
                  avx: (Math.random() - 0.5) * 10,
                  avy: (Math.random() - 0.5) * 10,
                  avz: (Math.random() - 0.5) * 10,
                });
              }
            }
          }
        }
      }
    }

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
      let clusterBlockBudget = totalBudget;
      for (const { nodes, surface } of surfaces) {
        if (surface.length === 0 || totalSurface === 0 || clusterBlockBudget <= 0) continue;

        // 用完整群組（含內部體素）計算真實 3D 質心
        let sumX = 0;
        let sumY = 0;
        let sumZ = 0;
        for (const it of nodes) {
          sumX += it.x + 0.5;
          sumY += it.y + 0.5;
          sumZ += it.z + 0.5;
        }
        const cx = sumX / nodes.length;
        const cy = sumY / nodes.length;
        const cz = sumZ / nodes.length;

        let tx = hx + 0.5 - cx;
        let tz = hz + 0.5 - cz;
        if (Math.hypot(tx, tz) < 0.8) {
          tx = rd[0];
          tz = rd[2];
        }
        const tLen = Math.hypot(tx, tz) || 1;
        tx /= tLen;
        tz /= tLen;

        const quota = Math.min(
          clusterBlockBudget,
          Math.max(1, Math.ceil((totalBudget * surface.length) / totalSurface))
        );
        const step = surface.length > quota ? surface.length / quota : 1;
        const blocks: ClusterSpawn['blocks'] = [];

        for (let i = 0; i < quota && Math.floor(i * step) < surface.length; i++) {
          const it = surface[Math.floor(i * step)];
          blocks.push({
            ox: it.x + 0.5 - cx,
            oy: it.y + 0.5 - cy,
            oz: it.z + 0.5 - cz,
            id: it.id,
          });
        }

        if (blocks.length > 0) {
          clusterBlockBudget -= blocks.length;
          const tipRate = Math.min(1.6, 0.55 + Math.max(0, cy - hy) * 0.04);
          newClusters.push({
            cx,
            cy,
            cz,
            vx: tx * 1.1,
            vy: -0.6,
            vz: tz * 1.1,
            // 繞 (tz, 0, -tx) 軸傾倒，讓頂端朝向爆破缺口 (tx, 0, tz)
            avx: tz * tipRate,
            avy: (Math.random() - 0.5) * 0.15,
            avz: -tx * tipRate,
            blocks,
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
    if (newClusters.length > 0) {
      this.worker.postMessage({ type: 'spawn_cluster', clusters: newClusters });
    }
  }

  public render(timeSec: number) {
    const dt = this.lastTime > 0 ? Math.min(0.1, timeSec - this.lastTime) : 0.016;
    this.lastTime = timeSec;
    this.updateMovementAndStreaming(dt);

    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp, cameraWorld } = this.getCameraBasis();

    const activeDebrisCount = Atomics.load(this.simHeader, 0);
    const clampedCount = Math.min(Math.max(activeDebrisCount, 0), MAX_DEBRIS);

    if (this.hudCoordEl && timeSec - this.lastHudUpdate > 0.1) {
      this.lastHudUpdate = timeSec;
      const tick = Atomics.load(this.simHeader, 1);
      const clusterCount = Atomics.load(this.simHeader, 2);
      const wasmStatus = this.wasmPhysics ? 'WASM:ON' : 'WASM:OFF';
      this.hudCoordEl.textContent = `${formatWorldPos(cameraWorld)} | Chunks: ${this.chunks.activeChunkCount}/${this.chunks.maxChunks} | Clusters: ${clusterCount} | Debris: ${clampedCount} | Tick: ${tick} | ${wasmStatus}`;
    }

    // 只上傳活躍碎塊區段，且不需要再於 CPU 計算 Global AABB
    if (clampedCount > 0) {
      device.queue.writeBuffer(
        this.debrisBuffer,
        0,
        this.debrisGpuData.buffer,
        this.debrisGpuData.byteOffset,
        clampedCount * DEBRIS_STRIDE_FLOATS * 4
      );
    }

    if (this.blastIntensity > 0) {
      this.blastIntensity = Math.max(0, this.blastIntensity - 0.06);
    }

    const u = this.uniformData;
    u[0] = canvas.width;
    u[1] = canvas.height;
    u[2] = timeSec;
    u[3] = clampedCount;
    u[4] = camPos[0]; u[5] = camPos[1]; u[6] = camPos[2]; u[7] = Z_NEAR;
    u[8] = camRight[0]; u[9] = camRight[1]; u[10] = camRight[2]; u[11] = Z_FAR;
    u[12] = camUp[0]; u[13] = camUp[1]; u[14] = camUp[2]; u[15] = FOV_TAN;
    u[16] = camFwd[0]; u[17] = camFwd[1]; u[18] = camFwd[2]; u[19] = 0;
    u[20] = WORLD_W; u[21] = WORLD_H; u[22] = WORLD_D; u[23] = 0;
    u[24] = this.blastPos[0];
    u[25] = this.blastPos[1];
    u[26] = this.blastPos[2];
    u[27] = this.blastIntensity;

    device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const depthTex = this.ensureDepthTexture(canvas.width, canvas.height);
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
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthLoadOp: 'clear',
        depthClearValue: 1.0,
        depthStoreOp: 'store',
      },
    });

    // Pass 1：渲染靜態體素與天空並寫入深度
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);

    // Pass 2：硬體 Instanced Cube 渲染旋轉碎塊與剛體群組（自動對齊深度緩衝）
    if (clampedCount > 0) {
      pass.setPipeline(this.debrisPipeline);
      pass.setBindGroup(0, this.debrisBindGroup);
      pass.draw(36, clampedCount);
    }

    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}