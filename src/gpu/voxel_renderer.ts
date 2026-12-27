import type { GpuContext } from './context';
import { createStorageBuffer, createUniformBuffer } from './buffers';
import {
  CHUNK_SIZE,
  ChunkManager,
  WORLD_CHUNKS_X,
  WORLD_CHUNKS_Y,
  WORLD_CHUNKS_Z,
} from '../world/chunk_manager';
import { createSharedSimBuffers, MAX_DEBRIS } from '../sim/shared_state';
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
};

type CollapseItem = {
  x: number;
  y: number;
  z: number;
  id: number;
  delay: number;
  originX: number;
  originZ: number;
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

  // 延遲連鎖崩塌佇列
  private collapseQueue: CollapseItem[] = [];

  // 128-bit 星區原點與串流中心 (單位: Chunk = 32 格)
  private originCX = 0;
  private originCZ = 0;
  private islandOrigin: WorldPos = createWorldPos(0, 0, 0, 1000n, 0n, -500n);
  private hudCoordEl: HTMLElement | null = null;
  private lastHudUpdate = 0;

  // 對應 WGSL Uniforms: 28 floats (112 bytes)
  private uniformData = new Float32Array(28);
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

    // 1. 建立兩層式稀疏體素管理器，啟用無限世界串流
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

    // 3. 上傳 macroGrid 與 chunkPool 到 WebGPU Storage Buffer
    this.macroBuffer = createStorageBuffer(device, this.chunks.macroGrid);
    this.chunkPoolBuffer = createStorageBuffer(device, this.chunks.chunkPool);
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

  private syncWorldBuffers() {
    this.macroGridShared.set(this.chunks.macroGrid);
    this.chunkPoolShared.set(this.chunks.chunkPool);
    this.gpu.device.queue.writeBuffer(
      this.macroBuffer,
      0,
      this.chunks.macroGrid.buffer,
      this.chunks.macroGrid.byteOffset,
      this.chunks.macroGrid.byteLength
    );
    this.gpu.device.queue.writeBuffer(
      this.chunkPoolBuffer,
      0,
      this.chunks.chunkPool.buffer,
      this.chunks.chunkPool.byteOffset,
      this.chunks.chunkPool.byteLength
    );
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

      // 星區平移時清空舊崩塌佇列避免座標錯位
      this.collapseQueue.length = 0;

      if (this.chunks.streamAround(this.originCX, this.originCZ)) {
        this.syncWorldBuffers();
      }
    }
  }

  private processCollapseQueue(dt: number) {
    if (this.collapseQueue.length === 0) return;

    let queueChanged = false;
    const spawned = [];
    const maxPerFrame = 32; // 每 frame 最多崩落 32 顆，避免一次噴光撞到 MAX_DEBRIS

    for (let i = this.collapseQueue.length - 1; i >= 0; i--) {
      const item = this.collapseQueue[i];
      item.delay -= dt;
      if (item.delay <= 0 && spawned.length < maxPerFrame) {
        this.collapseQueue.splice(i, 1);
        if (this.chunks.getVoxel(item.x, item.y, item.z) !== 0) {
          this.chunks.setVoxel(item.x, item.y, item.z, 0);
          queueChanged = true;

          // 給一點往爆炸缺口側微傾的水平初速度，讓倒塌更有方向感
          const dx = item.originX - item.x;
          const dz = item.originZ - item.z;
          const dLen = Math.hypot(dx, dz) || 1;

          spawned.push({
            x: item.x + 0.5,
            y: item.y + 0.5,
            z: item.z + 0.5,
            vx: (dx / dLen) * 1.2 + (Math.random() - 0.5) * 1.0,
            vy: -0.8 + Math.random() * 0.6,
            vz: (dz / dLen) * 1.2 + (Math.random() - 0.5) * 1.0,
            size: 0.9,
            id: item.id,
            life: 4.5 + Math.random() * 1.5,
          });
        }
      }
    }

    if (queueChanged) {
      this.syncWorldBuffers();
    }
    if (spawned.length > 0) {
      this.worker.postMessage({ type: 'spawn', particles: spawned });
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
    const newParticles = [];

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
                  size: 0.4 + Math.random() * 0.3,
                  id: matId,
                  life: 2.5 + Math.random() * 2.0,
                });
              }
            }
          }
        }
      }
    }

    // 呼叫 Rust/WASM FEA 結構應力分析：將失去支撐的方塊放入延遲崩塌佇列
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

      // maxCantilever = 5：超過 5 格未受支撐就會應力斷裂並連鎖崩塌
      const collapsed = this.wasmPhysics.analyze_collapse(localVoxels, w, h, d, 5);
      for (let i = 0; i < collapsed.length; i += 3) {
        const wx = minX + collapsed[i];
        const wy = minY + collapsed[i + 1];
        const wz = minZ + collapsed[i + 2];
        const matId = this.chunks.getVoxel(wx, wy, wz);
        if (matId !== 0) {
          // 依距離爆炸點與高度計算延遲，做出應力波從地基往上裂開的感覺
          const dist = Math.hypot(wx - hx, wy - hy, wz - hz);
          this.collapseQueue.push({
            x: wx,
            y: wy,
            z: wz,
            id: matId,
            delay: dist * 0.025 + Math.max(0, wy - hy) * 0.015,
            originX: hx,
            originZ: hz,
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
    this.processCollapseQueue(dt);

    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp, cameraWorld } = this.getCameraBasis();

    if (this.hudCoordEl && timeSec - this.lastHudUpdate > 0.1) {
      this.lastHudUpdate = timeSec;
      const tick = Atomics.load(this.simHeader, 1);
      const wasmStatus = this.wasmPhysics ? 'WASM:ON' : 'WASM:OFF';
      const qLen = this.collapseQueue.length;
      const qInfo = qLen > 0 ? ` | CollapseQ: ${qLen}` : '';
      this.hudCoordEl.textContent = `${formatWorldPos(cameraWorld)} | Chunks: ${this.chunks.activeChunkCount}/${this.chunks.maxChunks} | Tick: ${tick} | ${wasmStatus}${qInfo}`;
    }

    const activeDebrisCount = Atomics.load(this.simHeader, 0);
    device.queue.writeBuffer(
      this.debrisBuffer,
      0,
      this.debrisGpuData.buffer,
      this.debrisGpuData.byteOffset,
      this.debrisGpuData.byteLength
    );

    if (this.blastIntensity > 0) {
      this.blastIntensity = Math.max(0, this.blastIntensity - 0.06);
    }

    const u = this.uniformData;
    u[0] = canvas.width;
    u[1] = canvas.height;
    u[2] = timeSec;
    u[3] = activeDebrisCount;
    u[4] = camPos[0]; u[5] = camPos[1]; u[6] = camPos[2];
    u[8] = camRight[0]; u[9] = camRight[1]; u[10] = camRight[2];
    u[12] = camUp[0]; u[13] = camUp[1]; u[14] = camUp[2];
    u[16] = camFwd[0]; u[17] = camFwd[1]; u[18] = camFwd[2];
    u[20] = WORLD_W; u[21] = WORLD_H; u[22] = WORLD_D;
    u[24] = this.blastPos[0];
    u[25] = this.blastPos[1];
    u[26] = this.blastPos[2];
    u[27] = this.blastIntensity;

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