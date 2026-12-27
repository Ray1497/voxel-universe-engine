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

  private islandOrigin: WorldPos = createWorldPos(0, 0, 0, 1000n, 0n, -500n);
  private hudCoordEl: HTMLElement | null = null;
  private lastHudUpdate = 0;

  // 對應 WGSL Uniforms: 28 floats (112 bytes)
  private uniformData = new Float32Array(28);
  private blastPos: [number, number, number] = [0, 0, 0];
  private blastIntensity = 0;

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

    // 1. 建立兩層式稀疏體素管理器並產生多島嶼群島
    this.chunks = new ChunkManager(64);
    this.chunks.generateArchipelago();
    this.voxelCount = WORLD_W * WORLD_H * WORLD_D;

    // 2. 初始化 SharedArrayBuffer 與物理 Worker（傳入真實的 macroGrid + chunkPool）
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

    // 5. 相機控制與點擊破壞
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
  }

  private getCameraBasis() {
    const target = [WORLD_W * 0.5, 22, WORLD_D * 0.5];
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

    if (changed) {
      // 同步更新給物理 Worker 用的 SharedArrayBuffer
      this.macroGridShared.set(this.chunks.macroGrid);
      this.chunkPoolShared.set(this.chunks.chunkPool);

      // 同步更新給 WebGPU 渲染用的 Buffer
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

    if (newParticles.length > 0) {
      this.worker.postMessage({ type: 'spawn', particles: newParticles });
    }
  }

  public render(timeSec: number) {
    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp, cameraWorld } = this.getCameraBasis();

    if (this.hudCoordEl && timeSec - this.lastHudUpdate > 0.1) {
      this.lastHudUpdate = timeSec;
      const tick = Atomics.load(this.simHeader, 1);
      this.hudCoordEl.textContent = `${formatWorldPos(cameraWorld)} | Chunks: ${this.chunks.activeChunkCount}/${this.chunks.maxChunks} | Tick: ${tick}`;
    }

    const activeDebrisCount = Atomics.load(this.simHeader, 0);
    device.queue.writeBuffer(
      this.debrisBuffer,
      0,
      this.debrisGpuData.buffer,
      this.debrisGpuData.byteOffset,
      this.debrisGpuData.byteLength
    );

    // 每幀衰減爆炸火光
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