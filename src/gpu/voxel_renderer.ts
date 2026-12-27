import type { GpuContext } from './context';
import { createStorageBuffer, createUniformBuffer, generateVoxelIsland, GRID_SIZE } from './buffers';
import rayDdaWgsl from './shaders/ray_dda.wgsl?raw';

const MAX_DEBRIS = 64;

interface DebrisParticle {
  x: number; y: number; z: number;
  vx: number; vy: number; vz: number;
  size: number;
  id: number;
  life: number;
}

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
  private voxelBuffer: GPUBuffer;
  private debrisBuffer: GPUBuffer;
  private voxels: Uint32Array;
  private debrisPool: DebrisParticle[] = [];
  private debrisGpuData = new Float32Array(MAX_DEBRIS * 8); // 每個 Debris 佔 2 個 vec4f (8 floats)
  private uniformData = new Float32Array(20);

  private yaw = 0.7;
  private pitch = 0.5;
  private dist = 105;
  private dragging = false;
  private moved = false;
  private lastX = 0;
  private lastY = 0;
  private downX = 0;
  private downY = 0;
  private lastTime = 0;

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

    this.voxels = generateVoxelIsland(GRID_SIZE);
    this.voxelCount = this.voxels.length;
    this.voxelBuffer = createStorageBuffer(device, this.voxels);
    this.uniformBuffer = createUniformBuffer(device, this.uniformData.byteLength);

    this.debrisBuffer = device.createBuffer({
      size: this.debrisGpuData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const shaderModule = device.createShaderModule({ code: rayDdaWgsl });

    // 1. 檢查 WGSL 著色器編譯錯誤並直接印在手機螢幕上
    shaderModule.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === 'error') {
          showError(`第 ${m.lineNum} 行: ${m.message}`);
        }
      }
    });

    // 2. 攔截 BindGroup / Pipeline 驗證錯誤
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
        { binding: 1, resource: { buffer: this.voxelBuffer } },
        { binding: 2, resource: { buffer: this.debrisBuffer } },
      ],
    });
    device.popErrorScope().then((err) => {
      if (err) showError(err.message);
    });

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
        this.blastAtScreenPos(e.clientX, e.clientY, 2.6);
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
        this.dist = Math.max(20, Math.min(220, this.dist + e.deltaY * 0.1));
      },
      { passive: true }
    );
  }

  private getCameraBasis() {
    const target = [GRID_SIZE * 0.5, GRID_SIZE * 0.32, GRID_SIZE * 0.5];
    const camPos = [
      target[0] + Math.cos(this.pitch) * Math.sin(this.yaw) * this.dist,
      target[1] + Math.sin(this.pitch) * this.dist,
      target[2] + Math.cos(this.pitch) * Math.cos(this.yaw) * this.dist,
    ];
    const camFwd = norm(sub(target, camPos));
    const camRight = norm(cross(camFwd, [0, 1, 0]));
    const camUp = cross(camRight, camFwd);
    return { camPos, camFwd, camRight, camUp };
  }

  private getVoxel(x: number, y: number, z: number): number {
    if (x < 0 || y < 0 || z < 0 || x >= GRID_SIZE || y >= GRID_SIZE || z >= GRID_SIZE) return 0;
    return this.voxels[x + y * GRID_SIZE + z * GRID_SIZE * GRID_SIZE];
  }

  private raycastVoxel(ro: number[], rd: number[], maxSteps = 256): [number, number, number] | null {
    const invD = rd.map((c) => 1 / (Math.abs(c) < 1e-6 ? 1e-6 : c));
    let tmin = -Infinity;
    let tmax = Infinity;
    for (let i = 0; i < 3; i++) {
      const t0 = (0 - ro[i]) * invD[i];
      const t1 = (GRID_SIZE - ro[i]) * invD[i];
      tmin = Math.max(tmin, Math.min(t0, t1));
      tmax = Math.min(tmax, Math.max(t0, t1));
    }
    if (tmax < Math.max(tmin, 0)) return null;

    const tStart = Math.max(tmin, 0) + 0.0001;
    const sp = [ro[0] + rd[0] * tStart, ro[1] + rd[1] * tStart, ro[2] + rd[2] * tStart];

    let mx = Math.floor(Math.max(0, Math.min(GRID_SIZE - 0.001, sp[0])));
    let my = Math.floor(Math.max(0, Math.min(GRID_SIZE - 0.001, sp[1])));
    let mz = Math.floor(Math.max(0, Math.min(GRID_SIZE - 0.001, sp[2])));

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
      if (mx < 0 || my < 0 || mz < 0 || mx >= GRID_SIZE || my >= GRID_SIZE || mz >= GRID_SIZE) break;
      if (this.getVoxel(mx, my, mz) !== 0) return [mx, my, mz];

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

    const hit = this.raycastVoxel(camPos, rd, 256);
    if (!hit) return;

    const [hx, hy, hz] = hit;
    const rCeil = Math.ceil(radius);
    const rSq = radius * radius;
    let changed = false;

    for (let z = Math.max(0, hz - rCeil); z <= Math.min(GRID_SIZE - 1, hz + rCeil); z++) {
      for (let y = Math.max(0, hy - rCeil); y <= Math.min(GRID_SIZE - 1, hy + rCeil); y++) {
        for (let x = Math.max(0, hx - rCeil); x <= Math.min(GRID_SIZE - 1, hx + rCeil); x++) {
          const dx = x - hx, dy = y - hy, dz = z - hz;
          if (dx * dx + dy * dy + dz * dz <= rSq) {
            const idx = x + y * GRID_SIZE + z * GRID_SIZE * GRID_SIZE;
            const matId = this.voxels[idx];
            if (matId !== 0) {
              this.voxels[idx] = 0;
              changed = true;

              if (this.debrisPool.length < MAX_DEBRIS && Math.random() < 0.7) {
                const len = Math.hypot(dx, dy, dz) || 1;
                this.debrisPool.push({
                  x: x + 0.5,
                  y: y + 0.5,
                  z: z + 0.5,
                  vx: (dx / len) * (4 + Math.random() * 6) + (Math.random() - 0.5) * 3,
                  vy: Math.max(2, (dy / len) * 6 + 6 + Math.random() * 5),
                  vz: (dz / len) * (4 + Math.random() * 6) + (Math.random() - 0.5) * 3,
                  size: 0.25 + Math.random() * 0.2,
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
      this.gpu.device.queue.writeBuffer(
        this.voxelBuffer,
        0,
        this.voxels.buffer,
        this.voxels.byteOffset,
        this.voxels.byteLength
      );
    }
  }

  private updatePhysics(dt: number) {
    const gravity = -28.0;
    const active: DebrisParticle[] = [];

    for (const p of this.debrisPool) {
      p.life -= dt;
      if (p.life <= 0) continue;

      p.vy += gravity * dt;

      const nextY = p.y + p.vy * dt;
      if (this.getVoxel(Math.floor(p.x), Math.floor(nextY - p.size), Math.floor(p.z)) !== 0) {
        p.vy = -p.vy * 0.45;
        p.vx *= 0.78;
        p.vz *= 0.78;
      } else {
        p.y = nextY;
      }

      const nextX = p.x + p.vx * dt;
      if (this.getVoxel(Math.floor(nextX), Math.floor(p.y), Math.floor(p.z)) !== 0) {
        p.vx = -p.vx * 0.5;
      } else {
        p.x = nextX;
      }

      const nextZ = p.z + p.vz * dt;
      if (this.getVoxel(Math.floor(p.x), Math.floor(p.y), Math.floor(nextZ)) !== 0) {
        p.vz = -p.vz * 0.5;
      } else {
        p.z = nextZ;
      }

      active.push(p);
    }

    this.debrisPool = active;

    const d = this.debrisGpuData;
    for (let i = 0; i < MAX_DEBRIS; i++) {
      const base = i * 8;
      if (i < active.length) {
        const p = active[i];
        const fade = Math.min(1, p.life);
        d[base + 0] = p.x;
        d[base + 1] = p.y;
        d[base + 2] = p.z;
        d[base + 3] = p.size * fade;
        d[base + 4] = p.id;
        d[base + 5] = 1.0;
      } else {
        d[base + 5] = 0.0;
      }
    }

    this.gpu.device.queue.writeBuffer(this.debrisBuffer, 0, d);
  }

  public render(timeSec: number) {
    const dt = this.lastTime === 0 ? 0.016 : Math.min(0.05, timeSec - this.lastTime);
    this.lastTime = timeSec;
    this.updatePhysics(dt);

    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp } = this.getCameraBasis();

    const u = this.uniformData;
    u[0] = canvas.width;
    u[1] = canvas.height;
    u[2] = timeSec;
    u[3] = this.debrisPool.length;
    u[4] = camPos[0]; u[5] = camPos[1]; u[6] = camPos[2];
    u[8] = camRight[0]; u[9] = camRight[1]; u[10] = camRight[2];
    u[12] = camUp[0]; u[13] = camUp[1]; u[14] = camUp[2];
    u[16] = camFwd[0]; u[17] = camFwd[1]; u[18] = camFwd[2];
    u[19] = GRID_SIZE;

    device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.05, g: 0.07, b: 0.12, a: 1.0 },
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