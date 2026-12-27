import type { GpuContext } from './context';
import { createStorageBuffer, createUniformBuffer, generateVoxelIsland, GRID_SIZE } from './buffers';
import rayDdaWgsl from './shaders/ray_dda.wgsl?raw';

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
  private voxels: Uint32Array;
  private uniformData = new Float32Array(20); // 80 bytes (16-byte aligned)

  private yaw = 0.7;
  private pitch = 0.5;
  private dist = 54;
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

    this.voxels = generateVoxelIsland(GRID_SIZE);
    this.voxelCount = this.voxels.length;
    this.voxelBuffer = createStorageBuffer(device, this.voxels);
    this.uniformBuffer = createUniformBuffer(device, this.uniformData.byteLength);

    const shaderModule = device.createShaderModule({ code: rayDdaWgsl });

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
      ],
    });

    // 相機拖曳旋轉 + 點擊破壞體素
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
        // 沒拖曳 = 單純點擊，觸發射線炸毀體素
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
        this.dist = Math.max(12, Math.min(120, this.dist + e.deltaY * 0.05));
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

  // CPU 端 3D DDA 射線檢測：回傳擊中的體素整數座標
  private raycastVoxel(ro: number[], rd: number[], maxSteps = 128): [number, number, number] | null {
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

  // 點擊螢幕炸出球形坑洞並即時寫回 GPU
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

    const hit = this.raycastVoxel(camPos, rd);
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
            if (this.voxels[idx] !== 0) {
              this.voxels[idx] = 0;
              changed = true;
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

  public render(timeSec: number) {
    const { device, context, canvas } = this.gpu;
    const { camPos, camFwd, camRight, camUp } = this.getCameraBasis();

    const u = this.uniformData;
    u[0] = canvas.width;
    u[1] = canvas.height;
    u[2] = timeSec;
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