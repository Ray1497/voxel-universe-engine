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
  private uniformData = new Float32Array(20); // 80 bytes (16-byte aligned)

  private yaw = 0.7;
  private pitch = 0.5;
  private dist = 54;
  private dragging = false;
  private lastX = 0;
  private lastY = 0;

  public readonly voxelCount: number;

  constructor(gpu: GpuContext) {
    this.gpu = gpu;
    const { device, format, canvas } = gpu;

    const voxels = generateVoxelIsland(GRID_SIZE);
    this.voxelCount = voxels.length;
    const voxelBuffer = createStorageBuffer(device, voxels);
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
        { binding: 1, resource: { buffer: voxelBuffer } },
      ],
    });

    // 相機拖曳與縮放控制
    canvas.style.cursor = 'grab';
    canvas.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.style.cursor = 'grabbing';
    });
    window.addEventListener('pointerup', () => {
      this.dragging = false;
      canvas.style.cursor = 'grab';
    });
    window.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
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

  public render(timeSec: number) {
    const { device, context, canvas } = this.gpu;

    const target = [GRID_SIZE * 0.5, GRID_SIZE * 0.32, GRID_SIZE * 0.5];
    const camPos = [
      target[0] + Math.cos(this.pitch) * Math.sin(this.yaw) * this.dist,
      target[1] + Math.sin(this.pitch) * this.dist,
      target[2] + Math.cos(this.pitch) * Math.cos(this.yaw) * this.dist,
    ];
    const camFwd = norm(sub(target, camPos));
    const camRight = norm(cross(camFwd, [0, 1, 0]));
    const camUp = cross(camRight, camFwd);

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