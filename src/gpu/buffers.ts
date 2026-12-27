export const GRID_SIZE = 32;

export function generateVoxelIsland(size = GRID_SIZE): Uint32Array {
  const data = new Uint32Array(size * size * size);
  const set = (x: number, y: number, z: number, v: number) => {
    if (x >= 0 && y >= 0 && z >= 0 && x < size && y < size && z < size) {
      data[x + y * size + z * size * size] = v;
    }
  };

  const half = size * 0.5;
  for (let x = 0; x < size; x++) {
    for (let z = 0; z < size; z++) {
      const dx = (x - half) / half;
      const dz = (z - half) / half;
      const dist = Math.hypot(dx, dz);
      let h = Math.floor(
        10 + Math.sin(x * 0.35) * 3.5 + Math.cos(z * 0.35) * 3.5 - dist * 4.5
      );
      h = Math.max(2, Math.min(22, h));

      for (let y = 0; y <= h; y++) {
        if (y === h && h >= 8) set(x, y, z, 1); // 草地
        else if (y > h - 3) set(x, y, z, 2);    // 泥土
        else set(x, y, z, 3);                   // 岩石
      }
      for (let y = h + 1; y <= 7; y++) {
        set(x, y, z, 4);                        // 水
      }
    }
  }

  // 種兩棵體素樹
  const trees: [number, number][] = [[12, 14], [21, 18]];
  for (const [tx, tz] of trees) {
    let ty = size - 1;
    while (ty > 0 && data[tx + ty * size + tz * size * size] === 0) ty--;
    if (ty >= 8) {
      for (let i = 1; i <= 5; i++) set(tx, ty + i, tz, 5);
      for (let lx = -2; lx <= 2; lx++) {
        for (let ly = 0; ly <= 2; ly++) {
          for (let lz = -2; lz <= 2; lz++) {
            if (Math.abs(lx) + Math.abs(ly) + Math.abs(lz) <= 3) {
              set(tx + lx, ty + 5 + ly, tz + lz, 6);
            }
          }
        }
      }
    }
  }
  return data;
}

export function createStorageBuffer(device: GPUDevice, data: Uint32Array): GPUBuffer {
  const buffer = device.createBuffer({
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}

export function createUniformBuffer(device: GPUDevice, byteSize: number): GPUBuffer {
  return device.createBuffer({
    size: byteSize,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}