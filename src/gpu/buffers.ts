export const GRID_SIZE = 64;

export function generateVoxelIsland(size = GRID_SIZE): Uint32Array {
  const data = new Uint32Array(size * size * size);
  const set = (x: number, y: number, z: number, v: number) => {
    if (x >= 0 && y >= 0 && z >= 0 && x < size && y < size && z < size) {
      data[x + y * size + z * size * size] = v;
    }
  };

  const half = size * 0.5;
  const waterLevel = 14;

  for (let x = 0; x < size; x++) {
    for (let z = 0; z < size; z++) {
      const dx = (x - half) / half;
      const dz = (z - half) / half;
      const dist = Math.hypot(dx, dz);

      // 雙層正弦波疊加，做出更豐富的山峰與谷地
      const ridge =
        Math.sin(x * 0.18) * 6.0 +
        Math.cos(z * 0.18) * 6.0 +
        Math.sin((x + z) * 0.25) * 3.0;

      let h = Math.floor(22 + ridge - dist * 14.0);
      h = Math.max(2, Math.min(size - 16, h));

      for (let y = 0; y <= h; y++) {
        if (y === h && h >= waterLevel + 2) set(x, y, z, 1); // 草地
        else if (y > h - 4) set(x, y, z, 2);                 // 泥土 / 沙岸
        else set(x, y, z, 3);                                // 岩石
      }
      for (let y = h + 1; y <= waterLevel; y++) {
        set(x, y, z, 4);                                     // 水
      }
    }
  }

  // 在島嶼高處多生成幾棵樹
  const trees: [number, number][] = [
    [22, 24],
    [38, 20],
    [30, 34],
    [42, 38],
    [18, 40],
  ];

  for (const [tx, tz] of trees) {
    let ty = size - 1;
    while (ty > 0 && data[tx + ty * size + tz * size * size] === 0) ty--;
    if (ty >= waterLevel + 2 && ty < size - 12) {
      const trunkH = 5 + ((tx + tz) % 3);
      for (let i = 1; i <= trunkH; i++) set(tx, ty + i, tz, 5);
      for (let lx = -2; lx <= 2; lx++) {
        for (let ly = 0; ly <= 3; ly++) {
          for (let lz = -2; lz <= 2; lz++) {
            if (Math.abs(lx) + Math.abs(ly) + Math.abs(lz) <= 4) {
              set(tx + lx, ty + trunkH + ly, tz + lz, 6);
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