export const MAX_DEBRIS = 1024;

// 每個碎片在 GPU / SharedArrayBuffer 佔用 12 個 float32 (48 bytes = 3 x vec4f):
// [0..2]:  x, y, z         | [3]:     size * fade (half-extent 半徑)
// [4..7]:  qx, qy, qz, qw  |          單位四元數 (0,0,0,1 為無旋轉)
// [8]:     matId           | [9]:     active (1.0 / 0.0) | [10..11]: padding
export const DEBRIS_STRIDE_FLOATS = 12;
export const DEBRIS_BYTE_LENGTH = MAX_DEBRIS * DEBRIS_STRIDE_FLOATS * 4;

// 鎖與狀態旗標 (Int32Array): [0] = activeCount, [1] = tickCounter
export const HEADER_INTS = 4;
export const HEADER_BYTE_LENGTH = HEADER_INTS * 4;

export interface SharedSimBuffers {
  /** 共享給 Worker 進行碰撞檢測與渲染同步的體素陣列 */
  voxelSab: SharedArrayBuffer;
  /** 共享給 GPU 上傳用的碎片輸出緩衝 */
  debrisSab: SharedArrayBuffer;
  /** 狀態計數器 (activeCount, tick) */
  headerSab: SharedArrayBuffer;
}

export function createSharedSimBuffers(voxelCount: number): SharedSimBuffers {
  if (typeof SharedArrayBuffer === 'undefined') {
    throw new Error('環境未啟用 SharedArrayBuffer，請確認 coi-serviceworker.js 是否正常載入');
  }
  return {
    voxelSab: new SharedArrayBuffer(voxelCount * 4),
    debrisSab: new SharedArrayBuffer(DEBRIS_BYTE_LENGTH),
    headerSab: new SharedArrayBuffer(HEADER_BYTE_LENGTH),
  };
}