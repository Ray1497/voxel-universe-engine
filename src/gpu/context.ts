export interface GpuContext {
  canvas: HTMLCanvasElement;
  adapter: GPUAdapter;
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  resize: () => void;
}

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<GpuContext> {
  if (!navigator.gpu) {
    throw new Error('瀏覽器不支援 WebGPU，請使用最新版 Chrome / Edge。');
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new Error('找不到可用的 GPU Adapter。');
  }

  const device = await adapter.requestDevice();

  // 監聽 GPU 意外斷線（例如驅動程式崩潰或顯存爆掉）
  device.lost.then((info) => {
    console.error(`[WebGPU] Device lost (${info.reason}):`, info.message);
  });

  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('無法取得 WebGPU Canvas Context。');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(window.innerWidth * dpr));
    const height = Math.max(1, Math.floor(window.innerHeight * dpr));

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      context.configure({
        device,
        format,
        alphaMode: 'opaque',
      });
    }
  };

  // 初次設定尺寸並監聽視窗縮放
  resize();
  window.addEventListener('resize', resize);

  return { canvas, adapter, device, context, format, resize };
}