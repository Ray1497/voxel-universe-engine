import { initWebGPU } from './gpu/context';
import { VoxelRenderer } from './gpu/voxel_renderer';
import { GRID_SIZE } from './gpu/buffers';

async function bootstrap() {
  const hud = document.getElementById('hud')!;
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;

  const sabOk = window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';

  try {
    const gpu = await initWebGPU(canvas);
    const info = gpu.adapter.info;
    const gpuName = info?.description || info?.vendor || 'Unknown GPU';
    const renderer = new VoxelRenderer(gpu);

    let frameCount = 0;
    let lastTime = performance.now();
    let fps = 0;

    function frame(now: number) {
      frameCount++;
      if (now - lastTime >= 500) {
        fps = Math.round((frameCount * 1000) / (now - lastTime));
        frameCount = 0;
        lastTime = now;

        hud.innerHTML = [
          `[WebGPU + WGSL 零依賴光線追蹤微體素]`,
          `GPU: ${gpuName} | SAB: ${sabOk ? '✅' : '❌'}`,
          `體素: ${GRID_SIZE}³ (${renderer.voxelCount.toLocaleString()}) | FPS: ${fps}`,
          `操作：拖曳旋轉視角 | 滾輪縮放`,
        ].join('<br>');
      }

      renderer.render(now * 0.001);
      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  } catch (err) {
    hud.style.color = '#ff6666';
    hud.textContent = `啟動失敗：${err instanceof Error ? err.message : String(err)}`;
    console.error(err);
  }
}

bootstrap();