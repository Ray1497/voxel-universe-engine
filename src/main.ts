import { initWebGPU } from './gpu/context';
import { VoxelRenderer } from './gpu/voxel_renderer';

async function main() {
  const hud = document.getElementById('hud');
  const canvas = (document.getElementById('canvas') ?? document.querySelector('canvas')) as HTMLCanvasElement | null;

  if (!canvas) {
    if (hud) hud.textContent = '找不到 #canvas 元素';
    return;
  }

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
    canvas.style.width = `${window.innerWidth}px`;
    canvas.style.height = `${window.innerHeight}px`;
  };
  resize();
  window.addEventListener('resize', resize);

  try {
    const gpu = await initWebGPU(canvas);

    // 明確設定 WebGPU Canvas，解決 getCurrentTexture: canvas is not configured
    gpu.context.configure({
      device: gpu.device,
      format: gpu.format,
      alphaMode: 'opaque',
    });

    const renderer = new VoxelRenderer(gpu);
    const sabOk = typeof SharedArrayBuffer !== 'undefined';

    let frames = 0;
    let lastFpsTime = performance.now();
    let fps = 0;

    const infoLine = document.createElement('div');
    if (hud) {
      hud.prepend(infoLine);
    }

    const updateHud = () => {
      const adapterName = (gpu.adapter as any)?.info?.vendor || 'WebGPU';
      infoLine.innerHTML = [
        `[WebGPU + WGSL 零依賴光線追蹤微體素]`,
        `GPU: ${adapterName} | SAB: ${sabOk ? '✅' : '❌'}`,
        `體素: 256×128×256 (${renderer.voxelCount.toLocaleString()}) | FPS: ${fps}`,
        `操作: 拖曳旋轉視角 | 滾輪縮放 | 點擊炸毀`,
      ].join('<br>');
    };
    updateHud();

    const loop = (now: number) => {
      try {
        frames++;
        if (now - lastFpsTime >= 500) {
          fps = Math.round((frames * 1000) / (now - lastFpsTime));
          frames = 0;
          lastFpsTime = now;
          updateHud();
        }
        renderer.render(now * 0.001);
        requestAnimationFrame(loop);
      } catch (e) {
        if (hud) {
          hud.style.color = '#ff6b6b';
          hud.innerHTML += `<br>[渲染中斷] ${e instanceof Error ? e.message : String(e)}`;
        }
      }
    };

    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    if (hud) {
      hud.style.color = '#ff6b6b';
      hud.textContent = `初始化失敗：${err instanceof Error ? err.message : String(err)}`;
    }
  }
}

main();