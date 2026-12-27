import { initWebGPU } from './gpu/context';
import { VoxelRenderer } from './gpu/voxel_renderer';

async function main() {
  const hud = document.getElementById('hud');
  const canvas = (document.getElementById('canvas') ?? document.querySelector('canvas')) as HTMLCanvasElement | null;

  if (!canvas) {
    if (hud) hud.textContent = '找不到 #canvas 元素';
    return;
  }

  // 動態解析度縮放 (Dynamic Resolution Scaling) 設定
  let resScale = 1.0;
  const MIN_SCALE = 0.55;
  const MAX_SCALE = 1.0;

  const resize = () => {
    const baseDpr = Math.min(window.devicePixelRatio || 1, 2);
    const effectiveDpr = baseDpr * resScale;
    canvas.width = Math.max(1, Math.floor(window.innerWidth * effectiveDpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * effectiveDpr));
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
    let stableHighCount = 0;

    const infoLine = document.createElement('div');
    if (hud) {
      hud.prepend(infoLine);
    }

    const updateHud = () => {
      const adapterName = (gpu.adapter as any)?.info?.vendor || 'WebGPU';
      const pct = Math.round(resScale * 100);
      infoLine.innerHTML = [
        `[WebGPU + WGSL 零依賴光線追蹤微體素]`,
        `GPU: ${adapterName} | SAB: ${sabOk ? '✅' : '❌'} | RES: ${pct}%`,
        `體素: 256×128×256 (${renderer.voxelCount.toLocaleString()}) | FPS: ${fps}`,
        `操作: 拖曳旋轉視角 | 滾輪縮放 | 點擊炸毀`,
      ].join('<br>');
    };
    updateHud();

    const loop = (now: number) => {
      try {
        frames++;
        if (now - lastFpsTime >= 600) {
          fps = Math.round((frames * 1000) / (now - lastFpsTime));
          frames = 0;
          lastFpsTime = now;

          // 自動調整內部解析度倍率：低於 24 FPS 降解析度保流暢，穩定高於 45 FPS 再拉回
          if (fps > 0 && fps < 24 && resScale > MIN_SCALE) {
            resScale = Math.max(MIN_SCALE, Math.round((resScale - 0.1) * 100) / 100);
            stableHighCount = 0;
            resize();
          } else if (fps >= 45 && resScale < MAX_SCALE) {
            stableHighCount++;
            if (stableHighCount >= 2) {
              resScale = Math.min(MAX_SCALE, Math.round((resScale + 0.05) * 100) / 100);
              stableHighCount = 0;
              resize();
            }
          } else {
            stableHighCount = 0;
          }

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