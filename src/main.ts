import { initWebGPU } from './gpu/context';

async function bootstrap() {
  const hud = document.getElementById('hud')!;
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;

  const sabOk = window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';

  try {
    const gpu = await initWebGPU(canvas);
    // 把原本這兩行：
    // const info = await gpu.adapter.requestAdapterInfo?.().catch(() => null);
    // const gpuName = info?.description || info?.vendor || 'Unknown GPU';

    // 改成這樣：
    const info = gpu.adapter.info;
    const gpuName = info?.description || info?.vendor || 'Unknown GPU';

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
          `[WebGPU Engine - Day 1 冒煙測試]`,
          `GPU: ${gpuName}`,
          `SharedArrayBuffer: ${sabOk ? '✅ 已解鎖 (COOP/COEP OK)' : '❌ 未啟用'}`,
          `解析度: ${canvas.width} x ${canvas.height} | FPS: ${fps}`,
        ].join('<br>');
      }

      // 用呼吸燈色確認 WebGPU RenderPass 每一幀都在正常執行
      const t = now * 0.001;
      const r = 0.05 + 0.03 * Math.sin(t);
      const g = 0.08 + 0.04 * Math.sin(t + 2.0);
      const b = 0.14 + 0.05 * Math.sin(t + 4.0);

      const encoder = gpu.device.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: gpu.context.getCurrentTexture().createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r, g, b, a: 1.0 },
          },
        ],
      });
      pass.end();
      gpu.device.queue.submit([encoder.finish()]);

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