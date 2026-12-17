import { useEffect, useRef } from 'react';

const RAMP = ' .,:;-=+*#%@';

interface AsciiBlackHoleProps {
  theme: 'dark' | 'light';
}

/**
 * Animated Navy Blue ASCII Black Hole backdrop.
 * Renders a tilted gravitational-lensing accretion disk, luminous photon ring,
 * pitch-black event horizon, and subtle drifting starfield on a throttled canvas (~26fps).
 */
export function AsciiBlackHole({ theme }: AsciiBlackHoleProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let lastDraw = 0;
    let cols = 0;
    let rows = 0;
    const cellW = 10;
    const cellH = 16;

    // Deterministic subtle background starfield hashes
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cols = Math.ceil(w / cellW);
      rows = Math.ceil(h / cellH);
    };

    resize();
    window.addEventListener('resize', resize);

    const drawFrame = (timeMs: number) => {
      const t = timeMs * 0.001;
      const w = window.innerWidth;
      const h = window.innerHeight;
      const isLight = theme === 'light';

      // Deep navy void backdrop
      const bgGrad = ctx.createRadialGradient(
        w * 0.56,
        h * 0.48,
        Math.min(w, h) * 0.05,
        w * 0.56,
        h * 0.48,
        Math.max(w, h) * 0.85
      );
      if (isLight) {
        bgGrad.addColorStop(0, '#eef3ff');
        bgGrad.addColorStop(1, '#f8fafc');
      } else {
        bgGrad.addColorStop(0, '#040b20');
        bgGrad.addColorStop(0.45, '#020614');
        bgGrad.addColorStop(1, '#01030a');
      }
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      ctx.font = '12px ui-monospace, "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textBaseline = 'top';

      const cx = cols * 0.56;
      const cy = rows * 0.48;
      const aspect = cellH / cellW; // ~1.6
      const scale = Math.min(cols, rows * aspect) * 0.44;
      const horizonR = 0.255;
      const tilt = -0.34;
      const cosT = Math.cos(tilt);
      const sinT = Math.sin(tilt);

      for (let y = 0; y < rows; y++) {
        const dyRaw = ((y - cy) * aspect) / scale;
        for (let x = 0; x < cols; x++) {
          const dxRaw = (x - cx) / scale;
          const r = Math.hypot(dxRaw, dyRaw);

          // Pitch-black event horizon core
          if (r < horizonR) continue;

          // Rotated coordinates for tilted accretion disk
          const rx = dxRaw * cosT - dyRaw * sinT;
          const ry = dxRaw * sinT + dyRaw * cosT;

          // 1. Relativistic photon ring hugging the event horizon
          const ringDist = Math.abs(r - (horizonR + 0.032));
          const photonRing = Math.exp(-(ringDist * ringDist) / 0.0014);

          // 2. Elliptical swirling accretion disk
          const diskY = ry * 3.1;
          const diskR = Math.hypot(rx, diskY);
          const angle = Math.atan2(diskY, rx);
          // Spiral density arms rotating smoothly with time
          const spiral =
            0.5 +
            0.5 *
              Math.sin(angle * 3.0 - diskR * 9.5 + t * 1.45) *
              Math.cos(angle * 2.0 + diskR * 5.0 - t * 0.9);
          const diskBand =
            Math.exp(-Math.pow((diskR - 0.56) / 0.27, 2)) *
            (0.45 + 0.55 * spiral) *
            Math.exp(-Math.pow(ry / 0.26, 2));

          // 3. Gravitational lensing halo arching over & under the shadow
          const haloDist = Math.abs(r - (horizonR + 0.14));
          const halo =
            Math.exp(-(haloDist * haloDist) / 0.011) *
            (0.42 + 0.35 * Math.sin(Math.atan2(dyRaw, dxRaw) * 2.0 - t * 0.8));

          // Doppler beaming: left/approaching side of disk is brighter
          const doppler = 0.78 + 0.35 * (-rx / (r + 0.25));

          // Combine luminance
          let intensity = (photonRing * 1.05 + diskBand * 0.95 + halo * 0.55) * doppler;

          // Subtle background ASCII starfield outside the disk
          if (intensity < 0.07) {
            const hsh = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
            const frac = hsh - Math.floor(hsh);
            if (frac > 0.992) {
              const twinkle = 0.25 + 0.2 * Math.sin(t * 1.8 + frac * 100.0);
              ctx.fillStyle = isLight
                ? `rgba(30, 58, 138, ${twinkle * 0.35})`
                : `rgba(147, 197, 253, ${twinkle})`;
              ctx.fillText(frac > 0.997 ? '+' : '·', x * cellW, y * cellH);
            }
            continue;
          }

          intensity = Math.min(1.0, Math.max(0.0, intensity));
          const chIdx = Math.min(RAMP.length - 1, Math.floor(intensity * (RAMP.length - 1)));
          const ch = RAMP[chIdx];
          if (ch === ' ') continue;

          // Navy blue -> royal cobalt -> luminous electric sapphire -> ice-blue photon highlight
          if (isLight) {
            const alpha = Math.min(0.28, intensity * 0.28);
            ctx.fillStyle = `rgba(29, 78, 216, ${alpha.toFixed(3)})`;
          } else if (intensity > 0.82) {
            ctx.fillStyle = `rgba(186, 230, 253, ${(0.58 * intensity).toFixed(3)})`;
          } else if (intensity > 0.55) {
            ctx.fillStyle = `rgba(96, 165, 250, ${(0.50 * intensity).toFixed(3)})`;
          } else if (intensity > 0.3) {
            ctx.fillStyle = `rgba(37, 99, 235, ${(0.45 * intensity).toFixed(3)})`;
          } else {
            ctx.fillStyle = `rgba(23, 56, 140, ${(0.42 * intensity).toFixed(3)})`;
          }

          ctx.fillText(ch, x * cellW, y * cellH);
        }
      }
    };

    if (reducedMotion) {
      drawFrame(0);
    } else {
      const loop = (now: number) => {
        if (now - lastDraw >= 38) {
          lastDraw = now;
          drawFrame(now);
        }
        rafId = requestAnimationFrame(loop);
      };
      rafId = requestAnimationFrame(loop);
    }

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 0,
        pointerEvents: 'none',
      }}
    />
  );
}
