/**
 * Halftone robot head. A flat outline is inflated into a surface (Poisson equation), then every
 * dot casts a ray at it and takes its size from the light, so shading follows when the head turns.
 */
import { GAZES, SHAPES, type BotLook } from './bot';
import { cssVar, theme } from './theme';

export type Mood = 'idle' | 'busy' | 'happy' | 'sad';
type Vec = [number, number, number];
type Height = (x: number, y: number) => number;

const LIGHT: Vec = [-0.46, -0.62, 0.64]; // from the upper left
const N = 96;
const C = 64 / N;
const heights = new Map<string, Height>();

function inflate(path: string): Height {
  const cached = heights.get(path);
  if (cached) return cached;
  const g = document.createElement('canvas').getContext('2d')!;
  const outline = new Path2D(path);
  const cells: number[] = [];
  const u = new Float32Array(N * N);
  for (let y = 1; y < N - 1; y++)
    for (let x = 1; x < N - 1; x++) if (g.isPointInPath(outline, (x + 0.5) * C, (y + 0.5) * C)) cells.push(y * N + x);
  for (let k = 0; k < 160; k++)
    for (const i of cells) u[i]! += 1.9 * ((u[i - 1]! + u[i + 1]! + u[i - N]! + u[i + N]! + C * C) / 4 - u[i]!);
  const at: Height = (px, py) => {
    const x = (px + 32) / C - 0.5;
    const y = (py + 32) / C - 0.5;
    const i = Math.floor(x);
    const j = Math.floor(y);
    if (i < 0 || j < 0 || i > N - 2 || j > N - 2) return 0;
    const a = x - i;
    const b = y - j;
    const o = j * N + i;
    return 4 * ((u[o]! * (1 - a) + u[o + 1]! * a) * (1 - b) + (u[o + N]! * (1 - a) + u[o + N + 1]! * a) * b);
  };
  heights.set(path, at);
  return at;
}

export interface DotBot {
  draw(): void;
  /** -1..1 on both axes */
  look(x: number, y: number): void;
  mood(m: Mood): void;
  /** Swap to another head with a spin. */
  change(next: BotLook): void;
  blink(): void;
  stop(): void;
}

export function dotBot(canvas: HTMLCanvasElement, initial: BotLook, initialMood: Mood = 'idle'): DotBot {
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const g = canvas.getContext('2d');
  let bot = initial;
  let next: BotLook | null = null;
  let mood = initialMood;
  let [yaw, pitch, toYaw, toPitch, spin, lid, raf] = [0, 0, 0, 0, 0, 1, 0];

  function draw() {
    const W = canvas.clientWidth;
    if (!W || !g) return;
    const dpr = Math.max(2, devicePixelRatio || 1); // supersample: small dots turn into blocks at 1x
    const px = Math.round(W * dpr);
    if (canvas.width !== px) canvas.width = canvas.height = px;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, W);

    const dark = theme.value === 'dark';
    const { path, eyes } = SHAPES[bot.shape]!;
    const gaze = GAZES[bot.gaze]!;
    const h = inflate(path);
    const k = W / 70;
    const step = Math.max(2.5, W / 52);
    const n = Math.floor(W / step);
    const off = (W - (n - 1) * step) / 2;
    const a = yaw + spin;
    const t = (gaze.tilt * Math.PI) / 180;
    const [cy, sy, cp, sp, ct, st] = [Math.cos(a), Math.sin(a), Math.cos(pitch), Math.sin(pitch), Math.cos(t), Math.sin(t)];
    const toObj = (x: number, y: number, z: number): Vec => {
      const y1 = y * cp - z * sp;
      const z1 = y * sp + z * cp;
      const x2 = x * cy - z1 * sy;
      return [x2 * ct + y1 * st, -x2 * st + y1 * ct, x * sy + z1 * cy];
    };
    const toView = (x: number, y: number, z: number): Vec => {
      const x1 = x * ct - y * st;
      const y1 = x * st + y * ct;
      const z2 = -x1 * sy + z * cy;
      return [x1 * cy + z * sy, y1 * cp + z2 * sp, -y1 * sp + z2 * cp];
    };
    const normal = ([x, y, z]: Vec): Vec => {
      const e = 0.7;
      const v = toView(h(x - e, y) - h(x + e, y), h(x, y - e) - h(x, y + e), 4 * e * z);
      const m = Math.hypot(...v) || 1;
      return [v[0] / m, v[1] / m, v[2] / m];
    };
    const inside = ([x, y, z]: Vec) => {
      const top = h(x, y);
      return top > 0.05 && top > z * z;
    };

    g.fillStyle = cssVar('--fg');
    g.beginPath();
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const cx = off + i * step;
        const cyy = off + j * step;
        const x = (cx - W / 2) / k;
        const y = (cyy - W / 2) / k;
        if (x * x + y * y > 1250) continue;
        let z = 32;
        while (z > -32 && !inside(toObj(x, y, z))) z -= 2;
        if (z <= -32) continue;
        let [lo, hi] = [z, z + 2];
        for (let q = 0; q < 5; q++) {
          const m = (lo + hi) / 2;
          if (inside(toObj(x, y, m))) lo = m;
          else hi = m;
        }
        const nv = normal(toObj(x, y, lo));
        const lit = Math.max(0, nv[0] * LIGHT[0] + nv[1] * LIGHT[1] + nv[2] * LIGHT[2]);
        const r = step * (dark ? 0.2 + 0.3 * lit : 0.5 - 0.36 * lit);
        g.moveTo(cx + r, cyy);
        g.arc(cx, cyy, r, 0, 7);
      }
    g.fill();

    // Eyes sit on the surface and narrow as the head turns.
    g.fillStyle = g.strokeStyle = '#000';
    g.lineCap = 'round';
    for (const side of [-1, 1]) {
      const x = eyes[0] + gaze.x - 32 + side * 7.5;
      const y = eyes[1] + gaze.y - 32;
      const p: Vec = [x, y, Math.sqrt(Math.max(0, h(x, y)))];
      const v = toView(...p);
      const facing = normal(p)[2];
      if (facing < 0.15) continue;
      const big = W < 90 ? 1.2 : 1; // small heads need larger eyes to stay readable
      const w = 6.4 * big * k * Math.min(1, facing + 0.15);
      g.save();
      g.translate(W / 2 + v[0] * k, W / 2 + v[1] * k);
      g.rotate(t);
      g.beginPath();
      if (mood === 'happy' || mood === 'sad') {
        g.lineWidth = 4 * k;
        if (mood === 'happy') {
          g.moveTo(-w * 0.8, 2 * k);
          g.quadraticCurveTo(0, -6 * k, w * 0.8, 2 * k);
        } else {
          g.moveTo(-w * 0.6, side < 0 ? 2 * k : -k);
          g.lineTo(w * 0.6, side < 0 ? -k : 2 * k);
        }
        g.stroke();
      } else {
        const H = Math.max(w * 0.3, 15 * big * k * lid);
        g.roundRect(-w / 2, -H / 2, w, H, Math.min(w, H) / 2);
        g.fill();
      }
      g.restore();
    }
  }

  function frame(now: number) {
    raf = 0;
    if (!canvas.isConnected) return;
    const busy = mood === 'busy';
    if (busy) toYaw = Math.sin(now / 380) * 0.6;
    yaw += (toYaw - yaw) * 0.14;
    pitch += (toPitch - pitch) * 0.14;
    if (next) {
      spin += 0.24;
      if (spin > Math.PI) bot = next;
      if (spin >= Math.PI * 2) {
        spin = 0;
        next = null;
      }
    }
    draw();
    if (busy || next || Math.abs(toYaw - yaw) + Math.abs(toPitch - pitch) > 0.004) go();
  }
  const go = () => {
    if (!raf && g) raf = requestAnimationFrame(frame);
  };

  return {
    draw() {
      draw();
      if (mood === 'busy' && !calm) go(); // resume after the canvas was detached (KeepAlive)
    },
    look(x, y) {
      toYaw = x * 0.58;
      toPitch = y * 0.5;
      if (!calm) return go();
      [yaw, pitch] = [toYaw, toPitch];
      draw();
    },
    mood(m) {
      if (m !== 'busy') toYaw = 0;
      mood = m;
      if (calm) draw();
      else go();
    },
    change(to) {
      if (calm) {
        bot = to;
        return draw();
      }
      if (next) bot = next;
      next = to;
      spin = 0;
      go();
    },
    blink() {
      if (calm || raf || mood !== 'idle') return;
      lid = 0.08;
      draw();
      setTimeout(() => {
        lid = 1;
        draw();
      }, 130);
    },
    stop() {
      cancelAnimationFrame(raf);
      raf = 0;
    },
  };
}
