// Room, speaker and noise simulation for listening tests.
import { SAMPLE_RATE } from '../src/nmf/spectrum.js';

const SR = SAMPLE_RATE;
export const db = (x: number) => 10 ** (x / 20);

export function rng(seed: number) {
  return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
}

/** Room noise: pinkish noise (one-pole lowpassed white) + mains hum, at `levelDb` dBFS RMS. */
export function roomNoise(seconds: number, levelDb: number, seed = 5): Float32Array {
  const r = rng(seed);
  const out = new Float32Array(Math.ceil(seconds * SR));
  let lp = 0;
  for (let i = 0; i < out.length; i++) {
    lp += 0.05 * (r() - lp);
    out[i] = lp * 4 + 0.3 * Math.sin((2 * Math.PI * 50 * i) / SR) + 0.15 * Math.sin((2 * Math.PI * 100 * i) / SR);
  }
  return scaleRms(out, levelDb);
}

export function scaleRms(x: Float32Array, levelDb: number): Float32Array {
  let s = 0;
  for (const v of x) s += v * v;
  const k = db(levelDb) / Math.sqrt(s / x.length || 1);
  for (let i = 0; i < x.length; i++) x[i] *= k;
  return x;
}

/** Clicks and knocks (handling the iPad, a table tap): decaying broadband bursts. */
export function addClicks(x: Float32Array, perSecond: number, peakDb: number, seed = 9): Float32Array {
  const r = rng(seed);
  const n = Math.floor((x.length / SR) * perSecond);
  for (let k = 0; k < n; k++) {
    const at = Math.floor(((r() + 1) / 2) * (x.length - SR * 0.05));
    const a = db(peakDb) * (0.5 + 0.5 * Math.abs(r()));
    for (let i = 0; i < SR * 0.03; i++) x[at + i] += a * r() * Math.exp(-i / (SR * 0.004));
  }
  return x;
}

/** Biquad (RBJ cookbook) high- or low-pass, Q = 0.707. */
export function biquad(x: Float32Array, type: 'hp' | 'lp', f0: number): Float32Array {
  const w = (2 * Math.PI * f0) / SR, c = Math.cos(w), a = Math.sin(w) / (2 * Math.SQRT1_2);
  const b0 = type === 'lp' ? (1 - c) / 2 : (1 + c) / 2;
  const b1 = type === 'lp' ? 1 - c : -(1 + c);
  const a0 = 1 + a, a1 = -2 * c, a2 = 1 - a;
  const y = new Float32Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = (b0 * x[i] + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}

/** Room: direct sound plus a diffuse tail (exponentially decaying noise IR, RT60 `rt60` s) at equal energy. */
export function room(x: Float32Array, rt60: number, seed = 11): Float32Array {
  const r = rng(seed);
  const len = Math.floor(rt60 * SR);
  const ir = new Float32Array(len);
  let e = 0;
  for (let i = 0; i < len; i++) { ir[i] = r() * Math.exp((-6.9 * i) / len); e += ir[i] * ir[i]; }
  const k = 1 / Math.sqrt(e);
  const y = Float32Array.from(x);
  // Sparse convolution (every 4th tap, energy-corrected) keeps the test fast.
  for (let j = 1; j < len; j += 4) {
    const g = ir[j] * k * 2;
    for (let i = j; i < y.length; i++) y[i] += g * x[i - j];
  }
  return y;
}

/** Another device's small speaker: no bass below ~300 Hz, rolled off above ~7 kHz. */
export const speaker = (x: Float32Array) => biquad(biquad(biquad(x, 'hp', 300), 'hp', 300), 'lp', 7000);


export function normPeak(x: Float32Array, peakDb: number): Float32Array {
  let peak = 0;
  for (const v of x) peak = Math.max(peak, Math.abs(v));
  for (let i = 0; i < x.length; i++) x[i] *= db(peakDb) / (peak || 1);
  return x;
}
