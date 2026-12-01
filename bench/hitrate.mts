// Note-start hit rate of the realtime model: how many played notes it finds (onset within ±50 ms,
// exact pitch). Real-piano renders (Salamander samples) of dense chords, two-hand textures, fast
// runs, arpeggios and repeated notes; direct with room noise, and through a simulated small speaker.
// Usage: npm run bench:hitrate -- [onsetWeight ...]   (default: the library default)
// Env: SEEDS=1,2 (1 = tuning set, 2 = held out), PEAK (input peak, default 0.5), NOISE (uniform
// noise amplitude, default 0.002), AGC=0 (automatic gain off), WHY=1 (list missed notes).
import { RealtimeTranscriber, AMT_ONSET_WEIGHT } from "../src/index.js";
import { loadRealtimeAssets } from "../src/node.js";
import { SalamanderPiano, type RealStrike } from "./real.js";

const SR = 16000;
const TOL_S = 0.05;

function rng(seed: number) {
  return () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

/** Generated pieces; `seed` 1 is used for tuning, 2 for checking. */
function pieces(seed: number): { name: string; strikes: RealStrike[]; dur: number }[] {
  const r = rng(seed);
  const int = (lo: number, hi: number) => lo + Math.floor(r() * (hi - lo + 1));
  const gain = () => 0.15 + 0.6 * r();
  const out: { name: string; strikes: RealStrike[]; dur: number }[] = [];
  // dense chords: 3-10 distinct keys in a 2.5-octave span
  {
    const s: RealStrike[] = [];
    for (let i = 0; i < 24; i++) {
      const n = int(3, 10), lo = int(36, 72), keys = new Set<number>();
      while (keys.size < n) keys.add(lo + int(0, 30));
      const at = 0.3 + i * 0.9, g = gain();
      for (const m of keys) s.push({ midi: Math.min(m, 100), at, until: at + 0.75, gain: g * (0.7 + 0.3 * r()) });
    }
    out.push({ name: "chords 3-10 notes", strikes: s, dur: 0.3 + 24 * 0.9 + 1 });
  }
  // two hands: bass note + right-hand chord, then a right-hand melody note over the held bass
  {
    const s: RealStrike[] = [];
    let t = 0.3;
    for (let i = 0; i < 16; i++) {
      const bass = int(28, 50), top = int(60, 79), g = gain();
      s.push({ midi: bass, at: t, until: t + 1.2, gain: g });
      for (const d of [0, -int(3, 4), -7]) s.push({ midi: top + d, at: t, until: t + 0.55, gain: g * 0.8 });
      s.push({ midi: top + int(1, 5), at: t + 0.6, until: t + 1.1, gain: g * 0.8 });
      t += 1.3;
    }
    out.push({ name: "two hands", strikes: s, dur: t + 1 });
  }
  // fast runs: 8 notes/s scales up and down
  {
    const s: RealStrike[] = [];
    const scale = [0, 2, 4, 5, 7, 9, 11];
    let t = 0.3;
    for (let run = 0; run < 6; run++) {
      const root = int(48, 72), up = r() < 0.5, g = gain();
      for (let i = 0; i < 15; i++) {
        const j = up ? i : 14 - i;
        s.push({ midi: root + 12 * Math.floor(j / 7) + scale[j % 7], at: t, until: t + 0.11, gain: g });
        t += 0.125;
      }
      t += 0.4;
    }
    out.push({ name: "fast runs", strikes: s, dur: t + 1 });
  }
  // arpeggios with the notes held (pedal-like overlap)
  {
    const s: RealStrike[] = [];
    let t = 0.3;
    for (let a = 0; a < 8; a++) {
      const root = int(36, 60), g = gain();
      const steps = [0, 7, 12, 16, 19, 24];
      steps.forEach((d, i) => s.push({ midi: root + d, at: t + i * 0.15, until: t + 1.4, gain: g }));
      t += 1.6;
    }
    out.push({ name: "held arpeggios", strikes: s, dur: t + 1 });
  }
  // repeated notes and repeated chords, 5 per second
  {
    const s: RealStrike[] = [];
    let t = 0.3;
    for (let a = 0; a < 6; a++) {
      const m = int(48, 84), chord = r() < 0.5, g = gain();
      for (let i = 0; i < 6; i++) {
        for (const d of chord ? [0, 4, 7] : [0]) s.push({ midi: m + d, at: t, until: t + 0.15, gain: g });
        t += 0.2;
      }
      t += 0.4;
    }
    out.push({ name: "repeated notes", strikes: s, dur: t + 1 });
  }
  return out;
}

/** RBJ biquad, direct form I. */
function biquad(x: Float32Array, type: "hp" | "lp", f0: number): Float32Array {
  const w = (2 * Math.PI * f0) / SR, c = Math.cos(w), a = Math.sin(w) / Math.SQRT2;
  const b = type === "lp" ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : [(1 + c) / 2, -(1 + c), (1 + c) / 2];
  const a0 = 1 + a, a1 = -2 * c, a2 = 1 - a;
  const y = new Float32Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = (b[0] * x[i] + b[1] * x1 + b[2] * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}
/** A tablet's small speaker: nothing below ~300 Hz, rolled off above ~7 kHz. */
const speaker = (x: Float32Array) => biquad(biquad(biquad(x, "hp", 300), "hp", 300), "lp", 7000);

/** Pieces are scaled to this peak, as a mic level would be set (the renders sum unscaled samples). */
const PEAK = Number(process.env.PEAK ?? 0.5);
/** Uniform room noise amplitude (±). */
const NOISE = Number(process.env.NOISE ?? 0.002);
function normPeak(x: Float32Array, peak: number) {
  let m = 0;
  for (const v of x) m = Math.max(m, Math.abs(v));
  for (let i = 0; i < x.length; i++) x[i] *= peak / (m || 1);
  return x;
}

function addNoise(x: Float32Array, amp: number, seed: number) {
  const r = rng(seed);
  for (let i = 0; i < x.length; i++) x[i] += amp * (2 * r() - 1);
  return x;
}

function score(est: { pitch: number; time: number }[], ref: RealStrike[]) {
  const used = new Set<number>();
  let tp = 0;
  for (const g of [...ref].sort((a, b) => a.at - b.at)) {
    let bi = -1, bd = Infinity;
    est.forEach((e, j) => {
      const d = Math.abs(e.time - g.at);
      if (!used.has(j) && e.pitch === g.midi && d <= TOL_S && d < bd) { bd = d; bi = j; }
    });
    if (bi >= 0) { used.add(bi); tp++; }
    else if (process.env.WHY) {
      const near = est.filter((e) => Math.abs(e.time - g.at) < 0.15).map((e) => `${e.pitch - g.midi >= 0 ? "+" : ""}${e.pitch - g.midi}@${Math.round((e.time - g.at) * 1000)}`);
      console.log(`  miss ${g.midi} at ${g.at.toFixed(2)} gain ${g.gain?.toFixed(2)}: nearby ${near.join(" ")}`);
    }
  }
  return { tp, ref: ref.length, est: est.length };
}

const weights = process.argv.slice(2).map(Number).filter((w) => w > 0);
if (!weights.length) weights.push(AMT_ONSET_WEIGHT);
const seeds = (process.env.SEEDS ?? "1").split(",").map(Number);
const piano = new SalamanderPiano(SR);
const assets = await loadRealtimeAssets(new URL("../models", import.meta.url).pathname);
const conditions: [string, (x: Float32Array, seed: number) => Float32Array][] = [
  ["direct, room noise", (x, s) => addNoise(x, NOISE, s)],
  ["small speaker, room noise", (x, s) => addNoise(speaker(x), NOISE, s)],
];

console.log(`onset hit rate (±${TOL_S * 1000} ms, exact pitch); seeds ${seeds.join(",")}: recall / precision / F1`);
for (const w of weights) {
  const tr = await RealtimeTranscriber.create(assets, { numThreads: 1, onsetWeight: w, autoGain: process.env.AGC !== "0" });
  for (const [cname, cond] of conditions) {
    const rows: string[] = [];
    let TP = 0, REF = 0, EST = 0;
    for (const seed of seeds) for (const p of pieces(seed)) {
      const x = cond(normPeak(piano.render(p.strikes, p.dur), PEAK), seed);
      const s = tr.stream(SR);
      const ev = [];
      for (let i = 0; i < x.length; i += 512) ev.push(...await s.push(x.subarray(i, i + 512)));
      const r = score(ev.filter((e) => e.type === "on"), p.strikes);
      TP += r.tp; REF += r.ref; EST += r.est;
      if (seeds.length === 1) rows.push(`${p.name} ${r.tp}/${r.ref} (+${r.est - r.tp})`);
    }
    const rec = TP / REF, prec = TP / Math.max(1, EST), f1 = (2 * TP) / (REF + EST);
    console.log(`weight ${w}, ${cname.padEnd(26)} ${(rec * 100).toFixed(1)} / ${(prec * 100).toFixed(1)} / ${(f1 * 100).toFixed(1)} %   ${rows.join(" · ")}`);
  }
}
