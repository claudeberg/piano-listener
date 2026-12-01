// Real-piano rendering for the wait-mode benchmark (samples: bench/fetch-fixtures.mjs).
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

export const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), 'fixtures');
export const haveFixtures = existsSync(join(FIXTURES, 'salamander', 'C4.mp3'));

/** Decode any audio file to mono float32 at the given rate with ffmpeg. */
export function decode(path: string, sampleRate: number): Float32Array {
  const r = spawnSync('ffmpeg', ['-v', 'error', '-i', path, '-ac', '1', '-ar', String(sampleRate), '-f', 'f32le', '-'], {
    maxBuffer: 1 << 30,
  });
  if (r.status !== 0) throw new Error(`ffmpeg failed on ${path}: ${r.stderr}`);
  const b = r.stdout as Buffer;
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

export interface RealStrike { midi: number; at: number; until: number; gain?: number }

/**
 * Renders performances from Salamander Grand Piano samples (real recordings
 * of a Yamaha C5, one per 3 semitones). Other keys are made by resampling the
 * nearest sample, at most 1 semitone away. Key release applies a damper
 * (exponential, 80 ms time constant).
 */
export class SalamanderPiano {
  private samples = new Map<number, Float32Array>();
  constructor(readonly sampleRate: number) {
    const names = ['A0'];
    for (let o = 1; o <= 7; o++) names.push(`C${o}`, `Ds${o}`, `Fs${o}`, `A${o}`);
    names.push('C8');
    for (const n of names) {
      const midi = noteMidi(n.replace('s', '#'));
      // Peak-normalise each sample so gain means the same across the range.
      const s = decode(join(FIXTURES, 'salamander', `${n}.mp3`), sampleRate);
      let peak = 0;
      for (const v of s) peak = Math.max(peak, Math.abs(v));
      for (let i = 0; i < s.length; i++) s[i] /= peak || 1;
      this.samples.set(midi, s);
    }
  }

  render(strikes: RealStrike[], durationS: number, opts: { noise?: number; seed?: number } = {}): Float32Array {
    const sr = this.sampleRate;
    const out = new Float32Array(Math.ceil(durationS * sr));
    const keys = [...this.samples.keys()];
    for (const s of strikes) {
      const base = keys.reduce((a, b) => (Math.abs(b - s.midi) < Math.abs(a - s.midi) ? b : a));
      const src = this.samples.get(base)!;
      const ratio = Math.pow(2, (s.midi - base) / 12);
      const g = s.gain ?? 0.3;
      const start = Math.floor(s.at * sr);
      const rel = Math.floor(s.until * sr);
      for (let i = start; i < out.length; i++) {
        const pos = (i - start) * ratio;
        const j = Math.floor(pos);
        if (j + 1 >= src.length) break;
        let env = 1;
        if (i > rel) {
          env = Math.exp(-(i - rel) / (0.08 * sr));
          if (env < 1e-4) break;
        }
        out[i] += g * env * (src[j] + (pos - j) * (src[j + 1] - src[j]));
      }
    }
    const noise = opts.noise ?? 0.002;
    let seed = opts.seed ?? 1;
    for (let i = 0; i < out.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      out[i] += noise * ((seed / 2 ** 32) * 2 - 1);
    }
    return out;
  }
}

/** "C4" / "F#2" / "Bb3" -> MIDI number (C4 = 60). */
function noteMidi(name: string): number {
  const m = /^([A-G])([#b]?)(-?\d)$/.exec(name);
  if (!m) throw new Error(`bad note name ${name}`);
  const pc = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1] as "C"];
  return 12 * (Number(m[3]) + 1) + pc + (m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0);
}
