import { N_BINS } from './spectrum.js';
import defaults from './templates.json' with { type: 'json' };

/**
 * Note dictionary: one L1-normalised spectral template per key (A0..C8) on
 * the log-frequency axis of spectrum.ts, plus a flat "noise" template that
 * absorbs broadband energy (hammer transients, room noise) so it is not
 * blamed on notes.
 */
export const FIRST_MIDI = 21;
export const LAST_MIDI = 108;

export class NoteDictionary {
  private readonly t = new Map<number, Float32Array>();
  readonly noise: Float32Array;

  constructor(rows: readonly (readonly number[])[] = defaults.templates, firstMidi = defaults.firstMidi) {
    if (rows.some((r) => r.length !== N_BINS)) throw new Error('template size does not match the spectrum');
    rows.forEach((r, i) => this.t.set(firstMidi + i, normalise(Float32Array.from(r))));
    this.noise = normalise(new Float32Array(N_BINS).fill(1));
  }

  get(midi: number): Float32Array {
    const w = this.t.get(midi);
    if (!w) throw new Error(`no template for MIDI ${midi}`);
    return w;
  }

  has(midi: number): boolean { return this.t.has(midi); }

  /**
   * Moves a template towards an observed spectrum of that note (score-informed
   * dictionary adaptation, after Ewert, Wang, Müller & Sandler 2016): the
   * dictionary learns the user's piano and microphone while they play.
   */
  adapt(midi: number, observed: Float32Array, rate: number): void {
    const w = this.get(midi);
    const o = normalise(Float32Array.from(observed));
    for (let b = 0; b < N_BINS; b++) w[b] = (1 - rate) * w[b] + rate * o[b];
    normalise(w);
  }

  rows(): number[][] {
    return [...this.t.keys()].sort((a, b) => a - b).map((m) => [...this.t.get(m)!]);
  }
}

function normalise(v: Float32Array): Float32Array {
  let s = 0;
  for (const x of v) s += x;
  if (s > 0) for (let i = 0; i < v.length; i++) v[i] /= s;
  return v;
}

/**
 * Activations h >= 0 minimising the beta-divergence D_beta(v | W h) for fixed
 * W, by multiplicative updates (Lee & Seung 2001; Févotte & Idier 2011):
 *
 *   h_k <- h_k * sum_b W_bk v_b L_b^(beta-2) / sum_b W_bk L_b^(beta-1),  L = W h
 *
 * beta = 0.5 is the value found best for piano by Vincent, Bertin & Badeau
 * (2010), between KL (1) and Itakura-Saito (0). Because each template sums
 * to 1, h_k is the spectral magnitude mass explained by column k.
 * h is used as the warm start and overwritten with the result.
 */
export function solveActivations(
  v: Float32Array, W: readonly Float32Array[], h: Float64Array, iters = 30, beta = 0.5,
): void {
  const K = W.length;
  const L = new Float64Array(N_BINS);
  const num = new Float64Array(K);
  const den = new Float64Array(K);
  const eps = 1e-12;
  for (let it = 0; it < iters; it++) {
    L.fill(eps);
    for (let k = 0; k < K; k++) {
      const hk = h[k], w = W[k];
      if (hk === 0) continue;
      for (let b = 0; b < N_BINS; b++) L[b] += w[b] * hk;
    }
    num.fill(0);
    den.fill(0);
    for (let b = 0; b < N_BINS; b++) {
      const l1 = Math.pow(L[b], beta - 1);
      const l2 = (l1 / L[b]) * v[b];
      for (let k = 0; k < K; k++) {
        const w = W[k][b];
        if (w === 0) continue;
        num[k] += w * l2;
        den[k] += w * l1;
      }
    }
    for (let k = 0; k < K; k++) h[k] = den[k] > 0 ? (h[k] * num[k]) / den[k] : 0;
  }
}
