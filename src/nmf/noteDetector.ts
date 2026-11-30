import { N_BINS, binHz } from './spectrum.js';
import { NoteDictionary, solveActivations } from './nmf.js';

/**
 * Score-informed note-onset detection.
 *
 * WHEN: spectral-flux onsets (broadband, short window; spectrum.ts).
 * WHICH: NMF of the spectral GAIN D(t) = max(0, V(t) - V(t - LAG)) on the
 * templates of a candidate set of notes plus a noise template. A note that
 * is merely ringing only loses energy and contributes nothing to D; a note
 * struck or re-struck adds its partials to D; the broadband hammer transient
 * is absorbed by the noise template. This is the attack component of the
 * attack/decay piano model (Cheng, Mauch, Benetos & Dixon, ISMIR 2016) on a
 * score-informed dictionary (Benetos, Klapuri & Dixon 2012; Cheng, Hu & Saul
 * 2008).
 *
 * gain(n) = activation of n in D divided by the frame's total magnitude.
 * For every flux onset at frame i, each candidate's peak gain over frames
 * i-1 .. i+WINDOW_AFTER is reported once that window has passed.
 *
 * Measured on rendered real-piano performances (Salamander Yamaha C5, all
 * songs, both hands, ±25 ms timing, quiet and 10x noise; tests/listen.real):
 *   peak gain of struck notes:  new p1 = 0.181, re-strikes p1 = 0.083
 *   ringing notes at onsets:    p99 = 0.140
 *   at 0.08: 99.9 % of strikes (99.4 % of re-strikes) found, 1.8 % of
 *   ringing notes pass at an onset. The wait driver applies the thresholds.
 *
 * Fallback without a flux onset (flux finds only ~88 % of strikes at 10x
 * noise): a local gain peak (frames -1..+2; on a plateau the earliest frame)
 * of at least FALLBACK_GAIN. Ringing notes reach 0.22 per frame at p99.9
 * (0.49 max); a re-struck D4 under 10x noise peaked at 0.26.
 */
export const LAG = 3;              // frames (70 ms)
const WINDOW_AFTER = 5;            // frames (116 ms)
/** Gains below this are not reported at all. */
export const MIN_GAIN = 0.05;
/** A note reported at one onset is not reported again for this many frames (139 ms). */
const MIN_GAP_FRAMES = 6;
export const FALLBACK_GAIN = 0.25;
/** The flux peak is confirmed 2 frames late; the window starts 1 frame before it. */
const ONSET_DELAY = 2;
const PRE_FRAMES = 1;

/** Spectra used for learning: 50..150 ms after the onset (strike fully inside the 93 ms window). */
const LEARN_FROM = 0.05;
const LEARN_TO = 0.15;
const HISTORY_S = 0.5;

/**
 * Flux onset: local maximum (+/- 2 frames) above median + FLUX_K x MAD of the
 * previous FLUX_HISTORY frames (robust to steady noise, which raises the
 * median but not the spread). MAD floored at FLUX_MAD_FLOOR. Measured: 97 %
 * of strike groups found in a quiet room, 88 % with noise 10x higher.
 */
const FLUX_HISTORY = 20;
/** Onsets can be found once this much history exists (so the start is not blind for 0.5 s). */
const FLUX_MIN_HISTORY = 5;
const FLUX_K = 5;
const FLUX_MAD_FLOOR = 2;

/**
 * Frames below GATE_OVER_FLOOR x the quietest frame seen (room noise) are not
 * judged. 1.5 (+3.5 dB of total spectral magnitude): at 10x test noise a soft
 * single note adds less than the 12 dB first used and was ignored; noise-only
 * input must still produce no onsets (tests/listen.real.test.ts).
 */
const GATE_OVER_FLOOR = 1.5;
const FLOOR_RISE = 1.0005; // per frame: ~+2 dB per 10 s, so a noisier room is learned

/**
 * Absolute gate: no note is reported from audio quieter than this (RMS of
 * the 93 ms analysis window, dBFS). The relative gate alone let a silent
 * room's hum and clicks through, because gain shares do not depend on level.
 * Measured (tests/listen.room): false notes in a quiet room came from
 * windows at -58..-65 dBFS; the app's piano from another device's small
 * speaker across a room arrived at -31..-41 dBFS at a modest volume.
 */
export const MIN_LEVEL_DB = -56;
/**
 * Clicks, knocks and handling noise are broadband: the noise template takes
 * 0.20-0.35 of their frame, against 0.00-0.03 for piano strikes (same tests).
 * Onsets where it takes more than this are not notes.
 */
export const MAX_NOISE_SHARE = 0.12;
/*
 * Not used when transcribing (recording, all 88 keys as candidates): there a
 * clean note of any other timbre than the Salamander piano of the templates
 * leaves 0.13-0.28 to the noise template (measured: the app's piano voice,
 * G4 0.18, C5 0.28, both dropped), as much as clicks do (0.20-0.32). Neither
 * the share relative to the strongest note nor the level drop over the window
 * separated them, and losing played notes is worse than recording a click.
 */

export interface NoteOnset {
  midi: number;
  /** Time of the flux onset, seconds (analysis-window centre). */
  t: number;
  /** Peak gain share around the onset (note's gain / frame's total magnitude). */
  gain: number;
  /**
   * Found by the gain-peak fallback, without a spectral-flux onset. In a room
   * these are mostly decaying notes, reverb and noise, not strikes: measured
   * (tests/listen.room) every false wrong note but one came from here, and
   * no strike that was not also found by flux.
   */
  fallback?: boolean;
  /**
   * Level rise at the onset, dB: the loudest analysis window up to WINDOW_AFTER frames after it
   * minus the quietest of the PRE_RISE_FRAMES frames before it. A strike raises the level; a
   * flux "onset" from a fluctuating reverb tail barely does (see bench/waitmode.mts).
   */
  riseDb?: number;
}

export interface FrameResult {
  onsets: NoteOnset[];
  total: number;
  loud: boolean;
}

interface OnsetWindow { frame: number; t: number; end: number; best: Map<number, number>; noise: number; levelDb: number; baseDb: number }

/** Frames before an onset whose quietest level is the baseline for riseDb. */
const PRE_RISE_FRAMES = 3;

/**
 * Missing-bass detection (a small speaker, e.g. a tablet playing the piano): a speaker that
 * removes most energy below a few hundred Hz leaves bass notes with only their upper partials,
 * which the full-range templates then credit to notes an octave or a twelfth up. Measured per
 * strike: the increase of spectral magnitude below BASS_HZ relative to the increase above it
 * (low share), on Twinkle rendered from the Salamander piano, directly and through
 * bench/listen.room.helpers speaker() + room():
 *   real piano, bass strikes   +3.3 dB and up (p5)      speaker, bass strikes   -19 .. -13 dB
 *   real piano, right hand     -14.8 .. -7 dB           speaker, right hand     -43 .. -22 dB
 * A strike (STRIKE_RISE_DB above BASS_HZ) with a low share below MASK_SHARE_DB while a candidate
 * has its fundamental below BASS_HZ switches to analysing only bins above BASS_HZ (templates
 * renormalised over them); no real-piano strike came within 5 dB of that. A low share of
 * BASS_HEARD_SHARE_DB or more, with the low band itself rising BASS_RISE_DB, is a real bass and
 * keeps the full range for good. Analysing only
 * above 250 Hz is what piano-trainer found to fix the speaker case but break full-range play
 * when applied always.
 */
const BASS_HZ = 250;
const STRIKE_RISE_DB = 10;
const MASK_SHARE_DB = -20;
const BASS_HEARD_SHARE_DB = -6;
/** ...and the band below BASS_HZ must itself rise this much (room hum alone can give a high share on a weak strike). */
const BASS_RISE_DB = 10;
const firstBinFrom = (hz: number) => { let b = 0; while (b < N_BINS && binHz(b) < hz) b++; return b; };
/** Band split for detecting a missing bass. */
const BASS_BIN = firstBinFrom(BASS_HZ);
/**
 * First bin analysed while the bass is masked. Raising the cutoff (350/450/600 Hz) changed the
 * two-handed speaker scenario erratically (29/13/21 of 42 steps), so it stays at the measured split.
 */
const FIRST_LIVE_BIN = BASS_BIN;

export class NoteDetector {
  private spectra: Float32Array[] = [];
  private hGain = new Map<number, number>();
  private noiseGain = 0;
  private flux: number[] = [];
  private times: number[] = [];
  /** Gains of the last ONSET_DELAY + PRE_FRAMES frames, to seed windows opened late. */
  private recentGains: Map<number, number>[] = [];
  private windows: OnsetWindow[] = [];
  private lastReported = new Map<number, number>();
  private frame = 0;
  private floor = Infinity;
  /** Frame levels (dBFS), newest last, for riseDb. */
  private levels: number[] = [];
  /** Band energies (dB) below / above BASS_HZ, aligned with `levels`. */
  private lowDb: number[] = [];
  private highDb: number[] = [];
  /** Missing-bass state: analyse only bins >= FIRST_LIVE_BIN; bassHeard latches full range. */
  private bassMasked = false;
  private bassHeard = false;
  private maskedTemplates = new Map<number, Float32Array>();
  private maskedNoise: Float32Array | null = null;
  /** True while only bins above BASS_HZ are analysed (a speaker without bass was detected). */
  get bassMissing(): boolean { return this.bassMasked; }
  /** Recent spectra with their times, for learning templates after a confirmed strike. */
  private history: { t: number; spec: Float32Array }[] = [];

  /**
   * @param rejectNoise  drop onsets whose noise share exceeds MAX_NOISE_SHARE
   *   (wait mode; off for transcription, see MAX_NOISE_SHARE)
   */
  constructor(
    readonly dict: NoteDictionary = new NoteDictionary(),
    private readonly rejectNoise = true,
    /** bassMask: automatic missing-bass detection (see BASS_HZ); on by default, off = piano-trainer's original */
    private readonly opts: { bassMask?: boolean } = {},
  ) {}

  reset(): void {
    this.spectra = []; this.hGain.clear(); this.noiseGain = 0; this.flux = []; this.times = [];
    this.recentGains = []; this.windows = []; this.lastReported.clear(); this.frame = 0; this.floor = Infinity;
    this.levels = []; this.lowDb = []; this.highDb = [];
    this.bassMasked = false; this.bassHeard = false; this.maskedTemplates.clear(); this.maskedNoise = null;
    this.history = [];
  }

  /**
   * Score-informed dictionary learning (after Ewert, Wang, Müller & Sandler,
   * ISMIR 2016): the score says `notes` were struck at time t, so their
   * contribution to the spectra LEARN_FROM..LEARN_TO s after t is estimated
   * with NMF (Wiener-style split: V * w_n h_n / W h) and each template moves
   * towards it. This adapts the default (Salamander) templates to the user's
   * piano and microphone.
   * @param others  other notes that may be sounding (explain their energy away)
   * @param rate    0..1, weight of the new observation
   */
  learn(notes: readonly number[], t: number, others: readonly number[], rate: number): void {
    const frames = this.history.filter((h) => h.t >= t + LEARN_FROM && h.t <= t + LEARN_TO);
    if (!frames.length) return;
    const cols = [...new Set([...notes, ...others])].filter((m) => this.dict.has(m)).sort((a, b) => a - b);
    const W = [...cols.map((m) => this.dict.get(m)), this.dict.noise];
    const acc = new Map<number, Float32Array>(notes.map((m) => [m, new Float32Array(N_BINS)]));
    const L = new Float64Array(N_BINS);
    for (const { spec } of frames) {
      let total = 0;
      for (const v of spec) total += v;
      const h = new Float64Array(W.length).fill(Math.max(total, 1e-9) / W.length);
      solveActivations(spec, W, h);
      L.fill(1e-12);
      W.forEach((w, k) => { for (let b = 0; b < N_BINS; b++) L[b] += w[b] * h[k]; });
      for (const m of notes) {
        const k = cols.indexOf(m);
        if (k < 0) continue;
        const a = acc.get(m)!;
        for (let b = 0; b < N_BINS; b++) a[b] += (spec[b] * W[k][b] * h[k]) / L[b];
      }
    }
    for (const [m, a] of acc) if (a.some((x) => x > 0)) this.dict.adapt(m, a, rate);
    this.maskedTemplates.clear(); // rebuilt from the adapted templates
  }

  /**
   * @param spec       log-frequency magnitude spectrum of the frame
   * @param flux       spectral flux of the frame (SpectralFlux.next)
   * @param t          frame time, seconds
   * @param candidates notes to model in this frame
   * @param levelDb    RMS level of the frame's audio, dBFS
   */
  process(spec: Float32Array, flux: number, t: number, candidates: readonly number[], levelDb = 0): FrameResult {
    let total = 0;
    for (let b = 0; b < N_BINS; b++) total += spec[b];
    this.floor = Math.min(this.floor * FLOOR_RISE, total);
    this.history.push({ t, spec: Float32Array.from(spec) });
    this.levels.push(levelDb);
    let lo = 1e-12, hi = 1e-12;
    for (let b = 0; b < N_BINS; b++) if (b < BASS_BIN) lo += spec[b]; else hi += spec[b];
    this.lowDb.push(20 * Math.log10(lo));
    this.highDb.push(20 * Math.log10(hi));
    if (this.levels.length > ONSET_DELAY + PRE_RISE_FRAMES + 1) { this.levels.shift(); this.lowDb.shift(); this.highDb.shift(); }
    while (this.history.length && t - this.history[0].t > HISTORY_S) this.history.shift();
    const loud = total > GATE_OVER_FLOOR * this.floor;

    const gains = this.gainNmf(spec, total, candidates);

    // Flux onset, confirmed ONSET_DELAY frames late (needs the next frames to be a local max).
    this.flux.push(flux);
    this.times.push(t);
    if (this.flux.length > FLUX_HISTORY + ONSET_DELAY + 1) { this.flux.shift(); this.times.shift(); }
    const i = this.flux.length - 1 - ONSET_DELAY;
    if (i >= FLUX_MIN_HISTORY && loud) {
      const f = this.flux;
      const w = f.slice(Math.max(0, i - FLUX_HISTORY), i).sort((a, b) => a - b);
      const med = w[w.length >> 1];
      const mad = w.map((x) => Math.abs(x - med)).sort((a, b) => a - b)[w.length >> 1];
      if (f[i] >= f[i - 1] && f[i] >= f[i - 2] && f[i] > f[i + 1] && f[i] > f[i + 2] &&
          f[i] > med + FLUX_K * Math.max(mad, FLUX_MAD_FLOOR)) {
        const onsetFrame = this.frame - ONSET_DELAY;
        const best = new Map<number, number>();
        for (const g of this.recentGains) for (const [m, v] of g) best.set(m, Math.max(best.get(m) ?? 0, v));
        // levels holds frames onsetFrame - PRE_RISE_FRAMES .. now; the first PRE_RISE_FRAMES precede the onset
        const pre = Math.max(1, this.levels.length - ONSET_DELAY - 1);
        const baseDb = Math.min(...this.levels.slice(0, pre));
        this.updateBassMask(pre, candidates);
        this.windows.push({ frame: onsetFrame, t: this.times[i], end: onsetFrame + WINDOW_AFTER, best, noise: 0, levelDb: -Infinity, baseDb });
      }
    }

    const noiseShare = total > 0 ? this.noiseGain / total : 0;
    for (const win of this.windows) {
      for (const [m, v] of gains) win.best.set(m, Math.max(win.best.get(m) ?? 0, v));
      win.noise = Math.max(win.noise, noiseShare);
      win.levelDb = Math.max(win.levelDb, levelDb);
    }

    const onsets: NoteOnset[] = [];
    // Fallback: gain peak of a single note at frame - 2 without a flux onset.
    if (this.recentGains.length === ONSET_DELAY + PRE_FRAMES && loud) {
      // recentGains holds frames -3, -2, -1; candidate peak at -2, neighbours -3, -1 and this frame.
      const [g0, g1, g2] = this.recentGains;
      for (const [m, v] of g1) {
        if (levelDb < MIN_LEVEL_DB || (this.rejectNoise && noiseShare > MAX_NOISE_SHARE)) break;
        if (v < FALLBACK_GAIN || v <= (g0.get(m) ?? 0) || v < (g2.get(m) ?? 0) || v < (gains.get(m) ?? 0)) continue;
        const f = this.frame - 2;
        if (f - (this.lastReported.get(m) ?? -Infinity) < MIN_GAP_FRAMES) continue;
        if (this.windows.some((w) => Math.abs(w.frame - f) <= WINDOW_AFTER)) continue; // a flux window will report it
        onsets.push({ midi: m, t: this.times[this.times.length - 3] ?? t, gain: v, fallback: true });
        this.lastReported.set(m, f);
      }
    }
    for (const win of this.windows) {
      if (this.frame < win.end) continue;
      if (win.levelDb < MIN_LEVEL_DB || (this.rejectNoise && win.noise > MAX_NOISE_SHARE)) continue;
      for (const [m, g] of win.best) {
        if (g < MIN_GAIN) continue;
        if (win.frame - (this.lastReported.get(m) ?? -Infinity) < MIN_GAP_FRAMES) continue;
        onsets.push({ midi: m, t: win.t, gain: g, riseDb: win.levelDb - win.baseDb });
        this.lastReported.set(m, win.frame);
      }
    }
    this.windows = this.windows.filter((w) => this.frame < w.end);
    this.recentGains.push(gains);
    if (this.recentGains.length > ONSET_DELAY + PRE_FRAMES) this.recentGains.shift();
    this.frame++;
    return { onsets: onsets.sort((a, b) => a.t - b.t || a.midi - b.midi), total, loud };
  }

  /** NMF of the spectral gain over LAG frames; returns each candidate's gain share of the frame. */
  /** Template of note m over the analysed bins (renormalised when the bass is masked). */
  private template(m: number): Float32Array {
    if (!this.bassMasked) return this.dict.get(m);
    let t = this.maskedTemplates.get(m);
    if (!t) this.maskedTemplates.set(m, (t = mask(this.dict.get(m))));
    return t;
  }

  /** Missing-bass detection at a confirmed onset (see BASS_HZ); `pre` = frames before the onset in lowDb/highDb. */
  /** Missing-bass detection at a confirmed onset (see BASS_HZ); `pre` = frames before the onset in lowDb/highDb. */
  private updateBassMask(pre: number, candidates: readonly number[]): void {
    if (this.bassHeard || this.opts.bassMask === false) return;
    const lin = (db: number) => 10 ** (db / 20);
    const rise = (h: number[]) => ({
      db: Math.max(...h.slice(pre)) - Math.min(...h.slice(0, pre)),
      lin: lin(Math.max(...h.slice(pre))) - lin(Math.min(...h.slice(0, pre))),
    });
    const low = rise(this.lowDb), high = rise(this.highDb);
    if (high.db < STRIKE_RISE_DB) return;
    const share = 20 * Math.log10(Math.max(low.lin, 1e-12) / Math.max(high.lin, 1e-12));
    if (share >= BASS_HEARD_SHARE_DB && low.db >= BASS_RISE_DB) {
      this.bassHeard = true;
      this.bassMasked = false;
    } else if (!this.bassMasked && share < MASK_SHARE_DB && candidates.some((m) => 440 * 2 ** ((m - 69) / 12) < BASS_HZ)) {
      this.bassMasked = true;
      this.maskedTemplates.clear();
    }
  }

  private gainNmf(spec: Float32Array, total: number, candidates: readonly number[]): Map<number, number> {
    this.spectra.push(Float32Array.from(spec));
    if (this.spectra.length > LAG + 1) this.spectra.shift();
    const gains = new Map<number, number>();
    if (this.spectra.length < LAG + 1 || total <= 0) return gains;

    const old = this.spectra[0];
    const D = new Float32Array(N_BINS);
    let dTotal = 0;
    const from = this.bassMasked ? FIRST_LIVE_BIN : 0;
    for (let b = from; b < N_BINS; b++) { D[b] = Math.max(0, spec[b] - old[b]); dTotal += D[b]; }
    if (this.bassMasked) {
      // gain share relative to the analysed band
      total = 0;
      for (let b = from; b < N_BINS; b++) total += spec[b];
      if (total <= 0) return gains;
    }
    const notes = [...new Set(candidates)].filter((m) => this.dict.has(m)).sort((a, b) => a - b);
    const W = [...notes.map((m) => this.template(m)), this.bassMasked ? (this.maskedNoise ??= mask(this.dict.noise)) : this.dict.noise];
    const h = new Float64Array(W.length);
    const init = Math.max(dTotal, 1e-9) / W.length;
    notes.forEach((m, i) => (h[i] = Math.max(this.hGain.get(m) ?? init, init * 1e-3)));
    h[notes.length] = Math.max(this.noiseGain, init * 1e-3);
    solveActivations(D, W, h);
    this.hGain = new Map(notes.map((m, i) => [m, h[i]]));
    this.noiseGain = h[notes.length];
    notes.forEach((m, i) => gains.set(m, h[i] / total));
    return gains;
  }
}

/** Template restricted to bins >= FIRST_LIVE_BIN, renormalised to sum 1. */
function mask(t: Float32Array): Float32Array {
  const out = new Float32Array(N_BINS);
  let sum = 0;
  for (let b = FIRST_LIVE_BIN; b < N_BINS; b++) sum += t[b];
  if (sum > 0) for (let b = FIRST_LIVE_BIN; b < N_BINS; b++) out[b] = t[b] / sum;
  return out;
}
