import { SAMPLE_RATE, N_BINS, FFT_SIZE } from './spectrum.js';
import { NoteDictionary, solveActivations, FIRST_MIDI, LAST_MIDI } from './nmf.js';
import { Listener } from './listener.js';
import type { NoteOnset } from './noteDetector.js';

/**
 * Streaming transcription (piano -> notes while it is played), used live for
 * recording and, run over a whole buffer, offline by transcribe().
 *
 * Without a score every key is a candidate, so the onset detector (spectral
 * flux timing + gain NMF) runs on all 88 templates, and two rules replace the
 * score's guidance:
 *  - neighbourhood: at one onset a note is kept only if it has the most gain
 *    within NEIGHBOUR semitones (bass gain spills onto adjacent keys);
 *  - overtone ghosts: a note one octave, octave + fifth or two octaves above
 *    a kept note at the same onset is dropped unless its gain is at least
 *    GHOST_KEEP of that note's (its partials are a subset of the lower one's).
 *  - chord balance: a note far weaker than the strongest note of its onset
 *    (CHORD_FRACTION) is attack spill, not a played key.
 * The rules need every onset of a chord, so an onset is decided DECIDE_FRAMES
 * after the detector reports it (chord notes are reported together or one
 * frame apart).
 * A note ends when its activation in frame-wise NMF (over the sounding notes
 * and a noise template) falls below END_FRACTION of its peak, or at the next
 * onset of the same key.
 *
 * Measured onset F1 (50 ms tolerance), tests/transcribe.real.test.ts, before
 * the chord-balance rule (with it: twinkle 0.93, fur-elise 0.96, ode 0.90):
 *   gain >= 0.12: Liszt 0.19 | twinkle 0.93, fur-elise 0.96, ode-to-joy 0.89
 *   gain >= 0.08: Liszt 0.27 | twinkle 0.91, fur-elise 0.92, ode-to-joy 0.86  <- chosen
 *   gain >= 0.05: Liszt 0.37 | twinkle 0.79, fur-elise 0.75, ode-to-joy 0.75
 * (songs rendered from the same piano as the default templates; Liszt is a
 * real pedalled performance on another piano.)
 */
export const ONSET_GAIN = 0.08;
const NEIGHBOUR = 2;
const GHOST_INTERVALS = [12, 19, 24];
const GHOST_KEEP = 0.6;
/**
 * A note is dropped if its onset gain is below CHORD_FRACTION of the strongest
 * note starting with it: a strong attack spills ~0.08-0.10 gain onto keys
 * beyond the neighbourhood (~15 % of a 0.56 note); real chord notes measured
 * 0.59+ of the strongest. Measured precision / recall (tests/transcribe.real.test.ts):
 *   off:  twinkle 0.95/0.88, fur-elise 0.92/0.92, ode-to-joy 0.88/0.83, Liszt F1 0.285
 *   0.2:  0.98/0.88, 0.96/0.92, 0.93/0.83
 *   0.3:  1.00/0.88, 1.00/0.92, 0.97/0.83, Liszt F1 0.286   <- chosen
 *   0.4:  1.00/0.88, 1.00/0.91, 0.97/0.82 (recall starts to drop)
 */
const CHORD_FRACTION = 0.3;
const SAME_ONSET_S = 0.03;
const END_FRACTION = 0.1;
/** Frames (23.2 ms each) an onset waits for the rest of its chord before it is decided. */
const DECIDE_FRAMES = 2;
/** Frames after a note starts before its end can be detected. */
const MIN_FRAMES = 3;

const ALL_KEYS = Array.from({ length: LAST_MIDI - FIRST_MIDI + 1 }, (_, i) => FIRST_MIDI + i);

export type LiveEvent =
  | { type: 'on'; midi: number; t: number; velocity: number }
  | { type: 'off'; midi: number; t: number };

export class LiveTranscriber {
  private readonly listener: Listener;
  private frame = 0;
  /** Onsets above ONSET_GAIN not yet decided, with the frame they were reported in. */
  private pending: { o: NoteOnset; at: number }[] = [];
  /** Recent onsets above ONSET_GAIN (decided or not), for the chord rules. */
  private recent: NoteOnset[] = [];
  /** Sounding notes: start frame, peak and last activation. */
  private sounding = new Map<number, { from: number; peak: number; h: number }>();
  private noiseH = 0;

  /**
   * `bassMask` (off by default, as in the piano learner): listen above 250 Hz while the input has
   * no bass (e.g. a tablet speaker); see NoteDetector. Mixed results here, see README.md.
   */
  constructor(private readonly dict: NoteDictionary = new NoteDictionary(), opts: { bassMask?: boolean } = {}) {
    this.listener = new Listener(dict, false, opts); // no noise-share rule: see MAX_NOISE_SHARE
  }

  /** Seconds of audio received. */
  get time(): number { return this.listener.time; }

  /** Feed 22050 Hz audio; returns note starts and ends decided so far (audio times). */
  push(samples: Float32Array): LiveEvent[] {
    const out: LiveEvent[] = [];
    this.listener.push(samples, () => ALL_KEYS, (r) => {
      this.frame++;
      for (const o of r.onsets) {
        if (o.gain < ONSET_GAIN) continue;
        this.pending.push({ o, at: this.frame });
        this.recent.push(o);
      }
      const t = this.frameTime();
      this.recent = this.recent.filter((o) => t - o.t < 1);
      this.ends(this.listener.spectrum, t, out);
      const ready = this.pending.filter((p) => this.frame - p.at >= DECIDE_FRAMES);
      this.pending = this.pending.filter((p) => this.frame - p.at < DECIDE_FRAMES);
      for (const { o } of ready.sort((a, b) => a.o.t - b.o.t)) if (this.keep(o)) this.start(o, out);
    });
    return out;
  }

  /** End every sounding note now (end of recording). */
  flush(): LiveEvent[] {
    const out: LiveEvent[] = [];
    for (const { o } of this.pending) if (this.keep(o)) this.start(o, out);
    this.pending = [];
    const t = this.frameTime();
    for (const m of [...this.sounding.keys()]) out.push({ type: 'off', midi: m, t });
    this.sounding.clear();
    return out;
  }

  /** Time of the latest frame: the centre of its analysis window, as for onsets. */
  private frameTime(): number { return Math.max(0, this.listener.time - FFT_SIZE / 2 / SAMPLE_RATE); }

  private strongestNear(o: NoteOnset): boolean {
    return !this.recent.some((x) => x !== o && Math.abs(x.t - o.t) <= SAME_ONSET_S
      && Math.abs(x.midi - o.midi) <= NEIGHBOUR && x.gain > o.gain);
  }

  private keep(o: NoteOnset): boolean {
    if (!this.strongestNear(o)) return false;
    if (this.recent.some((x) => Math.abs(x.t - o.t) <= SAME_ONSET_S && o.gain < CHORD_FRACTION * x.gain)) return false;
    // Overtone ghost of a (neighbourhood-kept) lower note struck with it?
    return !this.recent.some((x) => Math.abs(x.t - o.t) <= SAME_ONSET_S
      && GHOST_INTERVALS.includes(o.midi - x.midi) && o.gain < GHOST_KEEP * x.gain && this.strongestNear(x));
  }

  private start(o: NoteOnset, out: LiveEvent[]): void {
    if (this.sounding.has(o.midi)) out.push({ type: 'off', midi: o.midi, t: o.t }); // restruck
    // Velocity from onset gain (0.08..1 -> 30..120), a coarse loudness proxy.
    const velocity = Math.round(30 + 90 * Math.min(1, Math.max(0, (o.gain - ONSET_GAIN) / (1 - ONSET_GAIN))));
    out.push({ type: 'on', midi: o.midi, t: o.t, velocity });
    this.sounding.set(o.midi, { from: this.frame, peak: 0, h: 0 });
  }

  /** Frame-wise NMF over the sounding notes; notes that decayed below END_FRACTION of their peak end. */
  private ends(spec: Float32Array, t: number, out: LiveEvent[]): void {
    if (!this.sounding.size) return;
    const keys = [...this.sounding.keys()];
    const W = [...keys.map((m) => this.dict.get(m)), this.dict.noise];
    let total = 0;
    for (let b = 0; b < N_BINS; b++) total += spec[b];
    const init = Math.max(total, 1e-9) / W.length;
    const h = new Float64Array(W.length);
    keys.forEach((m, i) => (h[i] = Math.max(this.sounding.get(m)!.h, init * 1e-3)));
    h[keys.length] = Math.max(this.noiseH, init * 1e-3);
    solveActivations(spec, W, h, 20);
    this.noiseH = h[keys.length];
    keys.forEach((m, i) => {
      const s = this.sounding.get(m)!;
      s.h = h[i];
      s.peak = Math.max(s.peak, h[i]);
      if (this.frame - s.from >= MIN_FRAMES && h[i] < END_FRACTION * s.peak) {
        out.push({ type: 'off', midi: m, t });
        this.sounding.delete(m);
      }
    });
  }
}
