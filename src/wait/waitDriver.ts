import type { NoteOnset } from '../nmf/noteDetector.js';
import type { PracticeSession, PlayResult } from './practice.js';
import type { Timing } from './timing.js';

/**
 * Score-informed wait mode: decides which notes to model each frame and turns
 * detected onsets into practice-session moves.
 *
 * Candidates = notes of the last RECENT_STEPS steps (may still ring, so their
 * energy is explained by them rather than misattributed) + the current step +
 * the next AHEAD_STEPS steps + likely mistakes around each of those
 * (neighbouring keys and octaves). The set must change slowly: a note that
 * enters it without activation history jumps from 0 to its full share, which
 * the detector would read as a strike (measured: +37 dB on merely ringing
 * notes when they were added at a step change).
 *
 * An onset of a needed note counts if its gain >= CREDIT_GAIN. An onset of
 * another note is a mistake only if its gain >= WRONG_GAIN and it is not an
 * octave / octave+fifth / two-octave relative of a needed or recent note
 * (NMF can split one note's energy onto such relatives).
 * Thresholds from noteDetector.ts measurements: struck notes peak gain
 * p1 = 0.083 (re-strikes) / 0.181 (new); ringing notes at onsets p99 = 0.14.
 *
 * Neighbourhood rule: at one onset a note only counts (as right or wrong) if
 * no other note within NEIGHBOUR semitones has more gain, unless both are
 * needed in this step (a chord with adjacent keys). Bass gain spills onto adjacent
 * keys (measured: C3 55 % with B2 41 %, C#3 22 %), because below ~250 Hz a
 * semitone is narrower than an FFT bin; the struck key stays the largest.
 *
 * Octave rule: when a note is credited and the same step also needs the note
 * one or two octaves above it, that note is credited too. Struck together,
 * the upper note's partials are a subset of the lower's and its gain is
 * absorbed by the lower note (seen: C3+C4 at 10x noise, C4 never reported),
 * so it cannot be confirmed from the spectrum. Known limit: playing only the
 * lower note of such an octave is accepted.
 */
const RECENT_STEPS = 3;
const AHEAD_STEPS = 2;
const MISTAKE_OFFSETS = [-2, -1, 1, 2];
export const CREDIT_GAIN = 0.08;
export const WRONG_GAIN = 0.2;
const RELATED = new Set([0, 12, 19, 24]);
const NEIGHBOUR = 2;
/** Onsets this close in time (s) belong to the same strike. */
const SAME_ONSET_S = 0.03;

export interface DriverMove {
  midi: number;
  t: number;
  result: PlayResult;
  /** How a counted note was timed (only with timing rules). */
  timing?: Timing | null;
}

/** Called with notes the score confirms were struck at time t, so templates can adapt. */
export type Learn = (notes: readonly number[], t: number, others: readonly number[], rate: number) => void;

/** Template learning rate for notes confirmed during normal play. */
const ONLINE_RATE = 0.1;

/**
 * Spill rule: at one onset, a note that is not needed is a mistake only if its gain is at least
 * WRONG_VS_RIGHT x the gain of the strongest needed note struck with it. Through a small speaker
 * and a room the struck note no longer matches its template and NMF hands part of it to
 * neighbouring candidates (measured, bench/waitmode.mts: needed note 0.53-0.78 with a spurious
 * neighbour at 0.20-0.47, 1.4-3x weaker). A wrong key actually played is the strongest note at
 * its onset, or close to it. Trade-off: a soft wrong key pressed together with a loud right key
 * is not counted.
 */
export const WRONG_VS_RIGHT = 0.75;
/**
 * A note that is not needed is a mistake only if its onset raised the level by at least this
 * much (NoteOnset.riseDb). Measured (bench/waitmode.mts): wrong keys actually struck rose 25.7
 * and 41.9 dB; the false mistakes left after the spill rule were flux "onsets" in the reverb
 * tail of a held note, at -1.7 to -0.7 dB, with one note's gain 0.20-0.26 from template mismatch.
 */
export const MIN_WRONG_RISE_DB = 3;

/** The two mistake rules added in piano-listener (both on by default; off = piano-trainer's original). */
export interface WaitDriverOptions {
  /** WRONG_VS_RIGHT spill rule */
  spillRule?: boolean;
  /** MIN_WRONG_RISE_DB level-rise check */
  riseCheck?: boolean;
}

export class WaitDriver {
  /** Keys credited per strike time: one strike credits a key at most once (the octave rule may already have). */
  private credited: { midi: number; t: number }[] = [];

  constructor(
    public session: PracticeSession,
    private readonly learn?: Learn,
    private readonly opts: WaitDriverOptions = {},
  ) {}

  private recent(): number[] {
    const s = this.session;
    return s.steps
      .slice(Math.max(0, s.position - RECENT_STEPS), s.position + 1)
      .flatMap((st) => st.events.map((e) => e.midi));
  }

  candidates(): number[] {
    const s = this.session;
    const window = s.steps
      .slice(Math.max(0, s.position - RECENT_STEPS), s.position + 1 + AHEAD_STEPS)
      .flatMap((st) => st.events.map((e) => e.midi));
    const set = new Set<number>(window);
    for (const n of window) for (const d of MISTAKE_OFFSETS) set.add(n + d);
    return [...set];
  }

  /**
   * now: the listener's current time (s, same clock as onset t). A note is
   * judged as struck at its onset, now - t seconds before it was detected.
   */
  feed(onsets: readonly NoteOnset[], now?: number): DriverMove[] {
    const moves: DriverMove[] = [];
    const play = (midi: number, t: number) => {
      const result = this.session.play(midi, now === undefined ? 0 : Math.max(0, now - t));
      moves.push({ midi, t, result, timing: this.session.lastTiming });
      return result;
    };
    const latest = onsets.reduce((t, o) => Math.max(t, o.t), -Infinity);
    this.credited = this.credited.filter((c) => latest - c.t <= 1);
    for (const o of onsets) {
      const s = this.session;
      if (s.finished) break;
      const stepNotes = s.current?.events.map((e) => e.midi) ?? [];
      const outranked = onsets.some((x) =>
        x !== o && Math.abs(x.t - o.t) <= SAME_ONSET_S && Math.abs(x.midi - o.midi) <= NEIGHBOUR &&
        x.gain > o.gain && !(stepNotes.includes(x.midi) && stepNotes.includes(o.midi)));
      if (outranked) continue;
      if (this.credited.some((c) => c.midi === o.midi && Math.abs(c.t - o.t) <= SAME_ONSET_S)) continue;
      if (s.remaining.includes(o.midi)) {
        if (o.gain >= CREDIT_GAIN) {
          const uppers = s.remaining.filter((m) => m === o.midi + 12 || m === o.midi + 24);
          play(o.midi, o.t);
          this.credited.push({ midi: o.midi, t: o.t });
          for (const u of uppers) {
            if (s.finished || !s.remaining.includes(u)) continue;
            play(u, o.t);
            this.credited.push({ midi: u, t: o.t });
          }
          this.learn?.([o.midi], o.t, this.recent(), ONLINE_RATE);
        }
        continue;
      }
      if (o.gain < WRONG_GAIN || o.fallback) continue; // a fallback onset may credit a note, never count a mistake
      if ((this.opts.riseCheck ?? true) && (o.riseDb ?? Infinity) < MIN_WRONG_RISE_DB) continue;
      const right = onsets
        .filter((x) => Math.abs(x.t - o.t) <= SAME_ONSET_S &&
          (s.remaining.includes(x.midi) || this.credited.some((c) => c.midi === x.midi && Math.abs(c.t - x.t) <= SAME_ONSET_S)))
        .reduce((g, x) => Math.max(g, x.gain), 0);
      if ((this.opts.spillRule ?? true) && o.gain < WRONG_VS_RIGHT * right) continue;
      const related = [...s.remaining, ...this.recent()].some((n) => RELATED.has(Math.abs(n - o.midi)));
      if (related) continue;
      play(o.midi, o.t);
    }
    return moves;
  }
}

/**
 * Calibration pass: the player plays the shown notes and every strike is
 * taken as the current step (no judging). Each step's notes are learned
 * from the spectrum right after the strike, adapting the templates to this
 * piano and microphone. Rate 1/(k+1) for the k-th observation of a note
 * (k = 1 counts the default template), floored at MIN_CAL_RATE.
 */
const MIN_CAL_RATE = 0.25;
/** Onsets this soon after a step was taken belong to the same strike (other hand). */
const SAME_STRIKE_S = 0.08;

export class CalibrationDriver {
  private seen = new Map<number, number>();
  private lastTakenAt = -Infinity;

  constructor(public session: PracticeSession, private readonly learn: Learn) {}

  candidates(): number[] {
    const s = this.session;
    const notes = s.steps.slice(Math.max(0, s.position - 3), s.position + 3).flatMap((st) => st.events.map((e) => e.midi));
    return [...new Set(notes)];
  }

  feed(onsets: readonly { midi: number; t: number }[]): DriverMove[] {
    const moves: DriverMove[] = [];
    for (const o of onsets) {
      const s = this.session;
      if (s.finished || o.t - this.lastTakenAt < SAME_STRIKE_S) continue;
      const notes = [...s.remaining];
      const prev = s.steps.slice(Math.max(0, s.position - 2), s.position).flatMap((st) => st.events.map((e) => e.midi));
      for (const m of notes) {
        const k = (this.seen.get(m) ?? 0) + 1;
        this.seen.set(m, k);
        this.learn([m], o.t, [...notes.filter((x) => x !== m), ...prev], Math.max(MIN_CAL_RATE, 1 / (k + 1)));
        moves.push({ midi: m, t: o.t, result: s.play(m) });
      }
      this.lastTakenAt = o.t;
    }
    return moves;
  }
}
