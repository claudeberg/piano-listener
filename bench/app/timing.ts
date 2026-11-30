import type { PracticeSession } from './practice.js';

// Song clock for practice: where the hit line (the keyboard edge) is in the
// song, in beats, and how presses are judged against it.
//
// The clock runs at tempo. What happens when the player is early or late
// is chosen by the player (TimingOptions); nothing here forces a style.

/** A press of a note of the current step before its timing window opens. */
export type EarlyPress = 'nothing' | 'catchup' | 'miss';
/** The current step reaches the keys without being played. */
export type LatePress = 'wait' | 'wait1' | 'miss';
/** How a counted note was timed, relative to the window. */
export type Timing = 'early' | 'ontime' | 'late';

export interface TimingOptions {
  /** nothing: ignored. catchup: counts, notes speed up to meet it. miss: the step is missed. */
  early: EarlyPress;
  /** wait: stop until played. wait1: stop up to 1 beat, then missed. miss: never stop; missed once the window has passed. */
  late: LatePress;
  /** Half-width of the timing window, seconds: a press within ±windowS of the note's arrival is on time. */
  windowS: number;
  /** Tempo factor, 0.5..2. */
  speed: number;
}

export const DEFAULT_TIMING: TimingOptions = { early: 'nothing', late: 'wait', windowS: 0.2, speed: 1 };
export const WINDOW_CHOICES = [0.1, 0.2, 0.4] as const; // Tight, Normal (Synthesia's default ±0.2 s), Loose
export const SPEED_MIN = 0.5;
export const SPEED_MAX = 2;

/**
 * Catch-up (early press = catchup only): after a step is played early, the
 * clock still rolls at tempo over the played step's length, and only the
 * distance left over from playing early is caught up: CATCH_UP_PER_S x the
 * excess is added to the speed (beats/s per beat), so the excess decays with
 * a ~1/CATCH_UP_PER_S s time constant. Speed is continuous: no jumps.
 */
const CATCH_UP_PER_S = 4;
/** Bars of empty lead-in before the first note, so the song rolls in. */
export const LEAD_IN_BARS = 1;
/** Bars that roll past after the last note, so it leaves the screen. */
export const ROLL_OUT_BARS = 2;

/** What the gate tells the session to do with a correct key. */
export type GateVerdict = { action: 'accept'; timing: Timing } | { action: 'ignore' } | { action: 'miss' };

export interface TimingStats { early: number; ontime: number; late: number; missed: number }

export class Conductor {
  /** Hit-line position in beats. */
  beat = 0;
  /** Calibration takes every strike: no misses, no early rule. */
  lenient = false;
  readonly stats: TimingStats = { early: 0, ontime: 0, late: 0, missed: 0 };
  /** When the current step reached the keys (now() seconds), or null while it is still coming. */
  private heldSince: number | null = null;
  private allowedLag = 0;       // catch-up: beats the clock may trail the step at plain tempo
  private stepStart = 0;        // start of the step the clock is heading for

  constructor(
    private readonly session: PracticeSession,
    private readonly bpm: number,
    private readonly beatsPerBar: number,
    public options: TimingOptions,
    private readonly onMiss: (midis: number[]) => void = () => {},
    /**
     * Wall clock in seconds. Waiting is timed with it, not with ticks: while
     * a step waits forever nothing moves, so no frames run.
     */
    private readonly now: () => number = () => performance.now() / 1000,
  ) {
    this.restart();
  }

  get beatsPerS(): number { return (this.bpm / 60) * this.options.speed; }

  /** Where the last note ends (beats). */
  get end(): number {
    const last = this.session.steps.at(-1);
    return last ? Math.max(...last.events.map((e) => e.start + e.dur)) : 0;
  }

  /** True once every step is played and the last note has run its length at tempo. */
  get over(): boolean { return this.session.finished && this.beat >= this.end - 1e-6; }

  /** Start of the current step, or where the roll-out ends once the song is finished. */
  private target(): number {
    const s = this.session.current;
    if (s) return s.start;
    return this.end + ROLL_OUT_BARS * this.beatsPerBar;
  }

  restart(): void {
    Object.assign(this.stats, { early: 0, ontime: 0, late: 0, missed: 0 });
    this.stepStart = this.target();
    this.allowedLag = LEAD_IN_BARS * this.beatsPerBar;
    this.beat = this.stepStart - this.allowedLag;
    this.heldSince = null;
  }

  /** True while the player drags the notes: the clock stands still. */
  private scrubbing = false;

  /** Start dragging the notes: the clock stops and the position follows the finger. */
  scrubStart(): void { this.scrubbing = true; }

  /** Drag the notes to song position `beat` (clamped to the lead-in .. the end). */
  scrubTo(beat: number): void {
    const first = this.session.steps[0]?.start ?? 0;
    const last = this.session.steps.at(-1)?.start ?? 0;
    this.beat = Math.max(first - LEAD_IN_BARS * this.beatsPerBar, Math.min(last, beat));
    // The next notes to play follow the scroll, so the keys and colours do not jump on release.
    const i = this.session.steps.findIndex((s) => s.start >= this.beat - 1e-6);
    const at = i < 0 ? this.session.steps.length : i;
    if (at !== this.session.position) this.session.seek(at);
  }

  /**
   * Let go: practice continues from the first step at or after the keys,
   * rolling to it at tempo. Counts so far are kept.
   */
  scrubEnd(): void {
    this.scrubbing = false;
    this.stepStart = this.target();
    this.allowedLag = Math.max(0, this.stepStart - this.beat);
    this.heldSince = null;
  }

  /** True while the picture can change without input (rolling, or a timed wait running). */
  get moving(): boolean {
    if (this.scrubbing) return true; // the finger or wheel moves it: keep drawing every frame
    if (this.beat < this.target()) return true;
    if (this.session.finished) return false;
    return !this.lenient && this.options.late !== 'wait';
  }

  /** Advance dt seconds. */
  tick(dt: number): void {
    if (this.scrubbing) return;
    this.syncStep();
    const target = this.target();
    const late = this.lenient ? 'wait' : this.options.late;
    if (this.beat < target) {
      const lag = this.options.early === 'catchup' && !this.lenient ? this.allowedLag : Infinity;
      this.beat = rollTowards(this.beat, target, this.beatsPerS, dt, lag);
      if (this.beat >= target && !this.session.finished) this.heldSince = this.now();
      return;
    }
    if (this.session.finished) return;
    if (late === 'miss') {
      // Never stop: roll past the step; it is missed once its window has closed.
      this.beat += this.beatsPerS * dt;
      while (!this.session.finished && this.beat - this.session.current!.start > this.options.windowS * this.beatsPerS) {
        this.miss();
      }
      return;
    }
    this.beat = target;
    this.heldSince ??= this.now();
    if (late === 'wait1' && this.heldS >= 1 / this.beatsPerS) this.miss();
  }

  /**
   * Judge a press of a correct key now. latencyS: how long ago it really
   * happened (the microphone hears notes after a detection delay).
   */
  gate(latencyS = 0): GateVerdict {
    if (this.lenient) return { action: 'accept', timing: 'ontime' };
    this.syncStep(); // the previous note of a quick run may have moved the step since the last frame
    const s = this.session.current;
    if (!s) return { action: 'ignore' };
    // Seconds until the step reaches the keys at the moment of the press: > 0 early, < 0 late.
    const ahead = (s.start - this.beat) / this.beatsPerS - this.heldS + latencyS;
    const w = this.options.windowS;
    if (ahead > w) {
      if (this.options.early === 'nothing') return { action: 'ignore' };
      if (this.options.early === 'miss') return { action: 'miss' };
      return { action: 'accept', timing: 'early' };
    }
    return { action: 'accept', timing: ahead < -w ? 'late' : 'ontime' };
  }

  /** Seconds the current step has waited at the keys. */
  private get heldS(): number { return this.heldSince === null ? 0 : this.now() - this.heldSince; }

  /** Count a note the session accepted. */
  record(timing: Timing): void { this.stats[timing]++; }

  /** Skip the current step as missed. */
  miss(): void {
    const midis = this.session.remaining;
    this.stats.missed += midis.length;
    this.session.skip();
    this.onMiss(midis);
    this.syncStep();
  }

  /** The session moved to another step (played, skipped or restarted). */
  private syncStep(): void {
    const t = this.target();
    if (t === this.stepStart) return;
    if (t < this.stepStart) { this.restart(); return; }
    this.allowedLag = t - this.stepStart; // catch-up: roll the played step's length at tempo
    this.stepStart = t;
    this.heldSince = null;
  }
}

/**
 * Advance a position by dt seconds towards `target` (never past it): at
 * tempo, plus catch-up on any distance beyond allowedLag.
 */
export function rollTowards(beat: number, target: number, beatsPerS: number, dt: number, allowedLag: number): number {
  const gap = target - beat;
  if (gap <= 0) return target;
  const speed = beatsPerS + Math.max(0, gap - allowedLag) * CATCH_UP_PER_S;
  return Math.min(target, beat + speed * dt);
}
