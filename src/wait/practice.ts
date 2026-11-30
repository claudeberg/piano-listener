import type { Step } from './music/score.js';
import type { GateVerdict, Timing } from './timing.js';

// Wait-mode practice: holds the current step and advances only when every
// note of that step has been played (in any order).

export type PlayResult =
  | 'partial'  // a right note; more notes in this step remain
  | 'step'     // the step is complete; moved to the next one
  | 'done'     // the last step is complete
  | 'repeat'   // a note of this step that was already played
  | 'wrong'
  | 'missed'   // a right note pressed too early with "early press: miss": the step was skipped
  | 'ignored'; // song already finished, or a right note pressed too early with "early press: nothing"

/** Timing rules applied to right notes (see Conductor). */
export interface PlayGate {
  gate(latencyS: number): GateVerdict;
  record(timing: Timing): void;
  miss(): void;
}

export interface PracticeOptions {
  /** Accept the right note name in any octave. */
  ignoreOctave: boolean;
}

export class PracticeSession {
  private index = 0;
  private mistakeCount = 0;
  private played = new Set<number>(); // MIDI notes of the current step already satisfied
  /** Timing rules; without one every right note counts whenever it is pressed. */
  timing: PlayGate | null = null;
  /** How the last counted note was timed (null without timing rules). */
  lastTiming: Timing | null = null;

  /** An empty session (a new song, or no notes for the chosen hand) is finished from the start. */
  constructor(readonly steps: readonly Step[], public options: PracticeOptions) {}

  get position(): number { return this.index; }
  get mistakes(): number { return this.mistakeCount; }
  get finished(): boolean { return this.index >= this.steps.length; }
  get current(): Step | null { return this.finished ? null : this.steps[this.index]; }

  /** Notes of the current step still to be played. */
  get remaining(): number[] {
    const s = this.current;
    return s ? s.events.map((e) => e.midi).filter((m) => !this.played.has(m)) : [];
  }

  isPlayed(midi: number): boolean { return this.played.has(midi); }

  /** latencyS: how long ago the press really happened (microphone detection delay). */
  play(midi: number, latencyS = 0): PlayResult {
    this.lastTiming = null;
    const step = this.current;
    if (!step) return 'ignored';
    // Prefer an unplayed match: with "any octave", C3 and C4 in one step
    // must both be satisfiable by pressing C twice.
    const candidates = step.events.filter((e) => this.matches(midi, e.midi));
    const match = candidates.find((e) => !this.played.has(e.midi)) ?? candidates[0];
    if (!match) {
      this.mistakeCount++;
      return 'wrong';
    }
    if (this.played.has(match.midi)) return 'repeat';
    if (this.timing) {
      const v = this.timing.gate(latencyS);
      if (v.action === 'ignore') return 'ignored';
      if (v.action === 'miss') { this.timing.miss(); return 'missed'; }
      this.timing.record(v.timing);
      this.lastTiming = v.timing;
    }
    this.played.add(match.midi);
    if (this.remaining.length > 0) return 'partial';
    this.index++;
    this.played.clear();
    return this.finished ? 'done' : 'step';
  }

  /** Continue from step `index` (clamped), nothing of it played. Mistakes are kept. */
  seek(index: number): void {
    this.index = Math.max(0, Math.min(this.steps.length, index));
    this.played.clear();
  }

  /** Move past the current step without playing it (a missed step). */
  skip(): void {
    if (this.finished) return;
    this.index++;
    this.played.clear();
  }

  restart(): void {
    this.index = 0;
    this.mistakeCount = 0;
    this.played.clear();
  }

  private matches(played: number, expected: number): boolean {
    return this.options.ignoreOctave
      ? ((played - expected) % 12 + 12) % 12 === 0
      : played === expected;
  }
}
