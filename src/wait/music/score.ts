import { nameToMidi } from './notes.js';

export type Hand = 'L' | 'R';

export interface NoteEvent {
  midi: number;
  /** Start time in beats from the beginning of the song. */
  start: number;
  /** Length in beats. */
  dur: number;
  hand: Hand;
}

/** Notes that must be played together before the song moves on. */
export interface Step {
  start: number;
  events: NoteEvent[];
}

/**
 * Parse one voice. Tokens are separated by whitespace:
 *   C4        a note lasting 1 beat
 *   E4:1.5    a note lasting 1.5 beats
 *   C3+G3:2   notes struck together (same duration)
 *   r:0.5     a rest
 *   |         a bar line (checked by validateBars, ignored for timing)
 */
export function parseVoice(src: string, hand: Hand): NoteEvent[] {
  const events: NoteEvent[] = [];
  let t = 0;
  for (const tok of src.split(/\s+/).filter(Boolean)) {
    if (tok === '|') continue;
    const [pitches, durStr] = tok.split(':');
    const dur = durStr === undefined ? 1 : Number(durStr);
    if (!(dur > 0)) throw new Error(`Bad duration in "${tok}"`);
    if (pitches !== 'r') {
      for (const p of pitches.split('+')) events.push({ midi: nameToMidi(p), start: t, dur, hand });
    }
    t += dur;
  }
  return events;
}

/** Durations of each bar in a voice, in beats (for validation). */
export function barLengths(src: string): number[] {
  return src.split('|').map((bar) =>
    bar.split(/\s+/).filter(Boolean).reduce((sum, tok) => {
      const d = tok.split(':')[1];
      return sum + (d === undefined ? 1 : Number(d));
    }, 0),
  );
}

/** Group events into steps by start time, keeping only the selected hands. */
export function buildSteps(events: readonly NoteEvent[], hands: ReadonlySet<Hand>): Step[] {
  const byStart = new Map<number, NoteEvent[]>();
  for (const e of events) {
    if (!hands.has(e.hand)) continue;
    const list = byStart.get(e.start) ?? [];
    // The same key twice in one step (both hands on one note) is one press.
    if (!list.some((x) => x.midi === e.midi)) list.push(e);
    byStart.set(e.start, list);
  }
  return [...byStart.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([start, evs]) => ({ start, events: evs.sort((a, b) => a.midi - b.midi) }));
}
