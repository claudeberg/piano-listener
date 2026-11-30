import type { Transcription } from "./types.js";

/**
 * Standard MIDI File (format 0, one track) writer.
 * Timing: 960 ticks per quarter at the default 120 BPM => 1920 ticks/s (0.52 ms resolution),
 * the same resolution transkun's writeMidi uses (pretty_midi, resolution=960).
 * Program 0 (Acoustic Grand Piano), channel 0. Pedals become CC64/CC67 on (model value) / off (0).
 */
const PPQ = 960;
const TICKS_PER_SECOND = PPQ * 2; // 120 BPM

export function toMidi(t: Transcription): Uint8Array<ArrayBuffer> {
  type E = { tick: number; order: number; bytes: number[] };
  const ev: E[] = [];
  const tick = (s: number) => Math.round(s * TICKS_PER_SECOND);
  // order at equal ticks: note-off, CC-off, CC-on, note-on (releases before presses)
  for (const n of t.notes) {
    ev.push({ tick: tick(n.start), order: 3, bytes: [0x90, n.pitch, Math.max(1, Math.min(127, n.velocity))] });
    ev.push({ tick: tick(n.end), order: 0, bytes: [0x80, n.pitch, 0] });
  }
  for (const p of t.pedals) {
    ev.push({ tick: tick(p.start), order: 2, bytes: [0xb0, p.controller, Math.max(0, Math.min(127, p.value))] });
    ev.push({ tick: tick(p.end), order: 1, bytes: [0xb0, p.controller, 0] });
  }
  ev.sort((a, b) => a.tick - b.tick || a.order - b.order);

  const track: number[] = [];
  const vlq = (v: number) => {
    const s = [v & 0x7f];
    while ((v >>= 7)) s.unshift((v & 0x7f) | 0x80);
    track.push(...s);
  };
  vlq(0);
  track.push(0xff, 0x51, 0x03, 0x07, 0xa1, 0x20); // tempo 500000 us/quarter = 120 BPM
  vlq(0);
  track.push(0xc0, 0x00); // program change: Acoustic Grand Piano
  let prev = 0;
  for (const e of ev) {
    vlq(e.tick - prev);
    prev = e.tick;
    track.push(...e.bytes);
  }
  vlq(0);
  track.push(0xff, 0x2f, 0x00);

  const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, (PPQ >> 8) & 0xff, PPQ & 0xff];
  const len = track.length;
  const trk = [0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 0xff, (len >>> 16) & 0xff, (len >>> 8) & 0xff, len & 0xff];
  return Uint8Array.from([...header, ...trk, ...track]);
}
