/**
 * End-to-end regression: transcribe test/fixtures/stress.wav (213 ground-truth notes, chords of
 * 6-10 notes, rendered with FluidR3 GM piano) and compare with the Python Transkun 2.0 output
 * (fixtures/stress.ref.json, produced by tools/run_ref.py). Takes about a minute on 2 cores.
 * Set SKIP_E2E=1 to skip.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { PianoTranscriber } from "../src/transcriber.ts";
import { loadAssets, decodeWav } from "../src/node.ts";

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url);

test("matches the PyTorch reference note-for-note", { skip: !!process.env.SKIP_E2E, timeout: 15 * 60_000 }, async () => {
  const audio = decodeWav(new Uint8Array(readFileSync(fixture("stress.wav"))));
  assert.equal(audio.channels.length, 2);
  const tr = await PianoTranscriber.create(await loadAssets(), { numThreads: availableParallelism() });
  const { notes, pedals } = await tr.transcribe(audio);
  await tr.dispose();

  const ref = JSON.parse(readFileSync(fixture("stress.ref.json"), "utf8")) as Array<{ pitch: number; start: number; end: number; velocity: number }>;
  const refNotes = ref.filter((n) => n.pitch > 0);
  assert.equal(notes.length, refNotes.length, "note count");
  assert.equal(pedals.length, ref.length - refNotes.length, "pedal count");
  const key = (a: { pitch: number; start: number }, b: { pitch: number; start: number }) => a.pitch - b.pitch || a.start - b.start;
  const a = [...notes].sort(key), b = [...refNotes].sort(key);
  for (let i = 0; i < a.length; i++) {
    assert.equal(a[i].pitch, b[i].pitch);
    // tolerances: ORT-WASM vs PyTorch float differences only (measured max 2.7e-5 s, velocity 0)
    assert.ok(Math.abs(a[i].start - b[i].start) < 1e-3, `onset ${a[i].start} vs ${b[i].start}`);
    assert.ok(Math.abs(a[i].end - b[i].end) < 1e-3, `offset ${a[i].end} vs ${b[i].end}`);
    assert.ok(Math.abs(a[i].velocity - b[i].velocity) <= 1, `velocity ${a[i].velocity} vs ${b[i].velocity}`);
  }

  // polyphony actually exercised: at least one instant with >= 8 notes sounding
  const ev = notes.flatMap((n) => [[n.start, 1], [n.end, -1]] as const).sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  let cur = 0, max = 0;
  for (const [, d] of ev) max = Math.max(max, (cur += d));
  assert.ok(max >= 8, `max polyphony ${max}`);
});
