/**
 * Realtime model vs the reference re-implementation of online_amt's streaming loop
 * (tools/online_amt_ref.py): per-hop key states on the 16 kHz chord fixture
 * (933 hops, chords of 6-10 notes). Fixture states produced by:
 *   python3 -I tools/online_amt_ref.py model-180000.pt test/fixtures/stress.16k.wav out.npz
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RealtimeTranscriber, type NoteEvent } from "../src/realtime.ts";
import { loadRealtimeAssets, decodeWav } from "../src/node.ts";

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url);

test("per-hop key states match the reference; chunking does not change events", async () => {
  const audio = decodeWav(new Uint8Array(readFileSync(fixture("stress.16k.wav"))));
  assert.equal(audio.sampleRate, 16000);
  const x = audio.channels[0];
  const ref = new Int8Array(readFileSync(fixture("stress.16k.states.i8")));
  const nHops = ref.length / 88;

  // online_amt's processing (no automatic gain) is what the reference states come from
  const tr = await RealtimeTranscriber.create(await loadRealtimeAssets(), { autoGain: false });
  const s = tr.stream(16000);
  const byHop: NoteEvent[] = [];
  let mismatchedHops = 0, mismatchedKeys = 0, firstMismatch = -1;
  const t0 = performance.now();
  for (let i = 0; i < nHops; i++) {
    byHop.push(...(await s.push(x.subarray(i * 512, (i + 1) * 512))));
    let bad = 0;
    for (let k = 0; k < 88; k++) if (s.states[k] !== ref[i * 88 + k]) bad++;
    if (bad) {
      mismatchedHops++;
      mismatchedKeys += bad;
      if (firstMismatch < 0) firstMismatch = i;
    }
  }
  const msPerHop = (performance.now() - t0) / nHops;
  console.log(`hops ${nHops}, mismatched hops ${mismatchedHops} (keys ${mismatchedKeys}, first ${firstMismatch}), ${msPerHop.toFixed(2)} ms/hop`);
  // ORT-WASM vs PyTorch float differences can flip a near-tied argmax, and the model feeds its
  // own states back, so allow a handful of hops rather than demanding bit-equality.
  assert.ok(mismatchedHops <= 5, `mismatched hops ${mismatchedHops}`);

  // same audio in irregular chunks (as from a microphone) must give the same events
  const s2 = tr.stream(16000);
  const chunked: NoteEvent[] = [];
  for (let o = 0, k = 0; o < nHops * 512; k++) {
    const n = [128, 700, 3, 2048, 511][k % 5];
    chunked.push(...(await s2.push(x.subarray(o, Math.min(o + n, nHops * 512)))));
    o += n;
  }
  assert.deepEqual(chunked, byHop);
  await tr.dispose();
});

test("automatic gain: chunking does not change events", async () => {
  const x = decodeWav(new Uint8Array(readFileSync(fixture("stress.16k.wav")))).channels[0].subarray(0, 16000 * 20);
  const tr = await RealtimeTranscriber.create(await loadRealtimeAssets());
  const a = tr.stream(16000), b = tr.stream(16000);
  const ea: NoteEvent[] = [], eb: NoteEvent[] = [];
  for (let o = 0; o < x.length; o += 512) ea.push(...(await a.push(x.subarray(o, o + 512))));
  for (let o = 0, k = 0; o < x.length; k++) {
    const n = [128, 700, 3, 2048, 511][k % 5];
    eb.push(...(await b.push(x.subarray(o, Math.min(o + n, x.length)))));
    o += n;
  }
  assert.deepEqual(eb, ea);
  assert.ok(ea.length > 0);
});
