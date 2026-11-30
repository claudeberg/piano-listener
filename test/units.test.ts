import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RealPowerFFT } from "../src/fft.ts";
import { viterbiBackward } from "../src/decode.ts";
import { toMidi } from "../src/midi.ts";
import { resample } from "../src/resample.ts";

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url);

test("RealPowerFFT matches a direct DFT (ortho power)", () => {
  for (const n of [8, 64, 4096]) {
    const fft = new RealPowerFFT(n);
    const x = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 0.37) + ((i * 7919) % 13) / 13 - 0.5);
    const win = Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n));
    const out = new Float32Array(n / 2 + 1);
    fft.power(x, 0, win, out, 0);
    const bins = n <= 64 ? Array.from({ length: n / 2 + 1 }, (_, k) => k) : [0, 1, 2, 100, 1023, 2047, 2048];
    for (const k of bins) {
      let re = 0, im = 0;
      for (let i = 0; i < n; i++) {
        re += x[i] * win[i] * Math.cos((2 * Math.PI * k * i) / n);
        im -= x[i] * win[i] * Math.sin((2 * Math.PI * k * i) / n);
      }
      const expect = (re * re + im * im) / n;
      assert.ok(Math.abs(out[k] - expect) <= 1e-5 * Math.max(1, expect), `n=${n} k=${k}: ${out[k]} vs ${expect}`);
    }
  }
});

test("viterbiBackward reproduces transkun's decoder on random scores", () => {
  const f = JSON.parse(readFileSync(fixture("viterbi.json"), "utf8"));
  const paths = viterbiBackward(Float32Array.from(f.scoreT), f.nSym, f.T, f.start);
  assert.deepEqual(paths, f.paths);
});

test("toMidi writes a valid SMF with every note-on/off and pedal CC", () => {
  const midi = toMidi({
    notes: [
      { pitch: 60, start: 0, end: 1, velocity: 80 },
      { pitch: 64, start: 0, end: 1, velocity: 70 },
    ],
    pedals: [{ controller: 64, start: 0.5, end: 1.5, value: 127 }],
  });
  const s = Buffer.from(midi);
  assert.equal(s.subarray(0, 4).toString("latin1"), "MThd");
  assert.equal(s.readUInt16BE(12), 960);
  assert.equal(s.subarray(14, 18).toString("latin1"), "MTrk");
  assert.equal(s.readUInt32BE(18), s.length - 22);
  // walk events
  let o = 22, prevStatus = 0, noteOn = 0, noteOff = 0, cc = 0;
  const vlq = () => { let v = 0, b; do { b = s[o++]; v = (v << 7) | (b & 0x7f); } while (b & 0x80); return v; };
  while (o < s.length) {
    vlq();
    const st = s[o++];
    if (st === 0xff) { o++; const len = vlq(); o += len; continue; }
    prevStatus = st;
    const hi = prevStatus & 0xf0;
    if (hi === 0x90) noteOn++; else if (hi === 0x80) noteOff++; else if (hi === 0xb0) cc++;
    o += hi === 0xc0 ? 1 : 2;
  }
  assert.deepEqual([noteOn, noteOff, cc], [2, 2, 2]);
});

test("resample preserves an in-band sine (48 kHz -> 44.1 kHz)", () => {
  const f = 1000, fsIn = 48000, fsOut = 44100;
  const x = Float32Array.from({ length: fsIn }, (_, i) => Math.sin((2 * Math.PI * f * i) / fsIn));
  const y = resample(x, fsIn, fsOut);
  assert.equal(y.length, fsOut);
  let err = 0;
  for (let i = 2000; i < fsOut - 2000; i++) err = Math.max(err, Math.abs(y[i] - Math.sin((2 * Math.PI * f * i) / fsOut)));
  assert.ok(err < 1e-3, `max error ${err}`);
});
