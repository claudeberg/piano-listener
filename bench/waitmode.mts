/**
 * Wait-mode benchmark: piano-trainer's listening scenarios (tests/listen.real.test.ts and
 * tests/listen.room.test.ts in claudeberg/piano-trainer), run through its PracticeSession and
 * WaitDriver with a swappable detector. A scenario passes when the outcome matches what the app
 * needs (song completed with no false mistakes; negatives rejected; noise produces nothing).
 *
 * Usage: npx tsx bench/waitmode.mts [detector ...] [--only <scenario substring>]
 *        DEBUG_WRONG=1 logs every false mistake.                (needs `npm run fixtures`)
 */
import { SAMPLE_RATE } from "../src/nmf/spectrum.js";
import { WaitDriver } from "../src/wait/waitDriver.js";
import { PracticeSession } from "../src/wait/practice.js";
import { buildSteps, parseVoice, type Hand, type NoteEvent } from "../src/wait/music/score.js";
import { SONGS } from "../src/wait/music/songs.js";
import { nameToMidi } from "../src/wait/music/notes.js";
import { haveFixtures, SalamanderPiano, type RealStrike } from "./real.js";
import * as H from "./listen.room.helpers.js";
import { detectors, type Detector, type Calibration } from "./detectors.js";

if (!haveFixtures) throw new Error("run `npm run fixtures` first");
const SR = SAMPLE_RATE; // scenarios are rendered at 22050 Hz, as in piano-trainer's tests
/** Extra takes of each speaker-and-room scenario (different timing and room noise). */
const EXTRA_TAKES = 4;

/** Feeds audio (at `rate`) in AudioWorklet-sized chunks through a detector into the wait driver. */
async function listen(det: Detector, events: NoteEvent[], hands: Set<Hand>, audio: Float32Array, rate = SR, calibration?: Calibration) {
  const session = new PracticeSession(buildSteps(events, hands), { ignoreOctave: false });
  const driver = new WaitDriver(session, undefined, det.driver);
  const d = await det.create(rate, calibration);
  const latencies: number[] = [];
  const CHUNK = 128; // AudioWorklet render quantum
  for (let i = 0; i < audio.length; i += CHUNK) {
    const onsets = await d.push(audio.subarray(i, i + CHUNK), () => driver.candidates());
    const expected = session.remaining.join(" ");
    for (const m of driver.feed(onsets)) {
      if (m.result !== "wrong") latencies.push(d.time - m.t);
      else if (process.env.DEBUG_WRONG) {
        const o = onsets.find((x) => x.midi === m.midi && x.t === m.t);
        const same = onsets.filter((x) => Math.abs(x.t - m.t) <= 0.03).sort((a, b) => b.gain - a.gain);
        console.log(`  wrong ${m.midi} at ${m.t.toFixed(2)} s, gain ${o?.gain.toFixed(3)}, rise ${o?.riseDb?.toFixed(1)} dB${o?.fallback ? " (fallback)" : ""}, step needs ${expected} [${d.debug?.() ?? ""}]; onset: ${same.map((x) => `${x.midi}:${x.gain.toFixed(2)}`).join(" ")}`);
      }
    }
  }
  return { pos: session.position, total: session.steps.length, mistakes: session.mistakes, latencies };
}

function performance(songId: string, hands: Set<Hand>, bpm: number, jitterMs: number, seed = 7) {
  const song = SONGS.find((s) => s.id === songId)!;
  const beat = 60 / bpm;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const strikes: RealStrike[] = song.events.filter((e) => hands.has(e.hand)).map((e) => ({
    midi: e.midi,
    at: 0.6 + e.start * beat + (jitterMs / 1000) * rnd(),
    until: 0.6 + (e.start + e.dur) * beat - 0.03,
    gain: (e.hand === "L" ? 0.2 : 0.3) * (0.8 + 0.2 * rnd()),
  }));
  return { events: song.events, strikes };
}

interface Scenario {
  name: string;
  /** "complete": pos == total and no mistakes; or exact expected outcome */
  run(det: Detector): Promise<{ ok: boolean; detail: string; latencies?: number[] }>;
}

const piano = new SalamanderPiano(SR);
const render = (strikes: RealStrike[], noise?: number) => piano.render(strikes, Math.max(...strikes.map((s) => s.until)) + 1, { noise });
const both = new Set<Hand>(["L", "R"]);
const right = new Set<Hand>(["R"]);
const n = nameToMidi;
const ev = (rh: string, lh = "r:100") => [...parseVoice(rh, "R"), ...parseVoice(lh, "L")];
const complete = (r: { pos: number; total: number; mistakes: number; latencies: number[] }) => ({
  ok: r.pos === r.total && r.mistakes === 0,
  detail: `${r.pos}/${r.total} steps, ${r.mistakes} mistakes`,
  latencies: r.latencies,
});
/** Only the position is required (as in piano-trainer's chord tests: a wrong chord note may count as a mistake). */
const stays = (r: { pos: number; mistakes: number }, pos: number) => ({
  ok: r.pos === pos,
  detail: `pos ${r.pos} (want ${pos}), mistakes ${r.mistakes}`,
});
const exact = (r: { pos: number; mistakes: number }, pos: number, mistakes: number) => ({
  ok: r.pos === pos && r.mistakes === mistakes,
  detail: `pos ${r.pos} (want ${pos}), mistakes ${r.mistakes} (want ${mistakes})`,
});

const scenarios: Scenario[] = [
  ...SONGS.map((song) => ({
    name: `${song.id}: both hands, ±25 ms`,
    run: async (d: Detector) => {
      const p = performance(song.id, both, song.id === "fur-elise" ? 110 : 80, 25);
      return complete(await listen(d, p.events, both, render(p.strikes)));
    },
  })),
  { name: "fur-elise RH 140 BPM (repeats 214 ms apart)", run: async (d) => {
    const p = performance("fur-elise", right, 140, 10);
    return complete(await listen(d, p.events, right, render(p.strikes)));
  } },
  { name: "twinkle, noise 10x", run: async (d) => {
    const p = performance("twinkle", both, 80, 25);
    return complete(await listen(d, p.events, both, render(p.strikes, 0.02)));
  } },
  { name: "ode-to-joy, 48 kHz microphone chain", run: async (d) => {
    const p = performance("ode-to-joy", both, 80, 25);
    const mic = new SalamanderPiano(48000).render(p.strikes, Math.max(...p.strikes.map((s) => s.until)) + 1);
    return complete(await listen(d, p.events, both, mic, 48000));
  } },
  { name: "wrong note (F#4 for E4) is a mistake", run: async (d) =>
    exact(await listen(d, ev("C4:2 E4:2"), both, render([{ midi: n("C4"), at: 0.5, until: 1.4 }, { midi: n("F#4"), at: 1.5, until: 2.5 }])), 1, 1) },
  { name: "chord missing its LH note does not advance", run: async (d) =>
    stays(await listen(d, ev("E4:2 F4:2", "C3:2 r:2"), both, render([{ midi: n("E4"), at: 0.5, until: 2 }])), 0) },
  { name: "chord with LH a semitone off does not advance", run: async (d) =>
    stays(await listen(d, ev("E4:2 F4:2", "C3:2 r:2"), both, render([
      { midi: n("E4"), at: 0.5, until: 2 }, { midi: n("C#3"), at: 0.5, until: 2, gain: 0.2 }])), 0) },
  { name: "held note does not count again", run: async (d) =>
    exact(await listen(d, ev("E4:2 E4:2"), both, render([{ midi: n("E4"), at: 0.5, until: 3.5 }])), 1, 0) },
  { name: "held bass does not count again", run: async (d) =>
    exact(await listen(d, ev("E4 G4", "C3 C3"), both, render([
      { midi: n("C3"), at: 0.5, until: 2.5, gain: 0.2 }, { midi: n("E4"), at: 0.5, until: 1.2 }, { midi: n("G4"), at: 1.3, until: 2.5 }])), 1, 0) },
  ...[0.002, 0.02, 0.05].map((noise) => ({
    name: `white noise ${noise} alone: nothing`,
    run: async (d: Detector) => {
      let seed = 3;
      const audio = Float32Array.from({ length: SR * 6 }, () => noise * (((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1));
      return exact(await listen(d, ev("C4 D4 E4", "C3:3"), both, audio), 0, 0);
    },
  })),
  ...[-75, -65, -55].map((level) => ({
    name: `quiet room ${level} dBFS with hum and clicks: nothing`,
    run: async (d: Detector) => {
      const song = SONGS.find((s) => s.id === "twinkle")!;
      return exact(await listen(d, song.events, right, H.addClicks(H.roomNoise(8, level), 2, level + 25)), 0, 0);
    },
  })),
  ...([[right, -20], [right, -35], [both, -25]] as const).map(([hands, peakDb]) => ({
    name: `app piano via small speaker across a room, ${hands.size === 2 ? "both hands" : "RH"}, peak ${peakDb} dBFS`,
    run: async (d: Detector) => {
      // take 0 uses piano-trainer's seeds (its tests' numbers); takes 1..EXTRA_TAKES vary the
      // timing and room noise, because false-mistake counts here depend strongly on both
      const take = (k: number) => {
        const p = performance("twinkle", hands, 80, 25, 7 + 100 * k);
        let audio = piano.render(p.strikes, Math.max(...p.strikes.map((s) => s.until)) + 1, { noise: 0 });
        audio = H.normPeak(H.room(H.speaker(audio), 0.5), peakDb);
        if (hands.size === 1) {
          const nz = H.roomNoise(audio.length / SR, -65, 5 + 100 * k);
          for (let i = 0; i < audio.length; i++) audio[i] += nz[i];
        }
        return { p, audio };
      };
      // calibration (used only by detectors that calibrate): a separate take
      const c = take(99);
      const cal = { events: c.p.events, hands, audio: c.audio, sampleRate: SR };
      const runs = [];
      for (let k = 0; k <= EXTRA_TAKES; k++) {
        const t = take(k);
        runs.push(await listen(d, t.p.events, hands, t.audio, SR, cal));
      }
      const r0 = complete(runs[0]);
      return {
        ok: runs.every((r) => r.pos === r.total && r.mistakes === 0),
        detail: `${r0.detail}; ${runs.length} takes: ${runs.filter((r) => r.pos === r.total).length} completed, mistakes ${runs.map((r) => r.mistakes).join("+")} = ${runs.reduce((a, r) => a + r.mistakes, 0)}`,
        latencies: runs.flatMap((r) => r.latencies),
      };
    },
  })),
];

const argv = process.argv.slice(2);
const oi = argv.indexOf("--only");
const only = oi >= 0 ? argv.splice(oi, 2)[1] : undefined;
const names = argv;
const chosen = names.length ? names : Object.keys(detectors);
for (const name of chosen) {
  const det = detectors[name];
  if (!det) throw new Error(`unknown detector ${name}; have ${Object.keys(detectors).join(", ")}`);
  let pass = 0;
  const lat: number[] = [];
  console.log(`\n== ${name}: ${det.description}`);
  for (const s of scenarios) {
    if (only && !s.name.includes(only)) continue;
    const r = await s.run(det);
    if (r.ok) pass++;
    if (r.latencies) lat.push(...r.latencies);
    console.log(`${r.ok ? "PASS" : "FAIL"}  ${s.name}: ${r.detail}`);
  }
  const q = (p: number) => { const a = [...lat].sort((x, y) => x - y); return a.length ? a[Math.floor(p * (a.length - 1))] * 1000 : NaN; };
  console.log(`${name}: ${pass}/${only ? "(filtered)" : scenarios.length} scenarios pass; detection delay median ${q(0.5).toFixed(0)} ms, p95 ${q(0.95).toFixed(0)} ms`);
}
