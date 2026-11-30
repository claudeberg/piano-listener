// Note-end benchmark for the realtime model: real-piano renders (Salamander samples, 80 ms damper)
// with room-like noise, scored per note: how long after the key release the note is reported over.
import { RealtimeTranscriber, AMT_GATE_THRESHOLD, AMT_RELEASE_DB, AMT_KEY_RELEASE_DB } from "../src/index.js";
import { loadRealtimeAssets } from "../src/node.js";
import { SalamanderPiano } from "./real.js";

const SR = 16000;
interface Key { midi: number; at: number; until: number; gain?: number }

// melody, chords and long holds, each followed by silence
function scenarios(): { name: string; keys: Key[]; dur: number }[] {
  const melody: Key[] = [60, 62, 64, 65, 67, 69, 71, 72].map((m, i) => ({ midi: m, at: 0.5 + i * 0.5, until: 0.5 + i * 0.5 + 0.4 }));
  const chords: Key[] = [[48, 52, 55, 60], [53, 57, 60, 65], [55, 59, 62, 67], [36, 48, 55, 64, 67, 72]].flatMap((c, i) =>
    c.map((m) => ({ midi: m, at: 0.5 + i * 1.5, until: 0.5 + i * 1.5 + 1.0 })));
  const long: Key[] = [{ midi: 60, at: 0.5, until: 4.5 }, { midi: 43, at: 0.5, until: 4.5 }, { midi: 67, at: 1.5, until: 2.0 }, { midi: 72, at: 2.5, until: 3.0 }];
  const soft: Key[] = melody.map((k) => ({ ...k, gain: 0.05 }));
  const staccato: Key[] = [72, 76, 79, 84, 79, 76, 72, 67].map((m, i) => ({ midi: m, at: 0.5 + i * 0.3, until: 0.5 + i * 0.3 + 0.12 }));
  return [
    { name: "melody", keys: melody, dur: 10 },
    { name: "chords", keys: chords, dur: 12 },
    { name: "long holds", keys: long, dur: 10 },
    { name: "soft melody", keys: soft, dur: 10 },
    { name: "staccato", keys: staccato, dur: 8 },
  ];
}

const piano = new SalamanderPiano(SR);
const assets = await loadRealtimeAssets(new URL("../models", import.meta.url).pathname);
const settings: { label: string; gate: number; releaseDb: number; keyReleaseDb: number }[] = [];
for (const gate of [AMT_GATE_THRESHOLD, 0.005]) {
  settings.push({ label: `gate ${gate}, no release rule`, gate, releaseDb: Infinity, keyReleaseDb: Infinity });
  settings.push({ label: `gate ${gate}, release rule (defaults)`, gate, releaseDb: AMT_RELEASE_DB, keyReleaseDb: AMT_KEY_RELEASE_DB });
}
const noises = [0.0005, 0.002, 0.004]; // uniform ±noise; 0.004 = 0.008 peak-to-peak, above the 0.005 gate

console.log("per setting, all scenarios × noise levels: notes found; end late (> 0.5 s after release); end early (> 0.1 s before release); end error median / p90 / max (s, from release)");
for (const st of settings) {
  const tr = await RealtimeTranscriber.create(assets, { numThreads: 1, gateThreshold: st.gate, releaseDb: st.releaseDb, keyReleaseDb: st.keyReleaseDb });
  const errs: number[] = [];
  let found = 0, total = 0, late = 0, early = 0;
  for (const sc of scenarios()) for (const noise of noises) {
    const x = piano.render(sc.keys.map((k) => ({ midi: k.midi, at: k.at, until: k.until, gain: k.gain })), sc.dur, { noise, seed: 7 });
    const s = tr.stream(SR);
    const ev = [];
    for (let i = 0; i < x.length; i += 512) ev.push(...await s.push(x.subarray(i, i + 512)));
    const open = new Map<number, number>();
    const notes: { pitch: number; start: number; end: number }[] = [];
    for (const e of ev) {
      if (e.type === "on") { if (open.has(e.pitch)) notes.push({ pitch: e.pitch, start: open.get(e.pitch)!, end: e.time }); open.set(e.pitch, e.time); }
      else if (open.has(e.pitch)) { notes.push({ pitch: e.pitch, start: open.get(e.pitch)!, end: e.time }); open.delete(e.pitch); }
    }
    for (const [p, t] of open) notes.push({ pitch: p, start: t, end: sc.dur }); // still held at the end
    for (const k of sc.keys) {
      total++;
      const n = notes.find((n) => n.pitch === k.midi && Math.abs(n.start - k.at) < 0.1);
      if (!n) continue;
      found++;
      const err = n.end - k.until;
      errs.push(err);
      if (err > 0.5) { late++; if (process.env.SHOW) console.log(`  late: ${sc.name} noise ${noise} key ${k.midi} ${k.at}-${k.until} +${err.toFixed(2)} s`); }
      if (err < -0.1) { early++; if (process.env.SHOW) console.log(`  early: ${sc.name} noise ${noise} key ${k.midi} ${k.at}-${k.until} ${err.toFixed(2)} s`); }
    }
  }
  errs.sort((a, b) => a - b);
  const q = (p: number) => errs[Math.floor(p * (errs.length - 1))].toFixed(2);
  console.log(`${st.label.padEnd(32)} found ${found}/${total}  late ${late}  early ${early}  err med ${q(0.5)} p90 ${q(0.9)} max ${q(1)}`);
}
