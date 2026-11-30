/// <reference lib="webworker" />
// Wait-mode practice off the main thread: microphone audio -> wait detector -> piano-trainer's
// WaitDriver and PracticeSession (with online template learning, as the app does).
import { RealtimeTranscriber, fetchRealtimeAssets } from "../../src/index.js";
import { createWaitDetector, driverOptions, type WaitDetector } from "../../src/wait/detectors.js";
import { WaitDriver } from "../../src/wait/waitDriver.js";
import { PracticeSession } from "../../src/wait/practice.js";
import { buildSteps, type Hand } from "../../src/wait/music/score.js";
import { SONGS } from "../../src/wait/music/songs.js";
import { isOrtThread } from "./worker-guard.js";
import type { FromPractice, ToPractice } from "./protocol.js";

const post = (m: FromPractice) => self.postMessage(m);
let realtime: Promise<RealtimeTranscriber> | null = null;
let port: MessagePort | null = null;
let run = 0; // incremented per start, so blocks of a stopped run are ignored

function loadRealtime(modelBase: string) {
  realtime ??= fetchRealtimeAssets(modelBase, { onProgress: (loaded, total) => post({ type: "loading", loaded, total }) })
    .then((a) => RealtimeTranscriber.create(a, { numThreads: 1 }));
  realtime.catch(() => (realtime = null));
  return realtime;
}

async function start(m: Extract<ToPractice, { type: "start" }>) {
  const id = ++run;
  port?.close();
  const song = SONGS.find((s) => s.id === m.songId);
  if (!song) throw new Error(`unknown song ${m.songId}`);
  const hands = new Set<Hand>(m.hands);
  const session = new PracticeSession(buildSteps(song.events, hands), { ignoreOctave: false });
  const det: WaitDetector = createWaitDetector(m.detector, m.sampleRate,
    m.detector === "amt" ? { realtime: await loadRealtime(m.modelBase) } : {});
  if (id !== run) return;
  const driver = new WaitDriver(session, det.learn, driverOptions(m.detector));
  post({ type: "ready" });
  const send = (moves: { midi: number; right: boolean; delayMs: number }[]) =>
    post({
      type: "state",
      position: session.position,
      total: session.steps.length,
      remaining: session.remaining,
      mistakes: session.mistakes,
      finished: session.finished,
      moves,
      detector: det.debug?.(),
    });
  send([]);
  let chain = Promise.resolve();
  port = m.port;
  port.onmessage = (e: MessageEvent<Float32Array>) => {
    chain = chain.then(async () => {
      if (id !== run || session.finished) return;
      const onsets = await det.push(e.data, () => driver.candidates());
      const moves = driver.feed(onsets, det.time);
      // "repeat" and "ignored" leave the session unchanged; everything else is a credit or a mistake
      const judged = moves.filter((mv) => mv.result !== "repeat" && mv.result !== "ignored");
      if (moves.length) send(judged.map((mv) => ({ midi: mv.midi, right: mv.result !== "wrong", delayMs: (det.time - mv.t) * 1000 })));
    }).catch((err: unknown) => post({ type: "error", message: err instanceof Error ? err.message : String(err) }));
  };
}

if (!isOrtThread()) self.onmessage = (ev: MessageEvent<ToPractice>) => {
  const m = ev.data;
  if (m.type === "stop") {
    run++;
    port?.close();
    port = null;
    return;
  }
  start(m).catch((e: unknown) => post({ type: "error", message: e instanceof Error ? e.message : String(e) }));
};
