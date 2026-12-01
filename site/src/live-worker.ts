/// <reference lib="webworker" />
// Live note finding off the main thread: capture-worklet audio -> the realtime model or the piano
// learner's NMF detector -> note events.
import { RealtimeTranscriber, StreamResampler, fetchRealtimeAssets, type NoteEvent } from "../../src/index.js";
import { LiveTranscriber } from "../../src/nmf/liveTranscriber.js";
import { SAMPLE_RATE as NMF_RATE } from "../../src/nmf/spectrum.js";
import { isOrtThread } from "./worker-guard.js";
import type { FromLive, LiveMethod, ToLive } from "./protocol.js";

const post = (m: FromLive) => self.postMessage(m);
let transcriber: Promise<RealtimeTranscriber> | null = null;
let port: MessagePort | null = null;
let run = 0; // incremented per start/stop, so blocks of a stopped run are ignored

/** One note finder fed blocks at the capture rate. */
interface Finder {
  push(block: Float32Array): Promise<NoteEvent[]>;
  /** seconds of audio processed */
  processed(): number;
  gated(): boolean;
}

function load(modelBase: string) {
  transcriber ??= fetchRealtimeAssets(modelBase, {
    onProgress: (loaded, total) => post({ type: "loading", loaded, total }),
  }).then((a) =>
    // One step is a few small matrix products; WASM threads add sync overhead without helping here.
    RealtimeTranscriber.create(a, { numThreads: 1 }),
  );
  transcriber.catch(() => (transcriber = null));
  return transcriber;
}

async function finder(method: LiveMethod, sampleRate: number): Promise<Finder> {
  if (method === "amt") {
    const tr = await (transcriber ?? Promise.reject(new Error("model not loaded")));
    const s = tr.stream(sampleRate);
    return { push: (b) => s.push(b), processed: () => (s.hops * 512) / 16000, gated: () => s.gated };
  }
  const lt = new LiveTranscriber(undefined, { bassMask: method === "nmf" });
  const rs = new StreamResampler(sampleRate, NMF_RATE);
  return {
    push: async (b) => lt.push(rs.push(b)).map((e) => ({ type: e.type, pitch: e.midi, time: e.t })),
    processed: () => lt.time,
    gated: () => false,
  };
}

async function start(m: Extract<ToLive, { type: "start" }>) {
  const id = ++run;
  port?.close();
  const f = await finder(m.method, m.sampleRate);
  if (id !== run) return;
  let received = 0; // samples at the capture rate
  const blockMs: number[] = []; // compute ms per block, last ~second
  let chain = Promise.resolve();
  port = m.port;
  port.onmessage = (e: MessageEvent<Float32Array>) => {
    received += e.data.length;
    chain = chain
      .then(async () => {
        if (id !== run) return;
        const t0 = performance.now();
        const events = await f.push(e.data);
        blockMs.push(performance.now() - t0);
        if (blockMs.length > 125) blockMs.shift(); // 125 blocks of 384 samples at 48 kHz = 1 s
        const processed = f.processed();
        post({
          type: "update",
          events,
          gated: f.gated(),
          processed,
          backlog: Math.max(0, received / m.sampleRate - processed),
          stepMs: blockMs.reduce((a, b) => a + b, 0) / blockMs.length,
          stepMaxMs: Math.max(...blockMs),
        });
      })
      .catch((err: unknown) => post({ type: "error", message: err instanceof Error ? err.message : String(err) }));
  };
}

if (!isOrtThread()) self.onmessage = async (ev: MessageEvent<ToLive>) => {
  const m = ev.data;
  try {
    if (m.type === "load") {
      await load(m.modelBase);
      post({ type: "ready" });
    } else if (m.type === "start") {
      await start(m);
    } else if (m.type === "stop") {
      run++;
      port?.close();
      port = null;
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
