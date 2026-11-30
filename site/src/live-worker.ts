/// <reference lib="webworker" />
import { RealtimeTranscriber, fetchRealtimeAssets, type RealtimeStream, type NoteEvent } from "../../src/index.js";
import { isOrtThread } from "./worker-guard.js";
import type { FromLive, ToLive } from "./protocol.js";

const post = (m: FromLive) => self.postMessage(m);
let transcriber: Promise<RealtimeTranscriber> | null = null;
let stream: RealtimeStream | null = null;
let port: MessagePort | null = null;
let received = 0; // samples at the stream rate
let rate = 48000;
let stepTimes: number[] = []; // per push: mean compute ms per hop
let lastHops = 0;
let lastCompute = 0;

function load(modelBase: string) {
  transcriber ??= fetchRealtimeAssets(modelBase, {
    onProgress: (loaded, total) => post({ type: "loading", loaded, total }),
  }).then((a) =>
    // One step is a few small matrix products; WASM threads add sync overhead without helping here.
    RealtimeTranscriber.create(a, { numThreads: 1 }),
  );
  return transcriber;
}

if (!isOrtThread()) self.onmessage = async (ev: MessageEvent<ToLive>) => {
  const m = ev.data;
  try {
    if (m.type === "load") {
      await load(m.modelBase);
      post({ type: "ready" });
    } else if (m.type === "start") {
      const tr = await (transcriber ?? Promise.reject(new Error("model not loaded")));
      port?.close();
      stream = tr.stream(m.sampleRate);
      const s = stream;
      rate = m.sampleRate;
      received = 0;
      stepTimes = [];
      lastHops = 0;
      lastCompute = 0;
      port = m.port;
      port.onmessage = (e: MessageEvent<Float32Array>) => {
        if (stream !== s) return;
        received += e.data.length;
        s.push(e.data).then((events: NoteEvent[]) => {
          const nh = s.hops - lastHops;
          if (nh > 0) stepTimes.push((s.computeMs - lastCompute) / nh);
          lastHops = s.hops;
          lastCompute = s.computeMs;
          if (stepTimes.length > 31) stepTimes.shift(); // ~1 s of hops
          if (nh === 0 && events.length === 0) return;
          const processed = (s.hops * 512) / 16000;
          post({
            type: "update",
            events,
            states: s.states.slice(),
            gated: s.gated,
            processed,
            backlog: Math.max(0, received / rate - processed),
            stepMs: stepTimes.reduce((a, b) => a + b, 0) / Math.max(1, stepTimes.length),
            stepMaxMs: Math.max(0, ...stepTimes),
          });
        }, (err: unknown) => post({ type: "error", message: err instanceof Error ? err.message : String(err) }));
      };
    } else if (m.type === "stop") {
      stream = null;
      port?.close();
      port = null;
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
