/// <reference lib="webworker" />
import { PianoTranscriber, fetchAssets, toMidi } from "../../src/index.js";
import { isOrtThread } from "./worker-guard.js";
import type { FromOffline, ToOffline } from "./protocol.js";

const post = (m: FromOffline, transfer: Transferable[] = []) => self.postMessage(m, transfer);
let transcriber: Promise<PianoTranscriber> | null = null;

function load(modelBase: string) {
  transcriber ??= fetchAssets(modelBase, {
    onProgress: (loaded, total) => post({ type: "loading", loaded, total }),
  }).then((a) =>
    PianoTranscriber.create(a, {
      // threads only work when the page is cross-origin isolated (coi-serviceworker on Pages)
      numThreads: self.crossOriginIsolated ? Math.max(1, Math.min(8, navigator.hardwareConcurrency || 1)) : 1,
    }),
  );
  transcriber.catch(() => (transcriber = null));
  return transcriber;
}

if (!isOrtThread()) self.onmessage = async (ev: MessageEvent<ToOffline>) => {
  const m = ev.data;
  try {
    if (m.type === "load") {
      await load(m.modelBase);
    } else {
      const tr = await (transcriber ?? Promise.reject(new Error("model not loaded")));
      const t0 = performance.now();
      const transcription = await tr.transcribe(
        { channels: m.channels, sampleRate: m.sampleRate },
        { onProgress: (done, total) => post({ type: "progress", done, total }) },
      );
      const midi = toMidi(transcription);
      post({ type: "result", transcription, midi, seconds: (performance.now() - t0) / 1000 }, [midi.buffer]);
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
