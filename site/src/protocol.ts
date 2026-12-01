import type { NoteEvent, Transcription } from "../../src/index.js";

/** Live note finders: the realtime model, or the piano learner's NMF detector (improved / original). */
export type LiveMethod = "amt" | "nmf" | "nmf-original";
export const LIVE_METHODS: Record<LiveMethod, string> = {
  amt: "Neural realtime model (online_amt)",
  "nmf-original": "Piano learner's NMF",
  nmf: "Piano learner's NMF + bass mask (tablet speakers)",
};

/** main -> live worker */
export type ToLive =
  | { type: "load"; modelBase: string }
  /** `port` delivers Float32Array mono blocks at `sampleRate` from the capture worklet */
  | { type: "start"; method: LiveMethod; sampleRate: number; port: MessagePort }
  | { type: "stop" };

/** live worker -> main */
export type FromLive =
  | { type: "loading"; loaded: number; total: number | undefined }
  | { type: "ready" }
  | {
      type: "update";
      events: NoteEvent[];
      /** realtime model only: silence gate closed */
      gated: boolean;
      /** seconds of audio covered by processed hops */
      processed: number;
      /** seconds of audio received but not yet processed (compute backlog) */
      backlog: number;
      /** compute time per audio block, ms: running mean and max over the last second */
      stepMs: number;
      stepMaxMs: number;
    }
  | { type: "error"; message: string };

/** main -> offline worker */
export type ToOffline =
  | { type: "load"; modelBase: string }
  | { type: "transcribe"; channels: Float32Array[]; sampleRate: number };

/** offline worker -> main */
export type FromOffline =
  | { type: "loading"; loaded: number; total: number | undefined }
  | { type: "progress"; done: number; total: number }
  | { type: "result"; transcription: Transcription; midi: Uint8Array<ArrayBuffer>; seconds: number }
  | { type: "error"; message: string };
