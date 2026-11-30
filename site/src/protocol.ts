import type { NoteEvent, Transcription } from "../../src/index.js";

/** main -> live worker */
export type ToLive =
  | { type: "load"; modelBase: string }
  /** `port` delivers Float32Array mono blocks at `sampleRate` from the capture worklet */
  | { type: "start"; sampleRate: number; port: MessagePort }
  | { type: "stop" };

/** live worker -> main */
export type FromLive =
  | { type: "loading"; loaded: number; total: number | undefined }
  | { type: "ready" }
  | {
      type: "update";
      events: NoteEvent[];
      /** 88 key states after the latest hop */
      states: Int8Array;
      gated: boolean;
      /** seconds of audio covered by processed hops */
      processed: number;
      /** seconds of audio received but not yet processed (compute backlog) */
      backlog: number;
      /** model step time, ms: running mean and max over the last second */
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
