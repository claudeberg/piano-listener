/**
 * Detectors for wait mode: audio in (any sample rate), NoteOnsets out, judged by WaitDriver.
 *   nmf           piano-trainer's NMF detector with piano-listener's changes (spill rule,
 *                 level-rise check, missing-bass detection)
 *   nmf-original  piano-trainer's NMF detector as it is in piano-trainer
 *   amt           the realtime neural model; every note-on is an onset (no score)
 */
import { Listener } from "../nmf/listener.js";
import { NoteDictionary } from "../nmf/nmf.js";
import { SAMPLE_RATE } from "../nmf/spectrum.js";
import type { NoteOnset } from "../nmf/noteDetector.js";
import { StreamResampler } from "../resample.js";
import type { RealtimeTranscriber } from "../realtime.js";
import type { Learn, WaitDriverOptions } from "./waitDriver.js";

export type WaitDetectorKind = "nmf" | "nmf-original" | "amt";

export const WAIT_DETECTORS: Record<WaitDetectorKind, string> = {
  nmf: "Piano learner (NMF), improved",
  "nmf-original": "Piano learner (NMF), original",
  amt: "Neural realtime model",
};

export interface WaitDetector {
  /** seconds of audio received */
  readonly time: number;
  push(samples: Float32Array, candidates: () => readonly number[]): Promise<NoteOnset[]>;
  /** state for debugging */
  debug?(): string;
  /** Score-informed template adaptation, for WaitDriver (NMF detectors only; the app passes it). */
  learn?: Learn;
}

/** Options for the WaitDriver that judges this kind's onsets. */
export function driverOptions(kind: WaitDetectorKind): WaitDriverOptions {
  return kind === "nmf-original" ? { spillRule: false, riseCheck: false } : {};
}

export function createWaitDetector(
  kind: WaitDetectorKind,
  sampleRate: number,
  deps: { realtime?: RealtimeTranscriber; dict?: NoteDictionary } = {},
): WaitDetector {
  if (kind === "amt") {
    if (!deps.realtime) throw new Error("the amt detector needs a RealtimeTranscriber");
    const s = deps.realtime.stream(sampleRate);
    let received = 0;
    return {
      get time() { return received / sampleRate; },
      async push(samples) {
        received += samples.length;
        return (await s.push(samples)).filter((e) => e.type === "on").map((e) => ({ midi: e.pitch, t: e.time, gain: 1 }));
      },
    };
  }
  const listener = new Listener(deps.dict ?? new NoteDictionary(), true, { bassMask: kind === "nmf" });
  const rs = sampleRate === SAMPLE_RATE ? null : new StreamResampler(sampleRate, SAMPLE_RATE);
  return {
    get time() { return listener.time; },
    async push(samples, candidates) {
      const out: NoteOnset[] = [];
      listener.push(rs ? rs.push(samples) : samples, candidates, (r) => out.push(...r.onsets));
      return out;
    },
    debug: () => (listener.detector.bassMissing ? "bass masked" : "full range"),
    learn: (notes, t, others, rate) => listener.detector.learn(notes, t, others, rate),
  };
}
