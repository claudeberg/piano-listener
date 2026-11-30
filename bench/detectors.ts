/**
 * Benchmark detectors: the wait-mode detectors of src/wait/detectors.ts, plus `nmf-cal` (the
 * improved NMF detector after the app's Calibrate pass on a separate take of the same audio).
 */
import { Listener } from "../src/nmf/listener.js";
import type { NoteDictionary } from "../src/nmf/nmf.js";
import { SAMPLE_RATE } from "../src/nmf/spectrum.js";
import { StreamResampler } from "../src/resample.js";
import { RealtimeTranscriber } from "../src/realtime.js";
import { loadRealtimeAssets } from "../src/node.js";
import { CalibrationDriver, type WaitDriverOptions } from "../src/wait/waitDriver.js";
import { PracticeSession } from "../src/wait/practice.js";
import { buildSteps, type Hand, type NoteEvent } from "../src/wait/music/score.js";
import { createWaitDetector, driverOptions, WAIT_DETECTORS, type WaitDetector, type WaitDetectorKind } from "../src/wait/detectors.js";

/** A calibration take: the same kind of audio as the scenario, with the notes it plays. */
export interface Calibration {
  events: NoteEvent[];
  hands: Set<Hand>;
  audio: Float32Array;
  sampleRate: number;
}

export interface Detector {
  description: string;
  driver: WaitDriverOptions;
  create(sampleRate: number, calibration?: Calibration): Promise<WaitDetector>;
}

/** piano-trainer's Calibrate pass (CalibrationDriver): every strike taken as the current step, templates learned. */
function calibrate(c: Calibration): NoteDictionary {
  const listener = new Listener();
  const driver = new CalibrationDriver(new PracticeSession(buildSteps(c.events, c.hands), { ignoreOctave: false }),
    (notes, t, others, rate) => listener.detector.learn(notes, t, others, rate));
  const rs = c.sampleRate === SAMPLE_RATE ? null : new StreamResampler(c.sampleRate, SAMPLE_RATE);
  for (let i = 0; i < c.audio.length; i += 128) {
    const x = c.audio.subarray(i, i + 128);
    listener.push(rs ? rs.push(x) : x, () => driver.candidates(), (r) => driver.feed(r.onsets));
  }
  return listener.detector.dict;
}

let realtime: Promise<RealtimeTranscriber> | null = null;
const deps = async (kind: WaitDetectorKind) =>
  kind === "amt" ? { realtime: await (realtime ??= loadRealtimeAssets().then((a) => RealtimeTranscriber.create(a))) } : {};

const plain = (kind: WaitDetectorKind): Detector => ({
  description: WAIT_DETECTORS[kind],
  driver: driverOptions(kind),
  create: async (rate) => createWaitDetector(kind, rate, await deps(kind)),
});

export const detectors: Record<string, Detector> = {
  nmf: plain("nmf"),
  "nmf-original": plain("nmf-original"),
  "nmf-cal": {
    description: `${WAIT_DETECTORS.nmf}, after a Calibrate take through the same chain`,
    driver: driverOptions("nmf"),
    create: async (rate, calibration) => createWaitDetector("nmf", rate, calibration ? { dict: calibrate(calibration) } : {}),
  },
  amt: plain("amt"),
};
