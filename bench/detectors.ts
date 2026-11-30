/**
 * Detectors for the wait-mode benchmark. Each turns audio (at the scenario's rate) into note
 * onsets in piano-trainer's NoteOnset shape, which its WaitDriver judges.
 */
import { Listener } from "../src/nmf/listener.js";
import { NoteDictionary } from "../src/nmf/nmf.js";
import { CalibrationDriver } from "./app/waitDriver.js";
import { PracticeSession } from "./app/practice.js";
import { buildSteps, type Hand, type NoteEvent } from "./app/music/score.js";
import { SAMPLE_RATE } from "../src/nmf/spectrum.js";
import type { NoteOnset } from "../src/nmf/noteDetector.js";
import { StreamResampler } from "../src/resample.js";
import { RealtimeTranscriber } from "../src/realtime.js";
import { loadRealtimeAssets } from "../src/node.js";

export interface DetectorInstance {
  /** seconds of audio received */
  readonly time: number;
  push(samples: Float32Array, candidates: () => readonly number[]): Promise<NoteOnset[]>;
  /** Detector state for DEBUG_WRONG lines. */
  debug?(): string;
}

/** A calibration take: the same kind of audio as the scenario, with the notes it plays. */
export interface Calibration {
  events: NoteEvent[];
  hands: Set<Hand>;
  audio: Float32Array;
  sampleRate: number;
}

export interface Detector {
  description: string;
  create(sampleRate: number, calibration?: Calibration): Promise<DetectorInstance>;
}

/**
 * piano-trainer's Calibrate pass: the player plays the song once, every strike is taken as the
 * current step and its notes' templates are learned from the audio (CalibrationDriver).
 */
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

function nmfDetector(description: string, useCalibration: boolean): Detector {
  return {
    description,
    async create(rate, calibration) {
      const listener = new Listener(useCalibration && calibration ? calibrate(calibration) : new NoteDictionary());
      const rs = rate === SAMPLE_RATE ? null : new StreamResampler(rate, SAMPLE_RATE);
      return {
        get time() { return listener.time; },
        debug: () => (listener.detector.bassMissing ? "bass masked" : "full range"),
        async push(samples, candidates) {
          const out: NoteOnset[] = [];
          listener.push(rs ? rs.push(samples) : samples, candidates, (r) => out.push(...r.onsets));
          return out;
        },
      };
    },
  };
}

/** piano-trainer's score-informed NMF detector (spectral-flux onsets, gain NMF on candidates). */
const nmf = nmfDetector("piano-trainer NoteDetector: flux onsets + gain NMF over the score's candidates", false);
/** The same after the app's Calibrate pass on a separate take of the same audio chain. */
const nmfCal = nmfDetector("piano-trainer NoteDetector after a Calibrate take through the same chain", true);

let amtModel: Promise<RealtimeTranscriber> | null = null;

/** The realtime neural model (online_amt), open transcription: every note-on is an onset. */
const amt: Detector = {
  description: "online_amt realtime model, all keys (no score), note-on events as onsets",
  async create(rate) {
    amtModel ??= loadRealtimeAssets().then((a) => RealtimeTranscriber.create(a));
    const s = (await amtModel).stream(rate);
    let received = 0;
    return {
      get time() { return received / rate; },
      async push(samples) {
        received += samples.length;
        return (await s.push(samples)).filter((e) => e.type === "on").map((e) => ({ midi: e.pitch, t: e.time, gain: 1 }));
      },
    };
  },
};

export const detectors: Record<string, Detector> = { nmf, "nmf-cal": nmfCal, amt };
