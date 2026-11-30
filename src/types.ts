/** A transcribed key press. Times in seconds from the start of the input audio. */
export interface Note {
  /** MIDI note number, 21 (A0) .. 108 (C8). */
  pitch: number;
  /** Onset time (s). */
  start: number;
  /** Key-release time (s). Not extended by the sustain pedal; see `pedals`. */
  end: number;
  /** MIDI velocity 0..127 as predicted by the model. */
  velocity: number;
}

/** A pedal-down interval. */
export interface PedalEvent {
  /** MIDI controller: 64 = sustain (damper), 67 = soft (una corda). */
  controller: 64 | 67;
  start: number;
  end: number;
  /** Controller value the model assigns to the pedal-down event (used as the CC value). */
  value: number;
}

export interface Transcription {
  notes: Note[];
  pedals: PedalEvent[];
}

/** Multichannel PCM audio. Channels are float samples in [-1, 1], all the same length. */
export interface AudioInput {
  channels: Float32Array[];
  sampleRate: number;
}

/** Contents of models/params.json, written by tools/export.py. */
export interface TranskunParams {
  fs: number;
  hopSize: number;
  windowSize: number;
  nWindows: number;
  nBins: number;
  segmentFrames: number;
  segmentSamples: number;
  segmentSizeInSecond: number;
  segmentHopSizeInSecond: number;
  /** Decoded symbols: [-64, -67, 21..108]. Negative = pedal controller. */
  targetMIDIPitch: number[];
  ctxDim: number;
}
