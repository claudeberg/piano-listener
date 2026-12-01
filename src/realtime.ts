import * as ort from "onnxruntime-web";
import { RealPowerFFT } from "./fft.js";
import { StreamResampler } from "./resample.js";

/**
 * Realtime piano transcription: a port of the streaming system in jdasam/online_amt (MIT), i.e.
 * the autoregressive multi-state note model of Kwon, Jeong & Nam (ISMIR 2020).
 *
 * Fixed by the model (autoregressive/constants.py and transcribe.py of that repo):
 *   16 kHz, hop 512 samples (32 ms), STFT window 2048 (Hann, magnitude, no centring),
 *   229 mel bands 30 Hz-8 kHz (HTK, basis shipped in the checkpoint), log(clamp(., 1e-5)),
 *   CNN over the last 7 mel frames (3 frames of lookahead), 2-layer LSTM (512) stepped once per hop,
 *   5 states per key: 0 off, 1 offset, 2 sustain, 3 onset, 4 re-onset.
 * Decision rule from their code: onset and re-onset probabilities x2, then argmax.
 *
 * Latency: each hop's output describes the audio frame centred 160 ms (5 hops) before the end of
 * the audio that produced it, so a key press is reported 160 ms after it happens plus the time to
 * fill a hop (0-32 ms), resampling (2 ms) and compute.
 */
export const AMT_SAMPLE_RATE = 16000;
export const AMT_HOP = 512;
const WIN = 2048;
const N_MELS = 229;
const MEL_FRAMES = 7;
const AUDIO_BUF = 5120; // their audio_buffer length
const N_KEYS = 88;
const N_STATES = 5;
/** online_amt's silence gate: peak-to-peak below this over the last 5120 samples... */
export const AMT_GATE_THRESHOLD = 0.05;
/** ...for more than this many consecutive hops (3.2 s) pauses the model. */
export const AMT_GATE_PATIENCE = 100;
/**
 * Release on decay (not in online_amt): a sounding note is ended once the input level has stayed
 * this many dB below its level when the note was struck... The model alone keeps some notes in
 * "sustain" through silence, until the gate's patience runs out (~3.5 s).
 */
export const AMT_RELEASE_DB = 30;
/** ...for this many consecutive hops (128 ms). */
export const AMT_RELEASE_HOPS = 4;
/**
 * A note is also ended once the input level is within this factor (6 dB) of the noise floor: a soft
 * note, or one struck in noise, may never fall AMT_RELEASE_DB below its strike.
 */
export const AMT_NOISE_MARGIN = 2;
/**
 * Per key: a note is also ended when the energy at each of its first KEY_HARMONICS harmonics
 * (±KEY_CENTS) falls this many dB below that harmonic's peak over the last KEY_WINDOW hops, and
 * stays there for AMT_RELEASE_HOPS hops. Every harmonic must drop: releasing C5 must not end a held
 * C4, whose 2nd harmonic C5 shares. A damper makes that drop within ~150 ms; a held note decays far slower.
 * Unlike the input level, this ends a note while other notes still sound (legato, a note released
 * under a held chord).
 */
export const AMT_KEY_RELEASE_DB = 10;
const KEY_HARMONICS = 3;
const KEY_CENTS = 50;
/** Hops of per-key energy history (320 ms). */
const KEY_WINDOW = 10;
/** Hops after the onset report before the per-key rule applies (the attack's own fast decay). */
const KEY_SETTLE_HOPS = 6;
/** The noise floor follows the quietest hop at once and rises by at most 1 dB/s (a noise source turning on). */
const FLOOR_RISE_PER_HOP = 10 ** (1 / 20 * (512 / 16000));
/** Hops of input level kept to find a note's strike level (the onset is reported 5 hops late). */
const STRIKE_HOPS = 8;
/**
 * Automatic gain target: the recent input peak-to-peak brought to 0.5. Chosen with
 * bench/hitrate.mts (seed 1; louder adds false notes, e.g. F1 92.1 -> 89.7 % at 4x the level).
 */
export const AMT_AGC_TARGET_PP = 0.5;
/** Gain range: at most +36 dB, at least -12 dB. */
export const AMT_AGC_MAX_GAIN = 64;
const AGC_MIN_GAIN = 0.25;
/** The level estimate falls by this many dB per second after a peak (attack is instant). */
const AGC_DECAY_DB_PER_S = 1;
/** The gain never lifts the noise floor (peak-to-peak per hop) above this. */
const AGC_NOISE_CEILING_PP = 0.02;
const AGC_DECAY_PER_HOP = 10 ** ((-AGC_DECAY_DB_PER_S / 20) * (512 / 16000));
/** online_amt's weight of onset/re-onset probabilities in the state decision. */
export const AMT_ONSET_WEIGHT_REFERENCE = 2;
/** Default weight (see RealtimeOptions.onsetWeight). */
export const AMT_ONSET_WEIGHT = AMT_ONSET_WEIGHT_REFERENCE;
/** Hops between the end of the audio a step consumed and the centre of the frame it describes. */
export const AMT_DELAY_HOPS = 5;

export const enum KeyState {
  Off = 0,
  Offset = 1,
  Sustain = 2,
  Onset = 3,
  Reonset = 4,
}

export interface RealtimeAssets {
  /** amt-step.onnx: (mel7 [1,7,229], h,c [2,1,512], prev [1,1,88] int64) -> (probs [1,1,88,5], h_out, c_out) */
  step: string | Uint8Array;
  /** amt-mel-basis.f32: [229, 1025] little-endian float32 */
  melBasis: Float32Array;
}

export interface RealtimeOptions {
  executionProviders?: ort.InferenceSession.SessionOptions["executionProviders"];
  numThreads?: number;
  /**
   * Silence gate from the original system: if the peak-to-peak level of the last 5120 samples
   * (320 ms) stays below `gateThreshold` for more than `gatePatience` hops, the model is not run
   * and every key is reported off. Defaults 0.05 and 100 (3.2 s), as in online_amt. 0 disables.
   */
  gateThreshold?: number;
  gatePatience?: number;
  /**
   * End a note once the input level (peak-to-peak per hop) stays `releaseDb` below the level of
   * its strike, or within AMT_NOISE_MARGIN of the noise floor, for AMT_RELEASE_HOPS hops; the event
   * is dated when the level dropped. Default AMT_RELEASE_DB (30). Infinity turns both level
   * conditions off; with `keyReleaseDb: Infinity` too, notes end only when the model or the gate
   * ends them, as in online_amt.
   */
  releaseDb?: number;
  /**
   * Weight of the onset and re-onset probabilities against the other states when choosing a key's
   * state (argmax). online_amt uses 2 (AMT_ONSET_WEIGHT_REFERENCE); higher finds more onsets.
   */
  onsetWeight?: number;
  /**
   * Automatic gain before the model's log-mel spectrum (not in online_amt; default on). The model
   * misses notes in quiet input, mostly high notes in chords: at equal signal-to-noise ratio, onset
   * recall was 85 % at peak 0.125 and 89 % at 0.5 (bench/hitrate.mts). The gain brings
   * the recent peak-to-peak to AMT_AGC_TARGET_PP; it does not change what the silence gate or the
   * release rule see (the gate still pauses the model on input below gateThreshold). `stream.gain`
   * is the current gain. false = online_amt's behaviour.
   */
  autoGain?: boolean;
  /** Per-key release: the drop in dB (see AMT_KEY_RELEASE_DB). Default AMT_KEY_RELEASE_DB; Infinity turns it off. */
  keyReleaseDb?: number;
}

export interface NoteEvent {
  type: "on" | "off";
  /** MIDI note number 21..108 */
  pitch: number;
  /** Time of the event in the input timeline (s since the stream started), latency-compensated. */
  time: number;
}

export class RealtimeTranscriber {
  private constructor(
    private readonly session: ort.InferenceSession,
    private readonly melBasis: Float32Array,
    private readonly opts: RealtimeOptions,
  ) {}

  static async create(assets: RealtimeAssets, opts: RealtimeOptions = {}): Promise<RealtimeTranscriber> {
    if (assets.melBasis.length !== N_MELS * (WIN / 2 + 1)) {
      throw new Error(`melBasis: expected ${N_MELS * (WIN / 2 + 1)} values, got ${assets.melBasis.length}`);
    }
    if (opts.numThreads !== undefined) ort.env.wasm.numThreads = opts.numThreads;
    const so: ort.InferenceSession.SessionOptions = {
      executionProviders: opts.executionProviders ?? ["wasm"],
      graphOptimizationLevel: "all",
    };
    // Two branches because InferenceSession.create is overloaded on string (URL) vs bytes.
    const session = typeof assets.step === "string"
      ? await ort.InferenceSession.create(assets.step, so)
      : await ort.InferenceSession.create(assets.step, so);
    return new RealtimeTranscriber(session, assets.melBasis, opts);
  }

  /** Start a stream of audio at `sampleRate` (any rate; resampled to 16 kHz). */
  stream(sampleRate: number): RealtimeStream {
    return new RealtimeStream(this.session, this.melBasis, sampleRate, this.opts);
  }

  async dispose(): Promise<void> {
    await this.session.release();
  }
}

export class RealtimeStream {
  /** Current state of every key (index 0 = A0), updated after each hop. */
  readonly states = new Int8Array(N_KEYS);
  /** Hops processed so far. */
  hops = 0;
  /** True while the silence gate is closed. */
  gated = false;
  /** Total compute time spent in hops (mel + model step), ms. */
  computeMs = 0;

  private readonly resampler: StreamResampler;
  private readonly fft = new RealPowerFFT(WIN);
  private readonly hann: Float64Array;
  private readonly audio = new Float64Array(AUDIO_BUF);
  private readonly mel = new Float32Array(MEL_FRAMES * N_MELS); // [frame][mel], oldest first
  private readonly power = new Float32Array(WIN / 2 + 1);
  private readonly mag = new Float32Array(WIN / 2 + 1);
  private h: ort.Tensor;
  private c: ort.Tensor;
  private readonly prev = new BigInt64Array(N_KEYS);
  private pending = new Float32Array(0);
  private underThreshold = 0;
  /** sounding keys -> input level (peak-to-peak) at their strike */
  private readonly active = new Map<number, number>();
  /** peak-to-peak of each of the last STRIKE_HOPS hops, newest last */
  private readonly hopLevels = new Float32Array(STRIKE_HOPS);
  /** consecutive hops each sounding key has been below its release level */
  private readonly quietHops = new Int32Array(N_KEYS);
  private readonly releaseRatio: number;
  private readonly keyRatio: number;
  private readonly onsetWeight: number;
  private readonly autoGain: boolean;
  /** decaying peak (peak-to-peak per hop) of the input, for the automatic gain */
  private agcLevel = 0;
  /** gain applied to the spectrum before the mel log (see AMT_AGC_TARGET_PP) */
  gain = 1;
  /** per key: [lo, hi) FFT bin ranges of its harmonics (KEY_HARMONICS of them, or fewer near Nyquist), flattened as lo0,hi0,lo1,hi1,... */
  private readonly keyBins: Int32Array[];
  /** per key and harmonic: energy over the last KEY_WINDOW hops (ring, [(key * KEY_HARMONICS + h) * KEY_WINDOW + hop % KEY_WINDOW]) */
  private readonly keyEnergy = new Float64Array(N_KEYS * KEY_HARMONICS * KEY_WINDOW);
  /** per sounding key: hops since its onset report */
  private readonly keyAge = new Int32Array(N_KEYS);
  /** quietest recent hop level (peak-to-peak); see FLOOR_RISE_PER_HOP */
  private noiseFloor = Infinity;
  private chain: Promise<unknown> = Promise.resolve();
  private readonly gateThreshold: number;
  private readonly gatePatience: number;

  constructor(
    private readonly session: ort.InferenceSession,
    private readonly melBasis: Float32Array,
    sampleRate: number,
    opts: RealtimeOptions,
  ) {
    this.resampler = new StreamResampler(sampleRate, AMT_SAMPLE_RATE);
    // scipy.signal.get_window("hann", 2048, fftbins=True): periodic Hann
    this.hann = Float64Array.from({ length: WIN }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / WIN));
    const zeros = new Float32Array(2 * 512);
    this.h = new ort.Tensor("float32", zeros.slice(), [2, 1, 512]);
    this.c = new ort.Tensor("float32", zeros.slice(), [2, 1, 512]);
    // their mel_buffer starts as the mel of 5120 zero samples: log(1e-5) everywhere
    this.mel.fill(Math.fround(Math.log(1e-5)));
    this.gateThreshold = opts.gateThreshold ?? AMT_GATE_THRESHOLD;
    this.gatePatience = opts.gatePatience ?? AMT_GATE_PATIENCE;
    this.releaseRatio = 10 ** (-(opts.releaseDb ?? AMT_RELEASE_DB) / 20);
    this.keyRatio = 10 ** (-(opts.keyReleaseDb ?? AMT_KEY_RELEASE_DB) / 10); // energy: power ratio
    this.onsetWeight = opts.onsetWeight ?? AMT_ONSET_WEIGHT;
    this.autoGain = opts.autoGain ?? true;
    const binHz = AMT_SAMPLE_RATE / WIN;
    const nb = WIN / 2 + 1;
    this.keyBins = Array.from({ length: N_KEYS }, (_, k) => {
      const f0 = 440 * 2 ** ((k + 21 - 69) / 12);
      const r = [];
      for (let h = 1; h <= KEY_HARMONICS; h++) {
        const f = f0 * h;
        const lo = Math.max(1, Math.floor(f * 2 ** (-KEY_CENTS / 1200) / binHz));
        const hi = Math.min(nb, Math.max(lo + 1, Math.ceil(f * 2 ** (KEY_CENTS / 1200) / binHz) + 1));
        if (lo < nb) r.push(lo, hi);
      }
      return Int32Array.from(r);
    });
  }

  /**
   * Feed audio (mono, at the stream's sample rate). Calls are processed in order; the promise
   * resolves with the note events produced by every complete hop of this and earlier input.
   */
  push(samples: Float32Array): Promise<NoteEvent[]> {
    const run = this.chain.then(() => this.process(this.resampler.push(samples)));
    this.chain = run.catch(() => undefined);
    return run;
  }

  private async process(x16k: Float32Array): Promise<NoteEvent[]> {
    const buf = new Float32Array(this.pending.length + x16k.length);
    buf.set(this.pending);
    buf.set(x16k, this.pending.length);
    const events: NoteEvent[] = [];
    let o = 0;
    for (; o + AMT_HOP <= buf.length; o += AMT_HOP) await this.hop(buf.subarray(o, o + AMT_HOP), events);
    this.pending = buf.slice(o);
    return events;
  }

  private async hop(x: Float32Array, events: NoteEvent[]): Promise<void> {
    const t0 = performance.now();
    try {
      await this.hopInner(x, events);
    } finally {
      this.computeMs += performance.now() - t0;
    }
  }

  private async hopInner(x: Float32Array, events: NoteEvent[]): Promise<void> {
    const a = this.audio;
    a.copyWithin(0, AMT_HOP);
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < AMT_HOP; i++) a[AUDIO_BUF - AMT_HOP + i] = Math.max(-1, Math.min(1, x[i])); // their assert: |y| <= 1
    for (let i = 0; i < AUDIO_BUF; i++) {
      const v = a[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    this.underThreshold = mx - mn < this.gateThreshold ? this.underThreshold + 1 : 0;
    let hmn = Infinity, hmx = -Infinity;
    for (let i = AUDIO_BUF - AMT_HOP; i < AUDIO_BUF; i++) {
      if (a[i] < hmn) hmn = a[i];
      if (a[i] > hmx) hmx = a[i];
    }
    this.hopLevels.copyWithin(0, 1);
    this.hopLevels[STRIKE_HOPS - 1] = hmx - hmn;
    // from 1e-6 up, so a floor of exact digital silence can still rise when noise starts
    this.noiseFloor = Math.min(hmx - hmn, Math.max(this.noiseFloor, 1e-6) * FLOOR_RISE_PER_HOP);
    if (this.autoGain) {
      this.agcLevel = Math.max(hmx - hmn, this.agcLevel * AGC_DECAY_PER_HOP);
      this.gain = Math.min(
        AMT_AGC_TARGET_PP / Math.max(this.agcLevel, 1e-9),
        AMT_AGC_MAX_GAIN,
        Math.max(1, AGC_NOISE_CEILING_PP / Math.max(this.noiseFloor, 1e-9)), // limits boosting only
      );
      this.gain = Math.max(this.gain, AGC_MIN_GAIN);
    }
    const time = (this.hops + 1 - AMT_DELAY_HOPS) * (AMT_HOP / AMT_SAMPLE_RATE);
    this.hops++;

    if (this.underThreshold > this.gatePatience) {
      // gate closed: model not run, states held (as in online_amt); report every key released
      if (!this.gated) for (const k of this.active.keys()) events.push({ type: "off", pitch: k + 21, time });
      this.active.clear();
      this.gated = true;
      return;
    }
    this.gated = false;

    // newest mel frame from the last 2048 samples
    this.fft.power(a, AUDIO_BUF - WIN, this.hann, this.power, 0);
    const nb = WIN / 2 + 1;
    for (let k = 0; k < nb; k++) this.mag[k] = Math.sqrt(this.power[k] * WIN); // ortho power -> |X|
    for (let k = 0; k < N_KEYS; k++) {
      const b = this.keyBins[k];
      for (let i = 0; i < b.length; i += 2) {
        let e = 0;
        for (let j = b[i]; j < b[i + 1]; j++) e += this.power[j];
        this.keyEnergy[(k * KEY_HARMONICS + i / 2) * KEY_WINDOW + (this.hops % KEY_WINDOW)] = e;
      }
    }
    const mel = this.mel;
    mel.copyWithin(0, N_MELS);
    const base = (MEL_FRAMES - 1) * N_MELS;
    const mb = this.melBasis;
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      const row = m * nb;
      for (let k = 0; k < nb; k++) s += mb[row + k] * this.mag[k];
      mel[base + m] = Math.log(Math.max(s * this.gain, 1e-5));
    }

    const out = await this.session.run({
      mel7: new ort.Tensor("float32", mel.slice(), [1, MEL_FRAMES, N_MELS]),
      h: this.h,
      c: this.c,
      prev: new ort.Tensor("int64", this.prev.slice(), [1, 1, N_KEYS]),
    });
    this.h = out.h_out;
    this.c = out.c_out;
    const p = out.probs.data as Float32Array; // [88,5]
    for (let k = 0; k < N_KEYS; k++) {
      // onset/re-onset weighted (x2 in online_amt), then argmax (first maximum wins, like torch.argmax)
      let best = 0, bv = p[k * N_STATES];
      for (let s = 1; s < N_STATES; s++) {
        const v = s >= 3 ? this.onsetWeight * p[k * N_STATES + s] : p[k * N_STATES + s];
        if (v > bv) {
          bv = v;
          best = s;
        }
      }
      const was = this.states[k];
      this.states[k] = best;
      this.prev[k] = BigInt(best);
      const isOn = best === KeyState.Onset || best === KeyState.Reonset;
      const wasOn = was === KeyState.Onset || was === KeyState.Reonset;
      if (isOn && !wasOn) {
        if (this.active.has(k)) events.push({ type: "off", pitch: k + 21, time });
        events.push({ type: "on", pitch: k + 21, time });
        // the strike is in the newest STRIKE_HOPS hops: the model reports it AMT_DELAY_HOPS late
        let strike = 0;
        for (const l of this.hopLevels) strike = Math.max(strike, l);
        this.active.set(k, strike);
        this.quietHops[k] = 0;
        this.keyAge[k] = 0;
      } else if ((best === KeyState.Off || best === KeyState.Offset) && this.active.has(k)) {
        events.push({ type: "off", pitch: k + 21, time });
        this.active.delete(k);
      }
    }
    out.probs.dispose?.();
    this.releaseDecayed(events, time);
  }

  /**
   * Release on decay. Keys the model still holds are removed from `active` but keep their model
   * state, so the model's own decisions continue unchanged: its later "off" is then silent, and a
   * new strike is still reported as an onset.
   */
  private releaseDecayed(events: NoteEvent[], time: number) {
    if (this.releaseRatio === 0 && this.keyRatio === 0) return;
    const level = this.hopLevels[STRIKE_HOPS - 1];
    const hopS = AMT_HOP / AMT_SAMPLE_RATE;
    // the level is of the newest audio, AMT_DELAY_HOPS ahead of `time`; date the release when the
    // level dropped: AMT_RELEASE_HOPS hops before the newest audio
    const dropped = time + (AMT_DELAY_HOPS - AMT_RELEASE_HOPS) * hopS;
    const floor = this.noiseFloor * AMT_NOISE_MARGIN;
    for (const [k, strike] of this.active) {
      let keyQuiet = this.keyAge[k]++ >= KEY_SETTLE_HOPS && this.keyBins[k].length > 0;
      for (let h = 0; keyQuiet && h < this.keyBins[k].length / 2; h++) {
        const ring = this.keyEnergy.subarray((k * KEY_HARMONICS + h) * KEY_WINDOW, (k * KEY_HARMONICS + h + 1) * KEY_WINDOW);
        let peak = 0;
        for (const v of ring) peak = Math.max(peak, v);
        keyQuiet = ring[this.hops % KEY_WINDOW] < peak * this.keyRatio;
      }
      const levelQuiet = this.releaseRatio > 0 && level < Math.max(strike * this.releaseRatio, floor);
      this.quietHops[k] = keyQuiet || levelQuiet ? this.quietHops[k] + 1 : 0;
      if (this.quietHops[k] >= AMT_RELEASE_HOPS) {
        events.push({ type: "off", pitch: k + 21, time: dropped });
        this.active.delete(k);
      }
    }
  }
}
