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
  private readonly active = new Set<number>();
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
    const time = (this.hops + 1 - AMT_DELAY_HOPS) * (AMT_HOP / AMT_SAMPLE_RATE);
    this.hops++;

    if (this.underThreshold > this.gatePatience) {
      // gate closed: model not run, states held (as in online_amt); report every key released
      if (!this.gated) for (const k of this.active) events.push({ type: "off", pitch: k + 21, time });
      this.active.clear();
      this.gated = true;
      return;
    }
    this.gated = false;

    // newest mel frame from the last 2048 samples
    this.fft.power(a, AUDIO_BUF - WIN, this.hann, this.power, 0);
    const nb = WIN / 2 + 1;
    for (let k = 0; k < nb; k++) this.mag[k] = Math.sqrt(this.power[k] * WIN); // ortho power -> |X|
    const mel = this.mel;
    mel.copyWithin(0, N_MELS);
    const base = (MEL_FRAMES - 1) * N_MELS;
    const mb = this.melBasis;
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      const row = m * nb;
      for (let k = 0; k < nb; k++) s += mb[row + k] * this.mag[k];
      mel[base + m] = Math.log(Math.max(s, 1e-5));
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
      // onset/re-onset x2, then argmax (first maximum wins, like torch.argmax)
      let best = 0, bv = p[k * N_STATES];
      for (let s = 1; s < N_STATES; s++) {
        const v = s >= 3 ? 2 * p[k * N_STATES + s] : p[k * N_STATES + s];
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
        this.active.add(k);
      } else if ((best === KeyState.Off || best === KeyState.Offset) && this.active.has(k)) {
        events.push({ type: "off", pitch: k + 21, time });
        this.active.delete(k);
      }
    }
    out.probs.dispose?.();
  }
}
