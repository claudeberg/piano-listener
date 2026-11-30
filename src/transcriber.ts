import * as ort from "onnxruntime-web";
import { FrontEnd } from "./frontend.js";
import { viterbiBackward } from "./decode.js";
import { resample } from "./resample.js";
import type { AudioInput, Note, PedalEvent, Transcription, TranskunParams } from "./types.js";

/** Model files. Strings are URLs (browser) or file paths (Node), bytes are used as-is. */
export interface TranscriberAssets {
  backbone: string | Uint8Array;
  scorer: string | Uint8Array;
  heads: string | Uint8Array;
  windows: Float32Array;
  params: TranskunParams;
}

export interface TranscriberOptions {
  /** onnxruntime-web execution providers, default ["wasm"]. "webgpu" needs the onnxruntime-web/webgpu build. */
  executionProviders?: ort.InferenceSession.SessionOptions["executionProviders"];
  /**
   * WASM worker threads. Global to onnxruntime-web and only honoured before the first session is
   * created. In browsers threads need a cross-origin-isolated page (COOP/COEP headers).
   * Default: onnxruntime-web's own default.
   */
  numThreads?: number;
  /**
   * Symbols (88 keys + 2 pedals) scored per scorer run. The score tensor per run is
   * scoreGroup * 691 * 691 * 4 bytes (1.9 MB per symbol), so this trades peak memory for
   * per-call overhead. Default 15 (6 runs per segment, ~29 MB per score tensor).
   */
  scoreGroup?: number;
}

export interface TranscribeOptions {
  /** Called after each 16 s segment (segments advance in 8 s steps). */
  onProgress?: (done: number, total: number) => void;
  /** Abort between segments. */
  signal?: AbortSignal;
}

/** Internal event, mirrors transkun.Data.Note including the boundary flags. */
interface Ev {
  pitch: number;
  start: number;
  end: number;
  velocity: number;
  hasOnset: boolean;
  hasOffset: boolean;
}

const evOrder = (a: Ev, b: Ev) => a.start - b.start || a.end - b.end || a.pitch - b.pitch;

/** Mean of a ContinuousBernoulli(logits) exactly as torch computes it (lims 0.499/0.501). */
function cbMean(logit: number): number {
  const p = 1 / (1 + Math.exp(-logit));
  if (p <= 0.499 || p > 0.501) return p / (2 * p - 1) + 1 / (Math.log1p(-p) - Math.log(p));
  const x = p - 0.5;
  return 0.5 + (1 / 3 + (16 / 45) * x * x) * x;
}

export class PianoTranscriber {
  private constructor(
    private readonly params: TranskunParams,
    private readonly backbone: ort.InferenceSession,
    private readonly scorer: ort.InferenceSession,
    private readonly heads: ort.InferenceSession,
    private readonly frontEnd: FrontEnd,
    private readonly scoreGroup: number,
  ) {}

  static async create(assets: TranscriberAssets, options: TranscriberOptions = {}): Promise<PianoTranscriber> {
    const p = assets.params;
    const scoreGroup = options.scoreGroup ?? 15;
    if (!Number.isInteger(scoreGroup) || scoreGroup < 1) throw new Error(`scoreGroup must be a positive integer, got ${scoreGroup}`);
    if (options.numThreads !== undefined) ort.env.wasm.numThreads = options.numThreads;
    const so: ort.InferenceSession.SessionOptions = {
      executionProviders: options.executionProviders ?? ["wasm"],
      graphOptimizationLevel: "all",
    };
    // Two branches because InferenceSession.create is overloaded on string (URL) vs bytes.
    const open = (m: string | Uint8Array) =>
      typeof m === "string" ? ort.InferenceSession.create(m, so) : ort.InferenceSession.create(m, so);
    // sequential: concurrent session creation would hold every model's build buffers at once
    const backbone = await open(assets.backbone);
    const scorer = await open(assets.scorer);
    const heads = await open(assets.heads);
    const fe = new FrontEnd(
      { hopSize: p.hopSize, windowSize: p.windowSize, nWindows: p.nWindows, nFrames: p.segmentFrames },
      assets.windows,
    );
    if (fe.nBins !== p.nBins) throw new Error(`params.nBins ${p.nBins} != windowSize/2+1 ${fe.nBins}`);
    return new PianoTranscriber(p, backbone, scorer, heads, fe, scoreGroup);
  }

  async dispose(): Promise<void> {
    await Promise.all([this.backbone.release(), this.scorer.release(), this.heads.release()]);
  }

  /** Port of transkun.ModelTransformer.TransKun.transcribe (discardSecondHalf=false, mergeIncompleteEvent=true). */
  async transcribe(audio: AudioInput, opts: TranscribeOptions = {}): Promise<Transcription> {
    const p = this.params;
    if (audio.channels.length === 0) throw new Error("audio has no channels");
    const len = audio.channels[0].length;
    for (const c of audio.channels) if (c.length !== len) throw new Error("channels differ in length");
    const chans = audio.channels.map((c) => resample(c, audio.sampleRate, p.fs));
    const nIn = chans[0].length;

    const padTimeBegin = p.segmentSizeInSecond - p.segmentHopSizeInSecond; // 8 s
    const padSamples = Math.ceil(padTimeBegin * p.fs);
    const nSample = nIn + 2 * padSamples;
    const stepSize = Math.ceil((p.segmentHopSizeInSecond * p.fs) / p.hopSize) * p.hopSize;
    const segmentSize = p.segmentSamples;
    const stepFrames = Math.trunc(stepSize / p.hopSize);
    const lastFrameIdx = Math.round(segmentSize / p.hopSize);
    const nSym = p.targetMIDIPitch.length;
    const T = p.segmentFrames;
    const frameDur = p.hopSize / p.fs;

    let startPos: number[] = new Array(nSym).fill(Math.floor((padTimeBegin * p.fs) / p.hopSize));
    const byType = new Map<number, Ev[]>();
    const total = Math.ceil(nSample / stepSize);
    let done = 0;

    for (let i = 0; i < nSample; i += stepSize) {
      opts.signal?.throwIfAborted();
      const beginTime = i / p.fs - padTimeBegin;
      // slice of the padded signal [i, i+segmentSize), zero-padded at the end
      const seg = chans.map((c) => {
        const s = new Float32Array(segmentSize);
        const srcStart = i - padSamples; // index into unpadded input
        const a = Math.max(0, srcStart);
        const b = Math.min(nIn, srcStart + segmentSize);
        if (b > a) s.set(c.subarray(a, b), a - srcStart);
        return s;
      });

      const power = this.frontEnd.compute(seg);
      const bbOut = await this.backbone.run({ power: new ort.Tensor("float32", power, [1, T, p.nWindows, p.nBins]) });
      const ctxTensor = bbOut.ctx;
      const ctx = ctxTensor.data as Float32Array; // [nSym, T, D]
      const D = p.ctxDim;
      const paths: Array<Array<[number, number]>> = [];
      for (let g0 = 0; g0 < nSym; g0 += this.scoreGroup) {
        const g1 = Math.min(nSym, g0 + this.scoreGroup);
        const sc = await this.scorer.run({
          ctx: new ort.Tensor("float32", ctx.subarray(g0 * T * D, g1 * T * D), [g1 - g0, T, D]),
        });
        paths.push(...viterbiBackward(sc.scoreT.data as Float32Array, g1 - g0, T, startPos.slice(g0, g1)));
        sc.scoreT.dispose?.();
      }
      const { events, lastP } = await this.attributes(paths, ctx, T, lastFrameIdx, frameDur);
      ctxTensor.dispose?.();
      startPos = lastP.map((k) => Math.max(k - stepFrames, 0));

      for (const e of events) {
        e.start += beginTime;
        e.end += beginTime;
        e.start = Math.max(e.start, 0);
        e.end = Math.max(e.end, e.start);
      }
      for (const e of events) {
        let list = byType.get(e.pitch);
        if (!list) byType.set(e.pitch, (list = []));
        if (list.length > 0) {
          const last = list[list.length - 1];
          if (e.start < last.end) {
            if (e.hasOnset) list[list.length - 1] = e;
            else {
              last.hasOffset = e.hasOffset;
              last.end = Math.max(e.end, last.end);
            }
            continue;
          }
        }
        if (e.hasOnset) list.push(e);
      }
      done++;
      opts.onProgress?.(done, total);
    }

    for (const list of byType.values()) if (list.length > 0) list[list.length - 1].hasOffset = true;
    const all: Ev[] = [];
    for (const list of byType.values()) for (const e of list) if (e.hasOffset) all.push(e);
    const resolved = resolveOverlapping(all);

    const notes: Note[] = [];
    const pedals: PedalEvent[] = [];
    for (const e of resolved) {
      if (e.pitch > 0) notes.push({ pitch: e.pitch, start: e.start, end: e.end, velocity: e.velocity });
      else pedals.push({ controller: -e.pitch as 64 | 67, start: e.start, end: e.end, value: e.velocity });
    }
    return { notes, pedals };
  }

  /** Velocity + sub-frame onset/offset refinement for every decoded interval (transcribeFrames). */
  private async attributes(
    paths: Array<Array<[number, number]>>,
    ctx: Float32Array,
    T: number,
    lastFrameIdx: number,
    frameDur: number,
  ): Promise<{ events: Ev[]; lastP: number[] }> {
    const p = this.params;
    const D = p.ctxDim;
    const nSym = paths.length;
    let n = 0;
    for (const path of paths) n += path.length;
    const lastP: number[] = new Array(nSym).fill(0);
    if (n === 0) return { events: [], lastP };

    const a = new Float32Array(n * D);
    const b = new Float32Array(n * D);
    let r = 0;
    for (let s = 0; s < nSym; s++) {
      for (const [on, off] of paths[s]) {
        a.set(ctx.subarray((s * T + on) * D, (s * T + on + 1) * D), r * D);
        b.set(ctx.subarray((s * T + off) * D, (s * T + off + 1) * D), r * D);
        r++;
      }
    }
    const out = await this.heads.run({
      onsetCtx: new ort.Tensor("float32", a, [n, D]),
      offsetCtx: new ort.Tensor("float32", b, [n, D]),
    });
    const vel = out.velocityLogits.data as Float32Array; // [n,128]
    const of = out.ofRaw.data as Float32Array; // [n,4]: onset/offset value logits, onset/offset presence logits

    const events: Ev[] = [];
    let k = 0;
    for (let s = 0; s < nSym; s++) {
      const pitch = p.targetMIDIPitch[s];
      let lastEnd = 0;
      let curLastP = 0;
      for (const [on, off] of paths[s]) {
        let velocity = 0;
        for (let v = 1, best = vel[k * 128]; v < 128; v++) {
          if (vel[k * 128 + v] > best) {
            best = vel[k * 128 + v];
            velocity = v;
          }
        }
        const ofOn = Math.min(0.5, Math.max(-0.5, (cbMean(of[k * 4]) - 0.5) / 0.99));
        const ofOff = Math.min(0.5, Math.max(-0.5, (cbMean(of[k * 4 + 1]) - 0.5) / 0.99));
        const hasOnset = on > 0 || of[k * 4 + 2] > 0;
        const hasOffset = off < lastFrameIdx || of[k * 4 + 3] > 0;
        let start = (on + ofOn) * frameDur;
        let end = (off + ofOff) * frameDur;
        start = Math.max(start, lastEnd);
        end = Math.max(end, start + 1e-8);
        lastEnd = end;
        events.push({ pitch, start, end, velocity, hasOnset, hasOffset });
        if (hasOffset) curLastP = off;
        k++;
      }
      lastP[s] = curLastP;
    }
    out.velocityLogits.dispose?.();
    out.ofRaw.dispose?.();
    events.sort(evOrder); // Array.prototype.sort is stable, like Python's sort
    return { events, lastP };
  }
}

/** Port of transkun.Data.resolveOverlapping: truncate overlaps per pitch, drop empty notes. */
function resolveOverlapping(events: Ev[]): Ev[] {
  events.sort(evOrder);
  const lastIdx = new Map<number, number>();
  const out: Ev[] = [];
  for (const e of events) {
    const li = lastIdx.get(e.pitch);
    if (li !== undefined && out[li].end > e.start) out[li].end = e.start;
    lastIdx.set(e.pitch, out.length);
    out.push(e);
  }
  out.sort(evOrder);
  return out.filter((e) => e.start < e.end);
}
