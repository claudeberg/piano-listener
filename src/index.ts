import type { TranscriberAssets } from "./transcriber.js";
import type { RealtimeAssets } from "./realtime.js";

export { PianoTranscriber } from "./transcriber.js";
export type { TranscriberAssets, TranscriberOptions, TranscribeOptions } from "./transcriber.js";
export type { Note, PedalEvent, Transcription, AudioInput, TranskunParams } from "./types.js";
export { toMidi } from "./midi.js";
export { resample, StreamResampler } from "./resample.js";
export {
  RealtimeTranscriber,
  RealtimeStream,
  KeyState,
  AMT_SAMPLE_RATE,
  AMT_HOP,
  AMT_DELAY_HOPS,
  AMT_GATE_THRESHOLD,
  AMT_GATE_PATIENCE,
  AMT_RELEASE_DB,
  AMT_RELEASE_HOPS,
  AMT_KEY_RELEASE_DB,
  AMT_ONSET_WEIGHT,
  AMT_ONSET_WEIGHT_REFERENCE,
  AMT_NOISE_MARGIN,
} from "./realtime.js";
export type { RealtimeAssets, RealtimeOptions, NoteEvent } from "./realtime.js";

export interface FetchAssetsOptions {
  /**
   * Download progress over all model files, in decompressed bytes. `total` is undefined when a
   * response has no Content-Length or is content-encoded (its Content-Length is the compressed size).
   */
  onProgress?: (loaded: number, total: number | undefined) => void;
  signal?: AbortSignal;
}

/** Download files from `base` with combined progress; resolves with their bytes in order. */
async function fetchFiles(base: string, names: string[], opts: FetchAssetsOptions): Promise<Uint8Array<ArrayBuffer>[]> {
  const dir = base.endsWith("/") ? base : base + "/";
  const responses = await Promise.all(
    names.map(async (name) => {
      const r = await fetch(dir + name, { signal: opts.signal });
      if (!r.ok) throw new Error(`fetch ${dir + name}: HTTP ${r.status}`);
      return r;
    }),
  );
  // Content-Length is the size on the wire; with Content-Encoding (e.g. gzip from GitHub Pages)
  // the body is counted after decompression, so the total is unknown in that case.
  const lengths = responses.map((r) =>
    (r.headers.get("Content-Encoding") ?? "identity") === "identity" ? Number(r.headers.get("Content-Length") ?? NaN) : NaN,
  );
  const total = lengths.every((n) => Number.isFinite(n) && n > 0) ? lengths.reduce((a, b) => a + b, 0) : undefined;
  const loadedPer = new Array<number>(names.length).fill(0);
  const report = () => opts.onProgress?.(loadedPer.reduce((a, b) => a + b, 0), total);
  const read = async (r: Response, i: number): Promise<Uint8Array<ArrayBuffer>> => {
    if (!r.body) {
      const b = new Uint8Array(await r.arrayBuffer());
      loadedPer[i] = b.byteLength;
      report();
      return b;
    }
    const chunks: Uint8Array[] = [];
    const reader = r.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loadedPer[i] += value.byteLength;
      report();
    }
    const out = new Uint8Array(loadedPer[i]);
    let o = 0;
    for (const c of chunks) {
      out.set(c, o);
      o += c.byteLength;
    }
    return out;
  };
  return Promise.all(responses.map(read));
}

/** little-endian f32; every browser target is little-endian */
const f32 = (b: Uint8Array<ArrayBuffer>) => new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);

/**
 * Fetch the offline (Transkun) model (browser). `baseUrl` must point at a directory containing
 * transkun-backbone.onnx, transkun-scorer.onnx, transkun-heads.onnx, windows.f32 and params.json.
 */
export async function fetchAssets(baseUrl: string, opts: FetchAssetsOptions = {}): Promise<TranscriberAssets> {
  const [backbone, scorer, heads, windows, params] = await fetchFiles(
    baseUrl,
    ["transkun-backbone.onnx", "transkun-scorer.onnx", "transkun-heads.onnx", "windows.f32", "params.json"],
    opts,
  );
  return { backbone, scorer, heads, windows: f32(windows), params: JSON.parse(new TextDecoder().decode(params)) };
}

/** Fetch the realtime model (browser): amt-step.onnx and amt-mel-basis.f32 under `baseUrl`. */
export async function fetchRealtimeAssets(baseUrl: string, opts: FetchAssetsOptions = {}): Promise<RealtimeAssets> {
  const [step, melBasis] = await fetchFiles(baseUrl, ["amt-step.onnx", "amt-mel-basis.f32"], opts);
  return { step, melBasis: f32(melBasis) };
}
