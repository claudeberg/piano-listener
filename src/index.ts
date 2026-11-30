import type { TranscriberAssets } from "./transcriber.js";

export { PianoTranscriber } from "./transcriber.js";
export type { TranscriberAssets, TranscriberOptions, TranscribeOptions } from "./transcriber.js";
export type { Note, PedalEvent, Transcription, AudioInput, TranskunParams } from "./types.js";
export { toMidi } from "./midi.js";
export { resample } from "./resample.js";

export interface FetchAssetsOptions {
  /**
   * Download progress over all model files. `total` is undefined until every response has
   * reported a Content-Length (servers that compress on the fly may not send one).
   */
  onProgress?: (loaded: number, total: number | undefined) => void;
  signal?: AbortSignal;
}

/**
 * Fetch the model assets (browser). `baseUrl` must point at a directory containing
 * transkun-backbone.onnx, transkun-scorer.onnx, transkun-heads.onnx, windows.f32 and params.json.
 */
export async function fetchAssets(baseUrl: string, opts: FetchAssetsOptions = {}): Promise<TranscriberAssets> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const names = ["transkun-backbone.onnx", "transkun-scorer.onnx", "transkun-heads.onnx", "windows.f32", "params.json"];
  const responses = await Promise.all(
    names.map(async (name) => {
      const r = await fetch(base + name, { signal: opts.signal });
      if (!r.ok) throw new Error(`fetch ${base + name}: HTTP ${r.status}`);
      return r;
    }),
  );
  const lengths = responses.map((r) => Number(r.headers.get("Content-Length") ?? NaN));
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
  const [backbone, scorer, heads, windows, params] = await Promise.all(responses.map(read));
  return {
    backbone,
    scorer,
    heads,
    // little-endian f32; every browser target is little-endian
    windows: new Float32Array(windows.buffer, windows.byteOffset, windows.byteLength / 4),
    params: JSON.parse(new TextDecoder().decode(params)),
  };
}
