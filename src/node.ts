import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import type { TranscriberAssets } from "./transcriber.js";
import type { AudioInput } from "./types.js";
import type { RealtimeAssets } from "./realtime.js";

/** Default model directory shipped with the package (../models relative to dist/ or src/). */
export const DEFAULT_MODEL_DIR = fileURLToPath(new URL("../models/", import.meta.url));

/** Little-endian float32 file contents, independent of host byte order. */
function f32le(b: Uint8Array): Float32Array {
  const out = new Float32Array(b.byteLength / 4);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

export async function loadAssets(dir: string = DEFAULT_MODEL_DIR): Promise<TranscriberAssets> {
  const [backbone, scorer, heads, win, params] = await Promise.all([
    readFile(join(dir, "transkun-backbone.onnx")),
    readFile(join(dir, "transkun-scorer.onnx")),
    readFile(join(dir, "transkun-heads.onnx")),
    readFile(join(dir, "windows.f32")),
    readFile(join(dir, "params.json"), "utf8"),
  ]);
  return { backbone: new Uint8Array(backbone), scorer: new Uint8Array(scorer), heads: new Uint8Array(heads), windows: f32le(win), params: JSON.parse(params) };
}

export async function loadRealtimeAssets(dir: string = DEFAULT_MODEL_DIR): Promise<RealtimeAssets> {
  const [step, mb] = await Promise.all([readFile(join(dir, "amt-step.onnx")), readFile(join(dir, "amt-mel-basis.f32"))]);
  return { step: new Uint8Array(step), melBasis: f32le(mb) };
}

/**
 * Minimal WAV reader: PCM 8/16/24/32-bit integer and 32/64-bit float, any channel count,
 * including WAVE_FORMAT_EXTENSIBLE. For other formats decode with ffmpeg first.
 */
export function decodeWav(buf: Uint8Array): AudioInput {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (o: number) => String.fromCharCode(buf[o], buf[o + 1], buf[o + 2], buf[o + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a RIFF/WAVE file");
  let fmt: { format: number; channels: number; rate: number; bits: number } | null = null;
  let off = 12;
  while (off + 8 <= buf.length) {
    const id = tag(off);
    const size = dv.getUint32(off + 4, true);
    const body = off + 8;
    if (id === "fmt ") {
      let format = dv.getUint16(body, true);
      if (format === 0xfffe) format = dv.getUint16(body + 24, true); // extensible: subformat GUID
      fmt = { format, channels: dv.getUint16(body + 2, true), rate: dv.getUint32(body + 4, true), bits: dv.getUint16(body + 14, true) };
    } else if (id === "data") {
      if (!fmt) throw new Error("WAV data chunk before fmt chunk");
      const { format, channels, rate, bits } = fmt;
      const bps = bits / 8;
      const avail = Math.min(size, buf.length - body);
      const n = Math.floor(avail / (bps * channels));
      const out = Array.from({ length: channels }, () => new Float32Array(n));
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < channels; c++) {
          const o = body + (i * channels + c) * bps;
          let v: number;
          if (format === 3 && bits === 32) v = dv.getFloat32(o, true);
          else if (format === 3 && bits === 64) v = dv.getFloat64(o, true);
          else if (format === 1 && bits === 16) v = dv.getInt16(o, true) / 32768;
          else if (format === 1 && bits === 24) v = (((dv.getUint8(o + 2) << 24) | (dv.getUint8(o + 1) << 16) | (dv.getUint8(o) << 8)) >> 8) / 8388608;
          else if (format === 1 && bits === 32) v = dv.getInt32(o, true) / 2147483648;
          else if (format === 1 && bits === 8) v = (dv.getUint8(o) - 128) / 128;
          else throw new Error(`unsupported WAV encoding: format ${format}, ${bits} bit`);
          out[c][i] = v;
        }
      }
      return { channels: out, sampleRate: rate };
    }
    off = body + size + (size & 1);
  }
  throw new Error("WAV has no data chunk");
}
