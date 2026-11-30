#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { availableParallelism } from "node:os";
import { PianoTranscriber } from "./transcriber.js";
import { toMidi } from "./midi.js";
import { loadAssets, decodeWav, DEFAULT_MODEL_DIR } from "./node.js";

const usage = `usage: piano-listener <input.wav> [--midi out.mid] [--json out.json] [--models dir] [--threads n]
Input must be WAV (convert other formats with: ffmpeg -i in.mp3 out.wav).`;

async function main() {
  const args = process.argv.slice(2);
  const opt = (name: string) => {
    const i = args.indexOf(name);
    if (i < 0) return undefined;
    const v = args[i + 1];
    if (!v || v.startsWith("--")) throw new Error(`${name} needs a value\n${usage}`);
    args.splice(i, 2);
    return v;
  };
  const midiPath = opt("--midi");
  const jsonPath = opt("--json");
  const modelDir = opt("--models") ?? DEFAULT_MODEL_DIR;
  const threadsArg = opt("--threads");
  const numThreads = threadsArg === undefined ? availableParallelism() : Number(threadsArg);
  if (!Number.isInteger(numThreads) || numThreads < 1) throw new Error(`--threads must be a positive integer\n${usage}`);
  if (args.length !== 1) throw new Error(usage);

  const audio = decodeWav(new Uint8Array(await readFile(args[0])));
  const t0 = performance.now();
  const tr = await PianoTranscriber.create(await loadAssets(modelDir), { numThreads });
  const t1 = performance.now();
  const result = await tr.transcribe(audio, {
    onProgress: (d, n) => process.stderr.write(`\rsegment ${d}/${n}`),
  });
  const t2 = performance.now();
  const dur = audio.channels[0].length / audio.sampleRate;
  process.stderr.write(
    `\n${result.notes.length} notes, ${result.pedals.length} pedal events; ` +
      `load ${((t1 - t0) / 1000).toFixed(1)} s, transcribe ${((t2 - t1) / 1000).toFixed(1)} s for ${dur.toFixed(1)} s audio\n`,
  );
  if (midiPath) await writeFile(midiPath, toMidi(result));
  if (jsonPath) await writeFile(jsonPath, JSON.stringify(result, null, 1));
  if (!midiPath && !jsonPath) process.stdout.write(JSON.stringify(result) + "\n");
  await tr.dispose();
}

main().catch((e) => {
  process.stderr.write(`${e instanceof Error ? e.message : e}\n`);
  process.exit(1);
});
