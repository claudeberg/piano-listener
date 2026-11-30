# transkun-web

Polyphonic piano transcription (audio → notes with onset, offset, velocity, plus sustain/soft pedal) for TypeScript, running in Node and the browser on **onnxruntime-web (WASM)**. It is a port of **Transkun 2.0** (Yan & Duan, ISMIR 2024; MIT), with no Python at runtime.

There is no polyphony limit. Each of the 88 keys is decoded as its own track by a semi-CRF, so any number of simultaneous notes can be reported. The regression fixture contains 6-, 8- and 10-note chords and the test asserts ≥ 8 simultaneous notes.

## Why this model

| Option | Runtime | Piano accuracy (MAESTRO) | Notes |
|---|---|---|---|
| **Transkun 2.0** (this) | ONNX → onnxruntime-web | note-onset F1 **0.983** (v3, shipped checkpoint) | MIT; weights ship in the PyPI wheel |
| ByteDance high-res (Kong et al.) | ONNX (used by Pianolyze) | onset F1 0.967 (paper) | weights on Zenodo/HF (both unreachable from my build sandbox) |
| Magenta Onsets & Frames | TF.js (`@magenta/music`) | older (2018–19) model, lower than both above (not re-checked) | library unmaintained |
| Spotify Basic Pitch | TF.js (`@spotify/basic-pitch`) | no piano benchmark checked | multi-instrument and tiny; not trained specifically for piano |

The F1 figures are the authors' published numbers; I did not re-measure them on MAESTRO. The shipped checkpoint is "V2 No Pedal Ext": offsets are key releases, not extended by the pedal. Its onset+offset F1 is 0.815 under the pedal-extended MAESTRO convention.

## Exactness: what was verified

The port reproduces the PyTorch reference (`transkun` 2.0.1 from PyPI):

| Check | Result |
|---|---|
| ONNX vs PyTorch, one 16 s segment | interval scores: max abs diff 1.8 on values ~1470 (~1e-5 relative to the score scale); context max diff 1.8e-3; 0 note/no-note flips |
| TS front end (FFT, windows, normalisation) vs numpy | max relative error 1e-7 |
| TS Viterbi vs `transkun.CRF.viterbiBackward` | identical paths (unit test on random scores) |
| Full pipeline, 40 s Liszt recording | 497/497 notes match. 496 match within 2e-5 s; one is 6 ms off because of a measured near-tie in the decoder (margin 0.002 out of 19.6) that the ORT-WASM vs PyTorch float differences flip. 2 velocities differ by 1. |
| Full pipeline, synthetic stress fixture (213 notes, 6–10-note chords) | 182/182 notes match, max onset diff 7e-6 s, velocity identical |

"Exact" here means identical to the reference model. It does not mean perfect transcription: against ground truth on the synthetic stress fixture (FluidR3 GM piano), onset precision is 0.995 and recall 0.85. All misses are soft notes inside loud chords, mostly an octave or fifth above a louder note. The same notes are missed by the Python reference. The arpeggio, repeated-note and cluster sections score 100%, 100% and 17/18. Real recordings resemble the training data (MAESTRO) more than a GM soundfont does.

## Use

### Node

```ts
import { PianoTranscriber, toMidi } from "transkun-web";
import { loadAssets, decodeWav } from "transkun-web/node";
import { readFileSync, writeFileSync } from "node:fs";

const tr = await PianoTranscriber.create(await loadAssets(), { numThreads: 4 });
const { notes, pedals } = await tr.transcribe(decodeWav(readFileSync("in.wav")));
writeFileSync("out.mid", toMidi({ notes, pedals }));
```

CLI: `transkun-web in.wav --midi out.mid --json out.json [--threads n]`. The input must be WAV, so convert other formats first with `ffmpeg -i in.mp3 in.wav`.

### Browser

```ts
import { PianoTranscriber, fetchAssets } from "transkun-web";
const tr = await PianoTranscriber.create(await fetchAssets("/models/"));
const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await file.arrayBuffer());
const result = await tr.transcribe({
  channels: [...Array(buf.numberOfChannels)].map((_, c) => buf.getChannelData(c)),
  sampleRate: buf.sampleRate,
});
```

Run it in a Web Worker; see `demo/` (`npm run demo`). Serve the files in `models/` (56 MB total) yourself. WASM threads need the page to be cross-origin isolated (`COOP: same-origin`, `COEP: require-corp`); the demo's Vite config sets both.

### Output

`notes: { pitch (21–108), start, end, velocity }[]` and `pedals: { controller (64 sustain | 67 soft), start, end, value }[]`. Times are in seconds. A note's `end` is the key release; if you want sounding length, apply the sustain pedal yourself.

Any sample rate is accepted. Non-44.1 kHz input goes through a Kaiser-windowed sinc resampler (32 zero crossings, β = 9).

## Performance and memory (measured, 2-core cloud VM, Node 22)

| | |
|---|---|
| Speed | 40 s of audio in ~61 s with 2 threads; ~105 s with 1 thread |
| Per 16 s segment | backbone ≈ 8.9 s (2 thr) / 14.5 s (1 thr); front end 0.3 s; Viterbi 0.06 s |
| Native ORT, same graph, 1 thread | 4.2 s per segment, so WASM is ~3.4× slower than native |
| Peak RSS | ~1.4 GB. The backbone alone needs ~1 GB even in native ORT, an inherent cost of 16 s segments. |

Audio is processed in 16 s segments stepped by 8 s, so every second of audio goes through the model twice. That is how the reference works, and changing it would change the output. Wall time scales with threads. `executionProviders: ["webgpu"]` is exposed but **not tested**: there was no GPU in the build environment.

## Layout

```
src/fft.ts         real FFT → ortho power spectrum (float64)
src/frontend.ts    framing, per-segment gain normalisation, 6 learned windows, channel averaging
src/decode.ts      semi-CRF Viterbi (port of viterbiBackward, float32 recursion like torch)
src/transcriber.ts segment loop, ONNX runs, velocity/offset heads, cross-segment merge, overlap resolution
src/midi.ts        Standard MIDI File writer (960 PPQ, 120 BPM, CC64/CC67)
src/resample.ts    sinc resampler
src/node.ts        model loading from disk + WAV reader (PCM 8/16/24/32, float 32/64)
models/            transkun-backbone.onnx (52.7 MB), transkun-scorer.onnx, transkun-heads.onnx, windows.f32, params.json
tools/             export.py (PyPI weights → ONNX), parity.py, run_ref.py, compare.py, eval.py, make_stress.py
test/              unit tests + end-to-end regression against the PyTorch output
```

The model is split into three graphs because `torch.fft` and the semi-CRF decoder can't be exported to ONNX, and because scoring all 90 tracks at once would create a 172 MB tensor. The scorer runs over groups of 15 tracks (`scoreGroup` option).

## Regenerating models / reference

```
pip install transkun torch torchaudio onnx onnxruntime moduleconf soundfile
python3 tools/export.py                          # writes models/
python3 tools/parity.py [audio.wav]              # ONNX vs PyTorch on one segment
python3 tools/run_ref.py in.wav ref.json         # Python reference transcription (44.1 kHz WAV)
python3 tools/compare.py ref.json ts.json        # note-by-note diff
npm test                                         # SKIP_E2E=1 to skip the ~1 min end-to-end test
```

## Licenses

Transkun code and weights: MIT © 2021 Yujia Yan. onnxruntime-web: MIT. This port: MIT.
