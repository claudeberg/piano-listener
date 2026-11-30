# Piano Listener

Polyphonic piano transcription in TypeScript for the browser and Node, on **onnxruntime-web (WASM)**. Two models:

| | Realtime (`RealtimeTranscriber`) | Offline (`PianoTranscriber`) |
|---|---|---|
| Model | Kwon, Jeong & Nam, autoregressive multi-state note model (ISMIR 2020); weights from [jdasam/online_amt](https://github.com/jdasam/online_amt) (MIT) | Transkun 2.0, Yan & Duan (ISMIR 2024, MIT) |
| Latency | 160 ms model delay + ≤ 32 ms hop + compute (~6–8 ms per hop measured on a 2-core VM) | offline: 16 s windows in 8 s steps |
| Output | per-key state every 32 ms → note on/off events | notes with velocity, sustain/soft pedal |
| Onset F1, synthetic Bach (176 notes) | 0.991 (same in Chrome on the live site) | 1.000 (Chrome, live site) |
| Onset F1, dense 6–10-note chords (213 notes) | 0.77–0.80, depending on the resampling filter in front of the model (0.764 measured in Chrome) | 0.916 |
| Onset F1, real Liszt recording, vs Transkun's output | 0.912 | (reference) |

Neither model has a polyphony limit: both decode each of the 88 keys independently.

**Demo site:** https://claudeberg.github.io/piano-listener/ (`site/`, deployed by `.github/workflows/deploy.yml`). It offers live listening (microphone, or example clips played through the speakers, scored against their notes) a "Practice a song" wait mode (the piano learner's songs; the song waits for the shown keys) to compare the wait-mode note detectors on a real setup, and accurate offline transcription of files with MIDI download.

**Binary files are stored in Git LFS** (`.gitattributes`); run `git lfs install` before cloning.

## Realtime model

`src/realtime.ts` ports the streaming loop of online_amt's `OnlineTranscriber`. Per 512-sample hop at 16 kHz, it:

1. takes the mel spectrum of the newest 2048 samples;
2. runs the CNN over the last 7 mel frames, which gives 3 frames of lookahead;
3. runs one step of the 2-layer LSTM, fed with the previous key states;
4. picks 5 states per key, with onset and re-onset probabilities ×2 before the argmax (their decision rule).

Their silence gate is kept: the model pauses after 3.2 s with peak-to-peak below 0.05, and the gate is configurable.

```ts
import { RealtimeTranscriber, fetchRealtimeAssets } from "piano-listener";
const tr = await RealtimeTranscriber.create(await fetchRealtimeAssets("/models/"));
const stream = tr.stream(audioContext.sampleRate);          // any rate; resampled to 16 kHz
const events = await stream.push(block);                     // [{type:"on"|"off", pitch, time}]
```

Event `time` is latency-compensated: it is when the key was played on the stream's timeline, reported about 160–200 ms later.

Verification: `test/realtime.test.ts` checks per-hop states against `tools/online_amt_ref.py`, and all 933 hops × 88 keys of the chord fixture are identical. It also checks that arbitrary input chunking gives identical events. `tools/online_amt_ref.py` is a line-by-line re-implementation of the authors' streaming code, not their code itself: it loads only the weights, through PyTorch's safe loader. The checkpoint differs from the paper's best configuration (LSTM 512 instead of 768), so the paper's 0.9467 MAESTRO onset F1 does not transfer directly. The F1 figures above are my own measurements.

## Offline model (Transkun 2.0)

### Why this model

| Option | Runtime | Piano accuracy (MAESTRO) | Notes |
|---|---|---|---|
| **Transkun 2.0** (this) | ONNX → onnxruntime-web | note-onset F1 **0.983** (v3, shipped checkpoint) | MIT; weights ship in the PyPI wheel |
| ByteDance high-res (Kong et al.) | ONNX (used by Pianolyze) | onset F1 0.967 (paper) | weights on Zenodo/HF (both unreachable from my build sandbox) |
| Magenta Onsets & Frames | TF.js (`@magenta/music`) | older (2018–19) model, lower than both above (not re-checked) | library unmaintained |
| Spotify Basic Pitch | TF.js (`@spotify/basic-pitch`) | no piano benchmark checked | multi-instrument and tiny; not trained specifically for piano |

The F1 figures are the authors' published numbers; I did not re-measure them on MAESTRO. The shipped checkpoint is "V2 No Pedal Ext": offsets are key releases, not extended by the pedal. Its onset+offset F1 is 0.815 under the pedal-extended MAESTRO convention.

### Exactness: what was verified

The port reproduces the PyTorch reference (`transkun` 2.0.1 from PyPI):

| Check | Result |
|---|---|
| ONNX vs PyTorch, one 16 s segment | interval scores: max abs diff 1.8 on values ~1470 (~1e-5 relative to the score scale); context max diff 1.8e-3; 0 note/no-note flips |
| TS front end (FFT, windows, normalisation) vs numpy | max relative error 1e-7 |
| TS Viterbi vs `transkun.CRF.viterbiBackward` | identical paths (unit test on random scores) |
| Full pipeline, 40 s Liszt recording | 497/497 notes match. 496 match within 2e-5 s; one is 6 ms off because of a measured near-tie in the decoder (margin 0.002 out of 19.6) that the ORT-WASM vs PyTorch float differences flip. 2 velocities differ by 1. |
| Full pipeline, synthetic stress fixture (213 notes, 6–10-note chords) | 182/182 notes match, max onset diff 7e-6 s, velocity identical |

"Exact" here means identical to the reference model. It does not mean perfect transcription: against ground truth on the synthetic stress fixture (FluidR3 GM piano), onset precision is 0.995 and recall 0.85. All misses are soft notes inside loud chords, mostly an octave or fifth above a louder note. The same notes are missed by the Python reference. The arpeggio, repeated-note and cluster sections score 100%, 100% and 17/18. Real recordings resemble the training data (MAESTRO) more than a GM soundfont does.

### Use

#### Node

```ts
import { PianoTranscriber, toMidi } from "piano-listener";
import { loadAssets, decodeWav } from "piano-listener/node";
import { readFileSync, writeFileSync } from "node:fs";

const tr = await PianoTranscriber.create(await loadAssets(), { numThreads: 4 });
const { notes, pedals } = await tr.transcribe(decodeWav(readFileSync("in.wav")));
writeFileSync("out.mid", toMidi({ notes, pedals }));
```

CLI: `piano-listener in.wav --midi out.mid --json out.json [--threads n]`. The input must be WAV, so convert other formats first with `ffmpeg -i in.mp3 in.wav`.

#### Browser

```ts
import { PianoTranscriber, fetchAssets } from "piano-listener";
const tr = await PianoTranscriber.create(await fetchAssets("/models/"));
const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await file.arrayBuffer());
const result = await tr.transcribe({
  channels: [...Array(buf.numberOfChannels)].map((_, c) => buf.getChannelData(c)),
  sampleRate: buf.sampleRate,
});
```

Run it in a Web Worker; see `demo/` (`npm run demo`). Serve the files in `models/` (56 MB total) yourself. WASM threads need the page to be cross-origin isolated (`COOP: same-origin`, `COEP: require-corp`); the demo's Vite config sets both.

#### Output

`notes: { pitch (21–108), start, end, velocity }[]` and `pedals: { controller (64 sustain | 67 soft), start, end, value }[]`. Times are in seconds. A note's `end` is the key release; if you want sounding length, apply the sustain pedal yourself.

Any sample rate is accepted. Non-44.1 kHz input goes through a Kaiser-windowed sinc resampler (32 zero crossings, β = 9).

### Performance and memory (measured, 2-core cloud VM, Node 22)

| | |
|---|---|
| Speed | 40 s of audio in ~61 s with 2 threads; ~105 s with 1 thread |
| Per 16 s segment | backbone ≈ 8.9 s (2 thr) / 14.5 s (1 thr); front end 0.3 s; Viterbi 0.06 s |
| Native ORT, same graph, 1 thread | 4.2 s per segment, so WASM is ~3.4× slower than native |
| Peak RSS | ~1.4 GB. The backbone alone needs ~1 GB even in native ORT, an inherent cost of 16 s segments. |

Audio is processed in 16 s segments stepped by 8 s, so every second of audio goes through the model twice. That is how the reference works, and changing it would change the output. Wall time scales with threads. `executionProviders: ["webgpu"]` is exposed but **not tested**: there was no GPU in the build environment.

### Layout

```
src/realtime.ts    realtime streaming transcriber (online_amt port)
src/fft.ts         real FFT → ortho power spectrum (float64)
src/frontend.ts    framing, per-segment gain normalisation, 6 learned windows, channel averaging
src/decode.ts      semi-CRF Viterbi (port of viterbiBackward, float32 recursion like torch)
src/transcriber.ts segment loop, ONNX runs, velocity/offset heads, cross-segment merge, overlap resolution
src/midi.ts        Standard MIDI File writer (960 PPQ, 120 BPM, CC64/CC67)
src/resample.ts    sinc resampler
src/node.ts        model loading from disk + WAV reader (PCM 8/16/24/32, float 32/64)
models/            transkun-backbone.onnx (52.7 MB), transkun-scorer.onnx, transkun-heads.onnx, windows.f32, params.json,
                   amt-step.onnx (53.7 MB), amt-mel-basis.f32  (all in Git LFS)
site/              demo site (Vite): live transcription, practice (wait mode), file transcription
tools/             export.py (PyPI weights → ONNX), parity.py, run_ref.py, compare.py, eval.py, make_stress.py
test/              unit tests + end-to-end regression against the PyTorch output
```

The model is split into three graphs because `torch.fft` and the semi-CRF decoder can't be exported to ONNX, and because scoring all 90 tracks at once would create a 172 MB tensor. The scorer runs over groups of 15 tracks (`scoreGroup` option).

### Regenerating models / reference

```
pip install transkun torch torchaudio onnx onnxruntime moduleconf soundfile
python3 tools/export.py                          # writes models/
python3 tools/parity.py [audio.wav]              # ONNX vs PyTorch on one segment
python3 tools/run_ref.py in.wav ref.json         # Python reference transcription (44.1 kHz WAV)
python3 tools/compare.py ref.json ts.json        # note-by-note diff
npm test                                         # SKIP_E2E=1 to skip the ~1 min end-to-end test
```

## Licenses

Transkun code and weights: MIT © 2021 Yujia Yan. online_amt code and weights: MIT © 2025 Dasaem Jeong. onnxruntime-web: MIT. This port: MIT.
