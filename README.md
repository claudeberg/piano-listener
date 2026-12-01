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

**Demo site:** https://claudeberg.github.io/piano-listener/ (`site/`, deployed by `.github/workflows/deploy.yml`). It offers live listening (microphone, or example clips played through the speakers, scored against their notes) with a choice of note finder (the realtime model or the piano learner's NMF detector), and accurate offline transcription of files with MIDI download.

**Binary files are stored in Git LFS** (`.gitattributes`); run `git lfs install` before cloning.

## Realtime model

`src/realtime.ts` ports the streaming loop of online_amt's `OnlineTranscriber`. Per 512-sample hop at 16 kHz, it:

1. takes the mel spectrum of the newest 2048 samples;
2. runs the CNN over the last 7 mel frames, which gives 3 frames of lookahead;
3. runs one step of the 2-layer LSTM, fed with the previous key states;
4. picks 5 states per key, with onset and re-onset probabilities ×2 before the argmax (their decision rule).

Their silence gate is kept (configurable). An automatic gain is added before the log-mel spectrum (see "Hit rate"). What it measures matters when tuning it: see below. A release rule is added, because the model alone holds some notes for seconds (see the event semantics below).

```ts
import { RealtimeTranscriber, fetchRealtimeAssets } from "piano-listener";
const tr = await RealtimeTranscriber.create(await fetchRealtimeAssets("/models/"));
const stream = tr.stream(audioContext.sampleRate);          // any rate; resampled to 16 kHz
const events = await stream.push(block);                     // [{type:"on"|"off", pitch, time}]
```

Event `time` is latency-compensated: it is when the key was played on the stream's timeline, reported about 160–200 ms later.

### Using it in an app: what the events mean

- **`push()` is ordered and chunk-agnostic.** Any block size works; calls are queued, and each promise resolves with the events of every complete 512-sample hop (at 16 kHz) so far. Splitting the same audio differently gives identical events (tested).
- **Ons and offs have the same delay.** Both are dated `time` = when it happened on the stream timeline. Both are *reported* about 160 ms + up to 32 ms + compute later. No event is ever revised after it is sent. An app that applies events on arrival (ignoring `time`) gets correct note lengths, shifted by about 0.2 s.
- **Three things end a note:** the model, the release rule and the silence gate.
  - **The model** emits "off" when a key leaves onset/re-onset/sustain. On its own it keeps some keys in sustain for seconds after the key is let go: up to 8.6 s on real-piano renders with room noise (measured; table below).
  - **The release rule** (not part of online_amt) ends a note when any of these holds for 4 hops (128 ms):
    - the energy at *each* of the key's first 3 harmonics drops 10 dB below its peak of the last 320 ms (`keyReleaseDb`, default `AMT_KEY_RELEASE_DB`). This is a damper-fast drop; a held note decays much slower, and requiring every harmonic keeps a released C5 from ending a held C4;
    - the input level falls 30 dB below its level at the strike (`releaseDb`, default `AMT_RELEASE_DB`);
    - the input level comes within 6 dB of the tracked noise floor (`AMT_NOISE_MARGIN`).

    Release-rule offs are dated when the level dropped. The model's states are untouched, so its own later "off" is silent and a new strike is still reported. Pass `releaseDb: Infinity, keyReleaseDb: Infinity` for online_amt's behaviour.
  - **The silence gate:** see below.
- **Consumers that only need note starts can ignore offs.**

### The silence gate: what it measures

- **Signal:** the input after resampling to 16 kHz and clamping to [−1, 1]. It is the same signal the model sees, so it includes any gain the app applies first.
- **Measure:** peak-to-peak (max − min) over the newest 5120 samples (320 ms). This is not RMS, and it is not dBFS.
- **Closes:** after more than `gatePatience` hops (default 100 = 3.2 s) below `gateThreshold` (default 0.05), so roughly 3.5 s after the sound drops below it. On closing, it emits "off" for every sounding key at that hop and stops running the model until the level rises again.
- **Lowering `gateThreshold` effectively disables the gate in a real room.** White noise at −60 dBFS RMS (0.001) has a peak-to-peak of about 0.006–0.008 over 5120 samples. A threshold of 0.005 is therefore never reached by a quiet room's mic noise. That holds even while an RMS level meter that bottoms out at −60 dBFS shows 0. Held notes are then ended by the release rule, not by the gate.
- `stream.gated` says whether the gate is closed now. Show it, or log it next to the level, when diagnosing held notes.

### Running it in the browser

- **Run it in a Web Worker,** and feed it from an AudioWorklet over a MessagePort; `site/src/capture-worklet.ts` and `site/src/live-worker.ts` do this.
- **`numThreads: 1` is right here.** One step is a few small matrix products, and WASM threads only add synchronisation.
- **Bundling onnxruntime-web into a worker:** its threads start as `em-pthread` workers of the *same* script. Guard the worker's `self.onmessage` with `isOrtThread()` (`site/src/worker-guard.ts`), or multi-threaded inference hangs.
- **Model files:** `amt-step.onnx` (53.7 MB) and `amt-mel-basis.f32` are loaded by `fetchRealtimeAssets(base)`, with optional `onProgress(loaded, total)`. `total` is undefined when the server compresses the response.
- **Using it from another repo:** add this repo as a git submodule or subtree and import by path. The model files can be loaded from this repo's Pages site.

### Hit rate: automatic gain

The model misses notes in quiet input, mostly the high notes of chords: quiet partials fall to the log-mel floor. At an equal signal-to-noise ratio, onset recall was 85 % at input peak 0.125 and 89 % at 0.5 (44 % at 0.03, partly because the silence gate also pauses the model at that level). An automatic gain (`autoGain`, default on; not part of online_amt) scales the spectrum before the log so the recent input peak-to-peak becomes 0.5. It uses instant attack, a 1 dB/s decay, and at most +36 dB, and it never lifts the noise floor above 0.02 peak-to-peak. It does not change the silence gate or the release rule, which still see the raw input.

Measured with `npm run bench:hitrate`, on the held-out set (seed 2: dense 3–10-note chords, two hands, fast runs, held arpeggios, repeated notes; Salamander samples, room noise at a fixed signal-to-noise ratio). Values are onset recall / precision / F1 (±50 ms, exact pitch):

| input peak | | without gain | with gain |
|---|---|---|---|
| 0.0625 | direct | 78.4 / 96.3 / 86.5 % | 84.9 / 93.4 / 88.9 % |
| 0.0625 | small speaker | 77.5 / 93.4 / 84.7 % | 85.3 / 83.4 / 84.4 % |
| 0.125 | direct | 84.9 / 94.9 / 89.6 % | 90.1 / 92.7 / 91.4 % |
| 0.125 | small speaker | 85.3 / 91.2 / 88.2 % | 92.4 / 83.8 / 87.9 % |
| 0.5 | direct | 89.0 / 93.3 / 91.1 % | 90.1 / 92.7 / 91.4 % |
| 0.5 | small speaker | 93.1 / 86.9 / 89.9 % | 92.4 / 83.8 / 87.9 % |

Costs:
- Through a small speaker, more false notes: precision drops 3–10 points, and F1 is slightly lower (−0.3 to −2.0).
- With the gate off, room noise alone gave 1 false note in 20 s (none without gain).
- On the Bach example, 5 extra notes (F1 0.991 → 0.983).

On the chords example, F1 goes 0.786 → 0.795. At a quarter of the level it stays 0.795 instead of dropping to 0.763. Quiet input that falls below the silence gate (`gateThreshold`) is still not heard: the Bach example at a quarter of its level finds 12 of 176 notes either way. Raise the mic gain, or lower the gate.

Raising the onset weight (`onsetWeight`, online_amt: 2) finds more notes, but adds more false ones: at weight 4, recall went 92.0 → 94.1 % and F1 91.0 → 88.6 %. It is left at 2.

Note ends, measured with `npm run bench:release`:
- **Renders:** real-piano renders (Salamander samples; key release = an 80 ms damper) of melody, chords, notes released under held notes, soft playing and staccato.
- **Noise:** three room-noise levels.
- **Counts:** "late" is an end reported more than 0.5 s after the key release; "early" is more than 0.1 s before it.

| | notes found | late | early | end error, median / p90 / max |
|---|---|---|---|---|
| gate 0.05, no release rule | 132/138 | 26 | 1 | 0.01 / 3.44 / 6.22 s |
| gate 0.05, release rule | 132/138 | 2 | 1 | 0.01 / 0.17 / 2.23 s |
| gate 0.005, no release rule | 132/138 | 26 | 1 | 0.01 / 5.10 / 8.60 s |
| gate 0.005, release rule | 132/138 | 2 | 1 | 0.01 / 0.17 / 2.23 s |

The figures above include the automatic gain (below). Before it, the release rule's rows were 133/138 found, 2 late, 0 early, max 0.58 s. Two notes changed with the gain:
- A chord note the model itself now ends after 0.04 s. This is early, with or without the release rule.
- A soft legato note in the noisiest condition is held 2.2 s.

On the example clips the rule leaves onset F1 unchanged (Bach 0.991, chords 0.786). The worst end error goes from 7.75 s to 1.81 s (Bach) and from 0.90 s to 0.13 s (chords). Not measured: a tablet's synthesized piano through its own speaker, where the problem was reported. Strongly beating strings or a synth with tremolo could dip all three harmonics at once and end a held note early.

Verification: `test/realtime.test.ts` checks per-hop states against `tools/online_amt_ref.py`, and all 933 hops × 88 keys of the chord fixture are identical. It also checks that arbitrary input chunking gives identical events. `tools/online_amt_ref.py` is a line-by-line re-implementation of the authors' streaming code, not their code itself: it loads only the weights, through PyTorch's safe loader. The checkpoint differs from the paper's best configuration (LSTM 512 instead of 768), so the paper's 0.9467 MAESTRO onset F1 does not transfer directly. The F1 figures above are my own measurements.

## NMF note finder (`src/nmf`)

The piano learner's (claudeberg/piano-trainer) note finder: a log-frequency spectrum (22050 Hz, FFT 2048, hop 512), spectral-flux onsets, and NMF gains over per-key spectral templates (`templates.json`). It runs without a neural network. These are only the note-finding modules; the app's practice logic stays in the app. They are source modules, **not in the package's `exports`**: use this repo as a git submodule or subtree and import by path.

- **`Listener` (`listener.ts`):** `push(samples, candidates, onFrame)` takes 22050 Hz audio and the keys to look for (a score's next notes, or all 88) and reports onsets `{ midi, t, gain, fallback? }`. `listener.detector.learn(...)` adapts templates to the instrument.
- **`LiveTranscriber` (`liveTranscriber.ts`):** score-free transcription over all 88 keys. `push(samples)` / `flush()` return `{ type: "on" | "off", midi, t, velocity? }`.
- **Changes from the learner's version:**
  - an opt-in missing-bass mask (`{ bassMask: true }`): while the input has no bass, as with a tablet speaker, it listens only above 250 Hz;
  - `NoteDetector.bassMissing`.

  The defaults behave exactly like the learner's detector.

Note-start F1 (±50 ms) on the demo's example clips, measured with `LiveTranscriber`. "Speaker" means a simulated small speaker (high-pass 300 Hz, low-pass 7 kHz), a 0.5 s room, −12 dBFS peak and −60 dBFS room noise:

| | NMF (learner's) | NMF + bass mask | neural realtime |
|---|---|---|---|
| Bach, direct | 0.800 | 0.800 | 0.991 |
| Bach, speaker | 0.954 | 0.939 | 0.970 |
| 6–10-note chords, direct | 0.320 | 0.320 | 0.785 |
| 6–10-note chords, speaker | 0.317 | 0.329 | 0.677 |

The bass mask's effect is mixed in score-free use. It was designed for score-informed use, where only a few keys are candidates, and is not measured here in that use.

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

Run it in a Web Worker; see `site/src/offline-worker.ts` (`npm run site`). Serve the files in `models/` (56 MB total) yourself. WASM threads need the page to be cross-origin isolated (`COOP: same-origin`, `COEP: require-corp`); the demo's Vite config sets both.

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
src/nmf/           the piano learner's NMF note finder (spectrum, NMF, onset detector, live transcriber)
site/              demo site (Vite): live transcription (realtime model or NMF), file transcription
bench/             note-end benchmark for the realtime model (real.ts renders Salamander samples)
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
