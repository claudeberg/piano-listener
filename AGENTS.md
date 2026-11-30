# Notes for agents working on or with piano-listener

Read README.md first. The sections an app integrator needs are under "Realtime model":

- "Using it in an app: what the events mean";
- "The silence gate: what it measures";
- "Running it in the browser";
- "Wait mode and the NMF detectors".

## Rules for this repo
- **Keep the docs current in the same commit as the change.** When behaviour, an API, a default, a measured number or a file layout changes, update every place that describes it:
  - `README.md`: tables, API sections, gate and event semantics, "Layout";
  - `bench/README.md`: results and the list of changes;
  - this file;
  - code comments and option docs in `src/`;
  - the demo's explanatory text in `site/index.html`.

  Re-measure figures instead of keeping stale ones; mark any figure you could not re-measure as such. Before committing, search the docs for the names you changed (`grep -rn <name> README.md bench/README.md AGENTS.md site/index.html`). A change whose docs are out of date is not done.
- **Binary files go in Git LFS, always** (`.gitattributes` covers onnx, f32, i8, wav, m4a, flac, mid, npz, pt). Check `git lfs ls-files` before committing anything binary. Run `git lfs pull` after cloning, or tests fail with "not a RIFF/WAVE file".
- **Before pushing:** `npm run typecheck && npm test && npm run site:build`. Pushing to main deploys the demo to GitHub Pages through `.github/workflows/deploy.yml`; never upload Pages by hand.
- **Changes to the NMF or wait-mode logic:** run `npm run bench` (after `npm run fixtures`) and compare with the table in `bench/README.md`.
- **Never weaken a test to make it pass.** The realtime tests compare against a reference implementation hop by hop.

## Other repos depend on this one
claudeberg/piano-trainer copies `src/realtime.ts`, `src/fft.ts` and `src/resample.ts` unchanged, and downloads `models/amt-step.onnx` and `models/amt-mel-basis.f32` from this repo's Pages site. When you change any of these, tell that repo's agent or owner what changed and why.

Claude sessions don't all have the same tools. Some cannot message other sessions. If that is the case, open an issue on the other repo (`gh api repos/<owner>/<repo>/issues`; GraphQL is blocked in cloud sessions) and give the user a short message to paste.

## Gotchas found the hard way
- **onnxruntime-web threads re-run the worker's script** (`em-pthread`). Guard `self.onmessage` with `isOrtThread()`.
- **Pages caches `index.html` for about 10 minutes.** Test a fresh deploy with `?v=<sha>`.
- **The silence gate is peak-to-peak over 320 ms,** not RMS. A low `gateThreshold` (e.g. 0.005) means the gate never closes in a real room, so notes the model keeps holding are never released.
