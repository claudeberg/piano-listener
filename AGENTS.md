# Notes for agents working on or with piano-listener

Read README.md first. The sections an app integrator needs are under "Realtime model":

- "Using it in an app: what the events mean";
- "The silence gate: what it measures";
- "Running it in the browser";
- "NMF note finder".

**This repo is only for note finding.** Do not add practice, score, timing or other app logic from the apps that use it.

## Rules for this repo
- **Keep the docs current in the same commit as the change.** When behaviour, an API, a default, a measured number or a file layout changes, update every place that describes it:
  - `README.md`: tables, API sections, gate and event semantics, "Layout";
  - `bench/README.md`: what each benchmark measures;
  - this file;
  - code comments and option docs in `src/`;
  - the demo's explanatory text in `site/index.html`.

  Re-measure figures instead of keeping stale ones; mark any figure you could not re-measure as such. Before committing, search the docs for the names you changed (`grep -rn <name> README.md bench/README.md AGENTS.md site/index.html`). A change whose docs are out of date is not done.
- **Binary files go in Git LFS, always** (`.gitattributes` covers onnx, f32, i8, wav, m4a, flac, mid, npz, pt). Check `git lfs ls-files` before committing anything binary. Run `git lfs pull` after cloning, or tests fail with "not a RIFF/WAVE file".
- **Before pushing:** `npm run typecheck && npm test && npm run site:build`. Pushing to main deploys the demo to GitHub Pages through `.github/workflows/deploy.yml`; never upload Pages by hand.
- **Changes to `src/nmf`:** re-measure the note-start table in README.md ("NMF note finder") and update it.
- **Never weaken a test to make it pass.** The realtime tests compare against a reference implementation hop by hop.

## Other repos and their agents
- **Fix this repo's bugs in this repo.** Never post issues, pull requests or comments on another repo, and never ask another repo or its agent to do work, unless the user explicitly asks for that.
- **Other repos are theirs to fix.** If a problem is in another repo's code or settings, tell the user here in the conversation, and let them decide what to do.
- **Apps use this repo as a git submodule or subtree** (not copied files): keep the public modules (`src/realtime.ts`, `src/fft.ts`, `src/resample.ts`, `src/nmf/`) and the model files on Pages backwards compatible, and say in the commit message when they change.

## Gotchas found the hard way
- **onnxruntime-web threads re-run the worker's script** (`em-pthread`). Guard `self.onmessage` with `isOrtThread()`.
- **Pages caches `index.html` for about 10 minutes.** Test a fresh deploy with `?v=<sha>`.
- **The silence gate is peak-to-peak over 320 ms,** not RMS. A low `gateThreshold` (e.g. 0.005) means the gate never closes in a real room.
- **"Hit rate" counts false notes against it.** Judge note-finding changes by F1 (or found minus false notes), never by recall alone; a change that adds false notes is not an improvement. `npm run bench:hitrate` (`SEEDS=2` for the held-out set) measures it.
- **The model alone holds some notes for seconds.** The release rule in `realtime.ts` ends them. Run `npm run bench:release` after touching it, and update the table in README.md.
