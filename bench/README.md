# Benchmarks

`npm run fixtures` (once: Salamander piano samples, CC-BY 3.0, into `bench/fixtures/`, gitignored).

- `npm run bench:release`: note ends of the realtime model on real-piano renders with room noise
  (`release.mts`, rendering by `real.ts`). Results and what they mean: README.md, "Using it in an
  app: what the events mean".
- `npm run bench:hitrate`: note-start hit rate (recall / precision / F1) of the realtime model on
  real-piano renders, direct and through a simulated small speaker, at a chosen input level
  (`hitrate.mts`; options in its header). Results: README.md, "Hit rate: automatic gain".
