# Wait-mode benchmark

`npm run fixtures` (once: Salamander piano samples, CC-BY 3.0, into `bench/fixtures/`), then
`npm run bench -- [detector ...] [--only <scenario>]`; `DEBUG_WRONG=1` logs every false mistake.

The scenarios are piano-trainer's listening tests (`tests/listen.real.test.ts`,
`tests/listen.room.test.ts` in claudeberg/piano-trainer), run through its own `PracticeSession`
and `WaitDriver` (copied into `bench/app/`) with a swappable detector. This is the job the
detector has in the app: for each step of a song, hear that the right keys were struck, and do
not count anything else as a mistake. The three speaker-and-room scenarios are run as 5 takes
(different timing and room noise; take 0 uses piano-trainer's seeds), because their false-mistake
counts depend strongly on both.

Detectors (`bench/detectors.ts`):
- `nmf` — piano-trainer's score-informed NMF detector (`src/nmf/`), with the changes below
- `nmf-cal` — the same after the app's Calibrate pass on a separate take
- `amt` — the realtime neural model (`src/realtime.ts`), note-on events as onsets, no score

## Results (24 scenarios)

| | piano-trainer as is | `nmf` (this branch) | `amt` |
|---|---|---|---|
| scenarios passed | 21 | **23** | 16 |
| speaker + room, right hand, −20 dBFS: false mistakes over 5 takes | 15 | **0** | 1 |
| speaker + room, right hand, −35 dBFS | 26 (4/5 takes completed) | **0** (5/5) | 0 (0/5 completed: silence gate) |
| speaker + room, both hands, −25 dBFS | 58 (0/5 completed; stuck at step 8) | 54 (0/5; step 15) | 20 (2/5 completed) |
| detection delay (median) | 163 ms | 163 ms | 164 ms |

Every song, noise, 48 kHz-chain and negative scenario (wrong note, missing or wrong chord note,
held notes, room noise, hum and clicks) passes with `nmf` as before.

## Changes to piano-trainer's method

1. **Spill rule** (`bench/app/waitDriver.ts`, `WRONG_VS_RIGHT = 0.75`): a note that is not needed
   is a mistake only if its gain is at least 0.75× the strongest needed note struck with it.
   Through a speaker and room the struck note no longer matches its template and NMF hands
   0.20–0.47 of gain to a neighbouring candidate while the right note has 0.53–0.78.
2. **Level rise** (`NoteOnset.riseDb`, `MIN_WRONG_RISE_DB = 3`): a mistake needs its onset to
   raise the level by ≥ 3 dB. Wrong keys actually struck rose 25.7 and 41.9 dB; the remaining
   false mistakes were flux "onsets" in the reverb tail of a held note, at −1.7 to −0.7 dB.
3. **Missing-bass detection** (`src/nmf/noteDetector.ts`, `BASS_HZ`): a strike whose energy
   increase below 250 Hz is < −20 dB relative to the increase above it (with a bass candidate)
   switches analysis to bins above 250 Hz, templates renormalised; a strike with ≥ −6 dB and a
   10 dB rise below 250 Hz (a real bass) keeps the full range for good. Measured low-band share:
   real piano bass strikes ≥ +3.3 dB, real right hand −14.8..−7 dB, speaker bass −19..−13 dB,
   speaker right hand −43..−22 dB — real pianos are never masked.

Tried and dropped (measured, no gain): treating notes credited in the last 1–3 s as ringing;
calibration before listening through the speaker (both hands 8 → 27 steps, but right hand at
−20 dBFS to 122 mistakes); raising the masked band's cutoff (erratic: 29/13/21 of 42 steps at
350/450/600 Hz).

Open: two hands through a small speaker. With the bass masked, a bass note keeps only partials
at 250–500 Hz where the speaker still attenuates them, and its masked template looks like the
note an octave up; it needs templates adapted to the channel.
