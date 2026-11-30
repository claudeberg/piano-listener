"""Ground-truth stress test (run from repo root, then render:
  fluidsynth -ni -g 0.6 -r 44100 -F test/fixtures/stress.wav FluidR3_GM.sf2 test/fixtures/stress.mid)
: dense chords rendered with FluidR3 GM piano.
Constants: 44.1 kHz render; chords 0.6 s long, 0.9 s apart; velocities 50-110."""
import pretty_midi, random, json
random.seed(7)
pm = pretty_midi.PrettyMIDI(); pn = pretty_midi.Instrument(program=0)
t = 0.5
def chord(pitches, dur=0.6, gap=0.9, vel=None):
    global t
    for p in pitches: pn.notes.append(pretty_midi.Note(velocity=vel or random.randint(50, 110), pitch=p, start=t, end=t+dur))
    t += gap
# 6-note chords across registers
for root in [36, 41, 48, 53, 60, 43, 55]:
    chord([root, root+7, root+12, root+16, root+19, root+24])
# 8-note two-hand chords
for _ in range(8):
    lo = random.randint(30, 45); hi = random.randint(60, 72)
    chord(sorted({lo, lo+7, lo+12, lo+16, hi, hi+4, hi+7, hi+12}))
# 10-note chords
for _ in range(6):
    lo = random.randint(28, 40); hi = random.randint(58, 70)
    chord(sorted({lo, lo+5, lo+7, lo+12, lo+16, hi, hi+3, hi+7, hi+10, hi+14}), dur=0.8, gap=1.1)
# clusters (adjacent semitones, hardest for harmonics)
for c in [60, 48, 67]:
    chord(list(range(c, c+6)))
# fast arpeggio over 4 octaves, 60 ms per note, held
for i, p in enumerate([36,40,43,48,52,55,60,64,67,72,76,79,84]):
    pn.notes.append(pretty_midi.Note(velocity=80, pitch=p, start=t+i*0.06, end=t+1.5))
t += 2.0
# repeated notes 8 Hz
for i in range(16): pn.notes.append(pretty_midi.Note(velocity=75, pitch=64, start=t+i*0.125, end=t+i*0.125+0.1))
t += 2.5
pm.instruments.append(pn); pm.write('test/fixtures/stress.mid')
json.dump([dict(pitch=n.pitch, start=n.start, end=n.end, velocity=n.velocity) for n in pn.notes], open('test/fixtures/stress.gt.json','w'))
print(len(pn.notes), 'notes', round(t,1), 's')
