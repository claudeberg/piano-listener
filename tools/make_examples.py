"""Example clips for the demo site, with ground truth.
Bach, Prelude in C major BWV 846, bars 1-11 (public-domain composition), 66 BPM quarter.
Each bar: bass note held 8 sixteenths, 2nd note held 7 sixteenths from sixteenth 2,
then n3 n4 n5 n3 n4 n5 as sixteenths; the half-bar pattern repeats twice.
Render (FluidR3 GM piano) and encode lossless mono for the site:
  fluidsynth -ni -g 0.6 -r 44100 -F bach.wav FluidR3_GM.sf2 site/public/examples/bach.mid
  ffmpeg -i bach.wav -ac 1 -c:a flac -compression_level 8 site/public/examples/bach.flac
The chord example is test/fixtures/stress.wav encoded the same way (tools/make_stress.py)."""
import pretty_midi, json, random, sys
random.seed(11)
bars = [
 ["C4","E4","G4","C5","E5"], ["C4","D4","A4","D5","F5"], ["B3","D4","G4","D5","F5"], ["C4","E4","G4","C5","E5"],
 ["C4","E4","A4","E5","A5"], ["C4","D4","F#4","A4","D5"], ["B3","D4","G4","D5","G5"], ["B3","C4","E4","G4","C5"],
 ["A3","C4","E4","G4","C5"], ["D3","A3","D4","F#4","C5"], ["G3","B3","D4","G4","B4"],
]
s16 = 60 / 66 / 4  # seconds per sixteenth
pm = pretty_midi.PrettyMIDI(); pn = pretty_midi.Instrument(program=0)
t0 = 0.5
for b, names in enumerate(bars):
    n = [pretty_midi.note_name_to_number(x) for x in names]
    for half in range(2):
        base = t0 + (b * 16 + half * 8) * s16
        v = lambda: random.randint(55, 80)
        pn.notes.append(pretty_midi.Note(v(), n[0], base, base + 8 * s16))
        pn.notes.append(pretty_midi.Note(v(), n[1], base + s16, base + 8 * s16))
        for k, p in enumerate([n[2], n[3], n[4], n[2], n[3], n[4]]):
            st = base + (2 + k) * s16
            pn.notes.append(pretty_midi.Note(v(), p, st, st + s16 * 0.95))
pm.instruments.append(pn); pm.write('site/public/examples/bach.mid')
json.dump([dict(pitch=x.pitch, start=round(x.start, 6), end=round(x.end, 6), velocity=x.velocity) for x in pn.notes],
          open('site/public/examples/bach.gt.json', 'w'))
print(len(pn.notes), 'notes', round(t0 + len(bars) * 16 * s16 + 1, 1), 's')
