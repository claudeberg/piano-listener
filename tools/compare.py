import json, sys
ref = [n for n in json.load(open(sys.argv[1])) if n['pitch'] > 0]
ts = json.load(open(sys.argv[2]))['notes']
print('ref notes', len(ref), 'ts notes', len(ts))
key = lambda n: (n['pitch'], round(n['start'], 6))
R = {}; [R.setdefault(n['pitch'], []).append(n) for n in ref]
match = 0; dstart = []; dend = []; dvel = []; unmatched = []
used = set()
for n in ts:
    cands = [(abs(r['start'] - n['start']), i, r) for i, r in enumerate(R.get(n['pitch'], [])) if (n['pitch'], i) not in used]
    if cands:
        d, i, r = min(cands, key=lambda c: c[0])
        if d < 0.05:
            used.add((n['pitch'], i)); match += 1
            dstart.append(abs(r['start'] - n['start'])); dend.append(abs(r['end'] - n['end'])); dvel.append(abs(r['velocity'] - n['velocity'])); continue
    unmatched.append(n)
print('matched', match, 'ts-only', len(unmatched), 'ref-only', len(ref) - match)
if dstart: print('max |d onset| %.2e s  max |d offset| %.2e s  max |d velocity| %d' % (max(dstart), max(dend), max(dvel)))
for n in unmatched[:10]: print(' ts-only', n)
