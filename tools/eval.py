import json, sys, numpy as np, mir_eval
gt = json.load(open(sys.argv[1]))
def load(p):
    d = json.load(open(p)); return d['notes'] if isinstance(d, dict) else [n for n in d if n['pitch'] > 0]
def arr(ns): return np.array([[n['start'], n['end']] for n in ns]), np.array([pretty for pretty in (440*2**((n['pitch']-69)/12) for n in ns)])
gi, gp = arr(gt)
for p in sys.argv[2:]:
    est = load(p); ei, ep = arr(est)
    on = mir_eval.transcription.precision_recall_f1_overlap(gi, gp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
    off = mir_eval.transcription.precision_recall_f1_overlap(gi, gp, ei, ep, onset_tolerance=0.05)
    print(f"{p}: n={len(est)}  onset P/R/F1 = {on[0]:.3f}/{on[1]:.3f}/{on[2]:.3f}   onset+offset F1 = {off[2]:.3f}")
