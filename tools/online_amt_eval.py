"""Decode per-hop note states into notes and score against ground truth (mir_eval, onset +-50 ms).
States: 0 off, 1 offset, 2 sustain, 3 onset, 4 re-onset. Hop i (0-based) is emitted after samples
[0, (i+1)*512) have arrived; its acoustic frame is centred at (i-4)*512 samples, i.e. t = (i-4)*0.032 s
(window 2048 => -1024, plus 3 frames of CNN lookahead => -1536; total algorithmic delay 160 ms)."""
import sys, json, numpy as np, mir_eval
HOP_S = 512 / 16000
def decode(states, delay_frames=4):
    notes = []; active = {}
    prev = np.zeros(88, np.int8)
    for i, s in enumerate(states):
        t = (i - delay_frames) * HOP_S
        for k in range(88):
            on = s[k] in (3, 4) and prev[k] not in (3, 4)
            if on:
                if k in active: notes.append((k + 21, active.pop(k), t))
                active[k] = t
            elif s[k] in (0, 1) and k in active:
                notes.append((k + 21, active.pop(k), t))
        prev = s
    T = (len(states) - delay_frames) * HOP_S
    for k, st in active.items(): notes.append((k + 21, st, T))
    return sorted(notes, key=lambda n: (n[1], n[0]))
def score(gt, est):
    gi = np.array([[n['start'], n['end']] for n in gt]); gp = np.array([440 * 2 ** ((n['pitch'] - 69) / 12) for n in gt])
    ei = np.array([[a, max(b, a + 1e-3)] for _, a, b in est]); ep = np.array([440 * 2 ** ((p - 69) / 12) for p, _, _ in est])
    on = mir_eval.transcription.precision_recall_f1_overlap(gi, gp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
    d = []
    for p, a, _ in est:
        c = [n['start'] - a for n in gt if n['pitch'] == p]
        if c: d.append(min(c, key=abs))
    d = np.array([x for x in d if abs(x) < 0.1])
    return on, (np.median(d) if len(d) else float('nan'))
if __name__ == '__main__':
    states = np.load(sys.argv[1])['states']; gt = json.load(open(sys.argv[2]))
    if isinstance(gt, dict): gt = gt['notes']
    gt = [n for n in gt if n['pitch'] > 0]
    est = decode(states)
    (P, R, F, _), bias = score(gt, est)
    print(f"{sys.argv[1]}: est {len(est)} vs ref {len(gt)}  onset P/R/F1 {P:.3f}/{R:.3f}/{F:.3f}  median onset error (gt-est) {bias*1000:+.0f} ms")
