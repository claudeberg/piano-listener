/**
 * Note scores against a reference, in the mir_eval transcription conventions:
 *  - onset: same pitch, onset within +-50 ms;
 *  - onset + offset: additionally the note end within max(50 ms, 20 % of the reference note's
 *    duration) of the reference end — this is what catches notes held too long or cut short.
 * Matching is per pitch in time order, nearest onset first; with a 50 ms window and same-pitch
 * notes further apart than 100 ms this equals mir_eval's maximum bipartite matching.
 * Marks `match` (onset matched) on every estimated note.
 */
export interface Prf {
  precision: number;
  recall: number;
  f1: number;
  matched: number;
}

export interface NoteScores {
  onset: Prf;
  onsetOffset: Prf;
  estimated: number;
  reference: number;
}

interface Est {
  pitch: number;
  start: number;
  end?: number;
  match?: boolean;
}
interface Ref {
  pitch: number;
  start: number;
  end?: number;
}

const prf = (matched: number, est: number, ref: number): Prf => {
  const precision = est ? matched / est : 0;
  const recall = ref ? matched / ref : 0;
  return { precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0, matched };
};

function match(est: Est[], ref: Ref[], withOffset: boolean, tol: number): number {
  const byPitch = new Map<number, { r: Ref; used: boolean }[]>();
  for (const r of ref) {
    let l = byPitch.get(r.pitch);
    if (!l) byPitch.set(r.pitch, (l = []));
    l.push({ r, used: false });
  }
  let matched = 0;
  for (const e of [...est].sort((a, b) => a.start - b.start)) {
    let best: { r: Ref; used: boolean } | undefined, bd = Infinity;
    for (const c of byPitch.get(e.pitch) ?? []) {
      const d = Math.abs(c.r.start - e.start);
      if (c.used || d > tol || d >= bd) continue;
      if (withOffset) {
        const rEnd = c.r.end ?? c.r.start;
        const offTol = Math.max(0.05, 0.2 * (rEnd - c.r.start));
        if (e.end === undefined || Math.abs(e.end - rEnd) > offTol) continue;
      }
      bd = d;
      best = c;
    }
    if (!withOffset) e.match = !!best;
    if (best) {
      best.used = true;
      matched++;
    }
  }
  return matched;
}

export function scoreNotes(est: Est[], ref: Ref[], tolerance = 0.05): NoteScores {
  return {
    onset: prf(match(est, ref, false, tolerance), est.length, ref.length),
    onsetOffset: prf(match(est, ref, true, tolerance), est.length, ref.length),
    estimated: est.length,
    reference: ref.length,
  };
}
