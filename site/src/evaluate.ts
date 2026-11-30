/**
 * Note-onset precision/recall/F1 with +-50 ms tolerance (the mir_eval onset-only convention).
 * Matching is per pitch in time order, nearest-first; with a 50 ms window and same-pitch notes
 * further apart than 100 ms this equals mir_eval's maximum bipartite matching.
 * Marks `match` on every estimated note.
 */
export interface Scored {
  precision: number;
  recall: number;
  f1: number;
  matched: number;
  estimated: number;
  reference: number;
}

export function scoreOnsets(
  est: { pitch: number; start: number; match?: boolean }[],
  ref: { pitch: number; start: number }[],
  tolerance = 0.05,
): Scored {
  const byPitch = new Map<number, { start: number; used: boolean }[]>();
  for (const r of ref) {
    let l = byPitch.get(r.pitch);
    if (!l) byPitch.set(r.pitch, (l = []));
    l.push({ start: r.start, used: false });
  }
  let matched = 0;
  for (const e of [...est].sort((a, b) => a.start - b.start)) {
    let best: { start: number; used: boolean } | undefined, bd = Infinity;
    for (const r of byPitch.get(e.pitch) ?? []) {
      const d = Math.abs(r.start - e.start);
      if (!r.used && d <= tolerance && d < bd) {
        bd = d;
        best = r;
      }
    }
    e.match = !!best;
    if (best) {
      best.used = true;
      matched++;
    }
  }
  const precision = est.length ? matched / est.length : 0;
  const recall = ref.length ? matched / ref.length : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { precision, recall, f1, matched, estimated: est.length, reference: ref.length };
}
