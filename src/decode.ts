/**
 * Semi-CRF Viterbi decode (backward pass + forward backtracking), a port of
 * transkun.CRF.NeuralSemiCRFInterval.viterbiBackward with noiseScore == 0
 * (the Transkun 2.0 scorer emits an identically zero noise score).
 *
 * Score layout: scoreT[sym][b][e] = S[e][b]: score of an interval starting at frame b and
 * ending at frame e (e >= b). Only e >= b is read. Diagonal = single-frame event score.
 *
 * Returns, per symbol, the decoded list of [begin, end] frame intervals, in the same
 * order transkun produces them.
 */
export function viterbiBackward(
  scoreT: Float32Array,
  nSym: number,
  T: number,
  forcedStartPos: ArrayLike<number>,
): Array<Array<[number, number]>> {
  const result: Array<Array<[number, number]>> = [];
  const q = new Float32Array(T); // float32 like the torch reference, so near-ties resolve identically
  const f32 = Math.fround;
  const ptr = new Int32Array(T); // ptr[j] = chosen end frame for begin j, or -1 = skip
  const TT = T * T;

  for (let s = 0; s < nSym; s++) {
    const base = s * TT;
    const diag = (j: number) => scoreT[base + j * T + j];

    const dLast = diag(T - 1);
    q[T - 1] = dLast > 0 ? dLast : 0;
    for (let j = T - 2; j >= 0; j--) {
      // candidate 0: skip to j+1 (noise score 0); candidates e=j+1..T-1: interval (j,e) then continue at e
      // torch.max returns the first maximal index on ties, so only replace on strictly greater.
      let best = q[j + 1];
      let sel = -1;
      const row = base + j * T;
      for (let e = j + 1; e < T; e++) {
        const v = f32(q[e] + scoreT[row + e]);
        if (v > best) {
          best = v;
          sel = e;
        }
      }
      ptr[j] = sel;
      const d = diag(j);
      q[j] = f32(best + (d > 0 ? d : 0));
    }

    const out: Array<[number, number]> = [];
    let j = forcedStartPos[s];
    while (j < T - 1) {
      if (diag(j) > 0) out.push([j, j]);
      const e = ptr[j];
      if (e < 0) {
        j += 1;
      } else {
        out.push([j, e]);
        j = e;
      }
    }
    if (dLast > 0) out.push([T - 1, T - 1]);
    result.push(out);
  }
  return result;
}
