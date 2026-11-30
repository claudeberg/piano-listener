/**
 * Band-limited resampler (Kaiser-windowed sinc), used when the input is not 44.1 kHz.
 *
 * Constants:
 *  - HALF_TAPS = 32 zero crossings per side at the lower of the two rates.
 *  - KAISER_BETA = 9 (~ -90 dB sidelobes).
 *  - cutoff = 0.95 * min(fsIn, fsOut)/2: transition band 0.95..1.0 of the lower Nyquist.
 * Above 8 kHz the model ignores the spectrum (mel f_max = 8000 Hz), so the passband edge at
 * 0.95*22.05 kHz is far from anything the model sees.
 *
 * StreamResampler produces exactly the same samples as resample() on the concatenated input:
 * an output sample is emitted only once every input sample in its window has arrived, and the
 * window is clipped only at the true start and (on flush) the true end of the signal.
 */
const HALF_TAPS = 32;
const KAISER_BETA = 9;
const CUTOFF = 0.95;
/** Kaiser window sampled on |r| in [0, 1], linearly interpolated. */
const TABLE_SIZE = 8192;

function besselI0(x: number): number {
  let sum = 1, term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 50; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

let kaiser: Float64Array | null = null;
function kaiserTable(): Float64Array {
  if (kaiser) return kaiser;
  const t = new Float64Array(TABLE_SIZE + 2);
  const i0b = besselI0(KAISER_BETA);
  for (let i = 0; i <= TABLE_SIZE; i++) {
    const r = i / TABLE_SIZE;
    t[i] = besselI0(KAISER_BETA * Math.sqrt(Math.max(0, 1 - r * r))) / i0b;
  }
  kaiser = t;
  return t;
}

export class StreamResampler {
  private readonly ratio: number;
  private readonly fc: number; // cutoff, cycles per input sample
  private readonly halfWidth: number; // window half width, input samples
  private readonly win = kaiserTable();
  private buf = new Float32Array(0); // input samples [bufStart, bufStart + bufLen)
  private bufStart = 0;
  private bufLen = 0;
  private nOutDone = 0;
  private nInTotal = 0;

  constructor(readonly fsIn: number, readonly fsOut: number) {
    if (!(fsIn > 0 && fsOut > 0)) throw new Error(`invalid sample rates ${fsIn} -> ${fsOut}`);
    this.ratio = fsOut / fsIn;
    this.fc = (CUTOFF * Math.min(1, this.ratio)) / 2;
    this.halfWidth = HALF_TAPS / Math.min(1, this.ratio);
  }

  /** Append input; returns every output sample that is now fully determined. */
  push(x: Float32Array): Float32Array {
    if (this.fsIn === this.fsOut) {
      this.nInTotal += x.length;
      return x;
    }
    this.append(x);
    this.nInTotal += x.length;
    // output n is complete when floor(n/ratio + halfWidth) <= nInTotal - 1
    const nReady = Math.max(this.nOutDone, Math.ceil((this.nInTotal - 1 - this.halfWidth) * this.ratio));
    return this.emit(nReady, false);
  }

  /** End of input: returns the remaining output samples. */
  flush(): Float32Array {
    if (this.fsIn === this.fsOut) return new Float32Array(0);
    return this.emit(Math.ceil(this.nInTotal * this.ratio), true);
  }

  private emit(nUntil: number, atEnd: boolean): Float32Array {
    const out = new Float32Array(Math.max(0, nUntil - this.nOutDone));
    const { ratio, fc, halfWidth, win, buf, bufStart } = this;
    const lastIdx = this.nInTotal - 1;
    for (let k = 0; k < out.length; k++) {
      const n = this.nOutDone + k;
      const t = n / ratio;
      const lo = Math.max(0, Math.ceil(t - halfWidth));
      let hi = Math.floor(t + halfWidth);
      if (atEnd) hi = Math.min(lastIdx, hi);
      let acc = 0;
      for (let i = lo; i <= hi; i++) {
        const x = i - t;
        const pos = (Math.abs(x) / halfWidth) * TABLE_SIZE;
        const j = Math.min(TABLE_SIZE - 1, pos | 0);
        const w = win[j] + (win[j + 1] - win[j]) * (pos - j);
        const arg = 2 * fc * x;
        const sinc = arg === 0 ? 1 : Math.sin(Math.PI * arg) / (Math.PI * arg);
        acc += buf[i - bufStart] * 2 * fc * sinc * w;
      }
      out[k] = acc;
    }
    this.nOutDone += out.length;
    // drop input no longer needed by the next output sample
    const keepFrom = Math.max(0, Math.ceil(this.nOutDone / ratio - halfWidth));
    const drop = Math.min(this.bufLen, keepFrom - this.bufStart);
    if (drop > 0) {
      this.buf.copyWithin(0, drop, this.bufLen);
      this.bufStart += drop;
      this.bufLen -= drop;
    }
    return out;
  }

  private append(x: Float32Array) {
    if (this.bufLen + x.length > this.buf.length) {
      const nb = new Float32Array(Math.max(2 * this.buf.length, this.bufLen + x.length));
      nb.set(this.buf.subarray(0, this.bufLen));
      this.buf = nb;
    }
    this.buf.set(x, this.bufLen);
    this.bufLen += x.length;
  }
}

export function resample(input: Float32Array, fsIn: number, fsOut: number): Float32Array {
  if (fsIn === fsOut) return input;
  const r = new StreamResampler(fsIn, fsOut);
  const a = r.push(input);
  const b = r.flush();
  const out = new Float32Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}
