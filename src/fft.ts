/**
 * Real-input FFT, size N (power of two), float64.
 * Computes |X_k|^2 for k = 0..N/2 with "ortho" normalisation (X scaled by 1/sqrt(N)),
 * matching torch.fft.rfft(..., norm="ortho").abs().pow(2).
 *
 * Implementation: N-point real FFT via an N/2-point complex FFT of the packed sequence
 * z[n] = x[2n] + i x[2n+1], then the standard split step.
 */
export class RealPowerFFT {
  readonly n: number;
  private readonly half: number;
  private readonly rev: Uint32Array;
  private readonly cosT: Float64Array; // twiddles for the N/2 complex FFT
  private readonly sinT: Float64Array;
  private readonly cosS: Float64Array; // twiddles for the split step, k = 0..N/2
  private readonly sinS: Float64Array;
  private readonly re: Float64Array;
  private readonly im: Float64Array;

  constructor(n: number) {
    if (n < 4 || (n & (n - 1)) !== 0) throw new Error(`FFT size must be a power of two >= 4, got ${n}`);
    this.n = n;
    const h = n >> 1;
    this.half = h;
    const bits = Math.log2(h);
    this.rev = new Uint32Array(h);
    for (let i = 0; i < h; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
    this.cosT = new Float64Array(h >> 1);
    this.sinT = new Float64Array(h >> 1);
    for (let i = 0; i < h >> 1; i++) {
      this.cosT[i] = Math.cos((2 * Math.PI * i) / h);
      this.sinT[i] = -Math.sin((2 * Math.PI * i) / h);
    }
    this.cosS = new Float64Array(h + 1);
    this.sinS = new Float64Array(h + 1);
    for (let k = 0; k <= h; k++) {
      this.cosS[k] = Math.cos((2 * Math.PI * k) / n);
      this.sinS[k] = -Math.sin((2 * Math.PI * k) / n);
    }
    this.re = new Float64Array(h);
    this.im = new Float64Array(h);
  }

  /**
   * @param x     input samples (length >= offset + n), read as x[offset + i] * win[i]
   * @param win   window of length n
   * @param out   receives n/2+1 power values starting at outOffset
   */
  power(x: Float64Array, offset: number, win: Float64Array, out: Float32Array, outOffset: number): void {
    const h = this.half;
    const re = this.re;
    const im = this.im;
    const rev = this.rev;
    for (let i = 0; i < h; i++) {
      const j = rev[i];
      re[j] = x[offset + 2 * i] * win[2 * i];
      im[j] = x[offset + 2 * i + 1] * win[2 * i + 1];
    }
    // iterative radix-2 DIT on N/2 points
    for (let size = 2; size <= h; size <<= 1) {
      const halfSize = size >> 1;
      const step = h / size;
      for (let start = 0; start < h; start += size) {
        for (let k = 0, t = 0; k < halfSize; k++, t += step) {
          const a = start + k;
          const b = a + halfSize;
          const c = this.cosT[t];
          const s = this.sinT[t];
          const tr = re[b] * c - im[b] * s;
          const ti = re[b] * s + im[b] * c;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
    // split: X[k] = E[k] + W^k O[k], E = (Z[k] + conj Z[h-k])/2, O = (Z[k] - conj Z[h-k])/(2i)
    const scale = 1 / this.n; // ortho: |X/sqrt(N)|^2 = |X|^2 / N
    for (let k = 0; k <= h; k++) {
      const k1 = k === h ? 0 : k;
      const k2 = k === 0 ? 0 : h - k;
      const zr = re[k1], zi = im[k1];
      const cr = re[k2], ci = -im[k2];
      const er = 0.5 * (zr + cr), ei = 0.5 * (zi + ci);
      // (Z - conjZ')/(2i) = (dr + i di)/(2i) = (di - i dr)/2
      const dr = zr - cr, di = zi - ci;
      const or = 0.5 * di, oi = -0.5 * dr;
      const wr = this.cosS[k], wi = this.sinS[k];
      const xr = er + (or * wr - oi * wi);
      const xi = ei + (or * wi + oi * wr);
      out[outOffset + k] = (xr * xr + xi * xi) * scale;
    }
  }
}
