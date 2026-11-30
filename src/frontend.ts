import { RealPowerFFT } from "./fft.js";

/**
 * Front end for one fixed-length segment, reproducing transkun's
 *   makeFrame (left pad windowSize/2, hop) -> per-segment gain normalisation
 *   (mean / unbiased std over every sample of every frame of every channel)
 *   -> 6 windows -> rfft(ortho) -> |.|^2 -> mean over audio channels.
 *
 * Output layout: [frame][window][bin] float32, i.e. the ONNX input [1, T, 6, nBins].
 */
export interface FrontEndParams {
  hopSize: number; // 1024 samples @ 44.1 kHz
  windowSize: number; // 4096 samples
  nWindows: number; // 6 (Hann + 5 learned Gaussian windows)
  nFrames: number; // 691 for a 16 s segment
}

export class FrontEnd {
  private readonly fft: RealPowerFFT;
  private readonly windows: Float64Array[];
  private readonly padded: Float64Array;
  readonly nBins: number;

  constructor(private readonly p: FrontEndParams, windows: Float32Array) {
    if (windows.length !== p.nWindows * p.windowSize) {
      throw new Error(`windows: expected ${p.nWindows * p.windowSize} values, got ${windows.length}`);
    }
    this.fft = new RealPowerFFT(p.windowSize);
    this.windows = [];
    for (let w = 0; w < p.nWindows; w++) {
      this.windows.push(Float64Array.from(windows.subarray(w * p.windowSize, (w + 1) * p.windowSize)));
    }
    this.nBins = p.windowSize / 2 + 1;
    // padded signal length covered by the frames: (nFrames-1)*hop + windowSize
    this.padded = new Float64Array((p.nFrames - 1) * p.hopSize + p.windowSize);
  }

  /**
   * @param channels segment audio per channel, each exactly segmentSamples long (zero-padded by caller)
   */
  compute(channels: Float32Array[]): Float32Array {
    const { hopSize, windowSize, nWindows, nFrames } = this.p;
    const nBins = this.nBins;
    const lPad = windowSize >> 1;
    const out = new Float32Array(nFrames * nWindows * nBins);
    const tmp = new Float32Array(nBins);
    const pad = this.padded;

    // Gain normalisation statistics over the framed tensor [C, T, W]. Each padded sample
    // contributes once per frame covering it, so accumulate with that multiplicity.
    let n = 0, sum = 0, sumSq = 0;
    const cover = this.coverCounts();
    for (const ch of channels) {
      this.fillPadded(ch, lPad);
      for (let i = 0; i < pad.length; i++) {
        const c = cover[i];
        if (c === 0) continue;
        const v = pad[i];
        sum += c * v;
        sumSq += c * v * v;
      }
      n += nFrames * windowSize;
    }
    const mean = sum / n;
    const variance = Math.max(0, (sumSq - n * mean * mean) / (n - 1));
    const invStd = 1 / (Math.sqrt(variance) + 1e-8);

    for (const ch of channels) {
      this.fillPadded(ch, lPad);
      for (let i = 0; i < pad.length; i++) pad[i] = (pad[i] - mean) * invStd;
      for (let t = 0; t < nFrames; t++) {
        for (let w = 0; w < nWindows; w++) {
          this.fft.power(pad, t * hopSize, this.windows[w], tmp, 0);
          const base = (t * nWindows + w) * nBins;
          for (let k = 0; k < nBins; k++) out[base + k] += tmp[k];
        }
      }
    }
    if (channels.length > 1) {
      const inv = 1 / channels.length;
      for (let i = 0; i < out.length; i++) out[i] *= inv;
    }
    return out;
  }

  private coverCountsCache: Uint8Array | null = null;
  private coverCounts(): Uint8Array {
    if (this.coverCountsCache) return this.coverCountsCache;
    const { hopSize, windowSize, nFrames } = this.p;
    const c = new Uint8Array(this.padded.length);
    for (let t = 0; t < nFrames; t++) for (let i = 0; i < windowSize; i++) c[t * hopSize + i]++;
    this.coverCountsCache = c;
    return c;
  }

  private fillPadded(ch: Float32Array, lPad: number): void {
    const pad = this.padded;
    pad.fill(0);
    const n = Math.min(ch.length, pad.length - lPad);
    for (let i = 0; i < n; i++) pad[lPad + i] = ch[i];
  }
}
