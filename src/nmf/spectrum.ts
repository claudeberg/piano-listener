/**
 * Spectral front end for note detection.
 *
 * Audio at SAMPLE_RATE is cut into frames of FFT_SIZE samples (Hann window)
 * every HOP samples, and each frame's magnitude spectrum is resampled onto a
 * log-frequency axis with BINS_PER_SEMITONE bins per semitone from A0 up to
 * MAX_HZ. A log-frequency axis gives every key the same number of bins, so
 * spectral templates of different notes are comparable (the representation
 * used by the NMF piano-transcription literature, e.g. Benetos & Dixon).
 *
 * Constants (22050 Hz input):
 *   FFT_SIZE 2048 -> 93 ms window, 10.8 Hz bin spacing (186 ms smeared repeats
 *                    of one key 375 ms apart: rise only 4-6 dB)
 *   HOP 512       -> 23.2 ms between frames (43.1 frames/s)
 *   log axis      -> 3 bins/semitone, 27.5 Hz .. 8 kHz = 295 bins
 */
export const SAMPLE_RATE = 22050;
export const FFT_SIZE = 2048;
export const HOP = 512;
export const BINS_PER_SEMITONE = 3;
const MIN_HZ = 27.5; // A0
const MAX_HZ = 8000;
export const N_BINS = Math.floor(Math.log2(MAX_HZ / MIN_HZ) * 12 * BINS_PER_SEMITONE) + 1;

/** Centre frequency of log bin b. */
export function binHz(b: number): number {
  return MIN_HZ * Math.pow(2, b / (12 * BINS_PER_SEMITONE));
}

/** In-place iterative radix-2 complex FFT. re/im length must be a power of two. */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ar = re[i + k + len / 2], ai = im[i + k + len / 2];
        const tr = ar * cr - ai * ci, ti = ar * ci + ai * cr;
        re[i + k + len / 2] = re[i + k] - tr;
        im[i + k + len / 2] = im[i + k] - ti;
        re[i + k] += tr;
        im[i + k] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/**
 * Maps a linear magnitude spectrum onto the log axis. Where log bins are
 * narrower than FFT bins (below ~160 Hz) the magnitude is linearly
 * interpolated at the bin centre; above, the log bin takes the largest
 * FFT magnitude inside it, so a partial is never split between two bins.
 */
class LogMapper {
  private readonly lo = new Int32Array(N_BINS);
  private readonly hi = new Int32Array(N_BINS);
  private readonly pos = new Float64Array(N_BINS);

  constructor() {
    const df = SAMPLE_RATE / FFT_SIZE;
    const half = Math.pow(2, 1 / (2 * 12 * BINS_PER_SEMITONE));
    for (let b = 0; b < N_BINS; b++) {
      const f = binHz(b);
      this.pos[b] = f / df;
      this.lo[b] = Math.ceil(f / half / df);
      this.hi[b] = Math.floor((f * half) / df);
    }
  }

  map(mag: Float64Array, out: Float32Array): void {
    for (let b = 0; b < N_BINS; b++) {
      let v: number;
      if (this.hi[b] >= this.lo[b]) {
        v = 0;
        for (let k = this.lo[b]; k <= this.hi[b]; k++) v = Math.max(v, mag[k]);
      } else {
        const k = Math.floor(this.pos[b]);
        const fr = this.pos[b] - k;
        v = mag[k] + fr * (mag[k + 1] - mag[k]);
      }
      out[b] = v;
    }
  }
}

/** Turns successive FFT_SIZE-sample frames into log-frequency magnitude spectra. */
export class Spectrogram {
  private readonly win = new Float64Array(FFT_SIZE);
  private readonly re = new Float64Array(FFT_SIZE);
  private readonly im = new Float64Array(FFT_SIZE);
  private readonly mag = new Float64Array(FFT_SIZE / 2 + 1);
  private readonly mapper = new LogMapper();

  constructor() {
    // Hann window scaled so a full-scale sine gives magnitude ~1.
    let sum = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      this.win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT_SIZE);
      sum += this.win[i];
    }
    for (let i = 0; i < FFT_SIZE; i++) this.win[i] *= 2 / sum;
  }

  /** Log-frequency magnitude spectrum of frame[0..FFT_SIZE). */
  frame(frame: Float32Array, out: Float32Array = new Float32Array(N_BINS)): Float32Array {
    for (let i = 0; i < FFT_SIZE; i++) {
      this.re[i] = frame[i] * this.win[i];
      this.im[i] = 0;
    }
    fft(this.re, this.im);
    for (let k = 0; k <= FFT_SIZE / 2; k++) this.mag[k] = Math.hypot(this.re[k], this.im[k]);
    this.mapper.map(this.mag, out);
    return out;
  }

  /** All frames of a signal (frame i covers samples [i*HOP, i*HOP + FFT_SIZE)). */
  all(signal: Float32Array): Float32Array[] {
    const out: Float32Array[] = [];
    for (let s = 0; s + FFT_SIZE <= signal.length; s += HOP) out.push(this.frame(signal.subarray(s, s + FFT_SIZE)));
    return out;
  }
}

/** Time (s) of the centre of frame i produced by Spectrogram.all. */
export function frameTime(i: number): number {
  return (i * HOP + FFT_SIZE / 2) / SAMPLE_RATE;
}

/**
 * Broadband onset strength: half-wave-rectified spectral flux of the
 * log-compressed magnitude spectrum (Dixon 2006, "Onset Detection Revisited";
 * Böck, Krebs & Schedl 2012). A short window (FLUX_SIZE = 1024 samples,
 * 46 ms at 22050 Hz) gives the timing precision the 186 ms note window lacks.
 *   flux(t) = sum_k max(0, log(1 + C*|X_t(k)|) - log(1 + C*|X_(t-1)(k)|))
 * C = 1000 compresses dynamics so soft strikes under loud ringing notes count.
 */
export const FLUX_SIZE = 1024;
const FLUX_C = 1000;

export class SpectralFlux {
  private readonly win = new Float64Array(FLUX_SIZE);
  private readonly re = new Float64Array(FLUX_SIZE);
  private readonly im = new Float64Array(FLUX_SIZE);
  private prev: Float64Array | null = null;

  constructor() {
    for (let i = 0; i < FLUX_SIZE; i++) this.win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FLUX_SIZE);
  }

  reset(): void { this.prev = null; }

  /** Flux of the newest FLUX_SIZE samples of frame (end-aligned). */
  next(frame: Float32Array): number {
    const off = frame.length - FLUX_SIZE;
    for (let i = 0; i < FLUX_SIZE; i++) { this.re[i] = frame[off + i] * this.win[i]; this.im[i] = 0; }
    fft(this.re, this.im);
    const cur = new Float64Array(FLUX_SIZE / 2 + 1);
    let flux = 0;
    for (let k = 0; k <= FLUX_SIZE / 2; k++) {
      cur[k] = Math.log1p(FLUX_C * Math.hypot(this.re[k], this.im[k]));
      if (this.prev) flux += Math.max(0, cur[k] - this.prev[k]);
    }
    this.prev = cur;
    return flux;
  }
}
