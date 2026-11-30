import { Spectrogram, SpectralFlux, FFT_SIZE, HOP, SAMPLE_RATE, N_BINS } from './spectrum.js';
import { NoteDetector, type FrameResult } from './noteDetector.js';
import { NoteDictionary } from './nmf.js';

/**
 * Streaming front end: takes 22050 Hz audio in chunks of any size, emits one
 * analysis frame every HOP samples (23.2 ms), and runs the note detector on
 * the candidate notes supplied for that moment.
 */
export class Listener {
  private buf = new Float32Array(FFT_SIZE);
  private filled = 0;          // samples in buf
  private sinceFrame = 0;      // samples since the last frame
  private total = 0;           // samples received
  private readonly sg = new Spectrogram();
  private readonly sf = new SpectralFlux();
  private readonly spec = new Float32Array(N_BINS);
  readonly detector: NoteDetector;

  constructor(dict: NoteDictionary = new NoteDictionary(), rejectNoise = true, opts: { bassMask?: boolean } = {}) {
    this.detector = new NoteDetector(dict, rejectNoise, opts);
  }

  /** Seconds of audio received. */
  get time(): number { return this.total / SAMPLE_RATE; }

  /** Last analysed spectrum (valid after a frame). */
  get spectrum(): Float32Array { return this.spec; }

  push(samples: Float32Array, candidates: () => readonly number[], onFrame: (r: FrameResult) => void): void {
    for (let i = 0; i < samples.length; i++) {
      if (this.filled < FFT_SIZE) this.buf[this.filled++] = samples[i];
      else { this.buf.copyWithin(0, 1); this.buf[FFT_SIZE - 1] = samples[i]; }
      this.total++;
      this.sinceFrame++;
      if (this.filled === FFT_SIZE && this.sinceFrame >= HOP) {
        this.sinceFrame = 0;
        this.sg.frame(this.buf, this.spec);
        const flux = this.sf.next(this.buf);
        // Frame time = centre of the analysis window.
        const t = (this.total - FFT_SIZE / 2) / SAMPLE_RATE;
        let e = 0;
        for (let k = 0; k < FFT_SIZE; k++) e += this.buf[k] * this.buf[k];
        const levelDb = 10 * Math.log10(e / FFT_SIZE + 1e-20);
        onFrame(this.detector.process(this.spec, flux, t, candidates(), levelDb));
      }
    }
  }
}
