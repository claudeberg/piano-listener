// AudioWorklet processor: forwards mono input to the live worker over a MessagePort.
// Blocks of 128 frames are batched to >= BATCH frames (~8 ms at 48 kHz) to limit message rate;
// that adds at most 8 ms of latency, well under the model's 32 ms hop.

declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  abstract process(inputs: Float32Array[][], outputs: Float32Array[][], parameters: Record<string, Float32Array>): boolean;
}
declare function registerProcessor(name: string, ctor: new () => AudioWorkletProcessor): void;
declare const currentFrame: number; // AudioWorkletGlobalScope: frame index of the current render quantum

const BATCH = 384;

class CaptureProcessor extends AudioWorkletProcessor {
  private out: MessagePort | null = null;
  private buf = new Float32Array(BATCH * 2);
  private n = 0;
  private peak = 0;
  private started = false;

  constructor() {
    super();
    this.port.onmessage = (e: MessageEvent<{ port?: MessagePort }>) => {
      if (e.data.port) this.out = e.data.port;
    };
  }

  process(inputs: Float32Array[][]): boolean {
    const ch = inputs[0]?.[0]; // node is configured mono (channelCount 1, explicit): browser downmixes
    if (!ch || !this.out) return true;
    if (!this.started) {
      // tell the page which context frame is sample 0 of the stream (for aligning playback)
      this.started = true;
      this.port.postMessage({ startFrame: currentFrame });
    }
    if (this.n + ch.length > this.buf.length) this.flush();
    this.buf.set(ch, this.n);
    this.n += ch.length;
    for (let i = 0; i < ch.length; i++) this.peak = Math.max(this.peak, Math.abs(ch[i]));
    if (this.n >= BATCH) this.flush();
    return true;
  }

  private flush() {
    if (!this.out || this.n === 0) return;
    const block = this.buf.slice(0, this.n);
    this.out.postMessage(block, [block.buffer]);
    this.port.postMessage({ peak: this.peak }); // level meter for the page
    this.peak = 0;
    this.n = 0;
  }
}

registerProcessor("piano-listener-capture", CaptureProcessor);
