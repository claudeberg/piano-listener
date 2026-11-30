import captureUrl from "./capture-worklet.ts?worker&url";

/**
 * Audio input for the page: one AudioContext, the capture worklet, the microphone (with the
 * sensitivity gain) or a clip played to the speakers. Audio goes to a worker over a MessagePort
 * as mono Float32Array blocks at the context's sample rate. Stream time 0 is the first sample the
 * worklet forwarded.
 */
export class AudioCapture {
  /** Input peak level per worklet batch (~8 ms), after the sensitivity gain. */
  onLevel: (peak: number) => void = () => {};
  running = false;
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private sink: GainNode | null = null;
  private source: AudioNode | null = null;
  /** silent input kept connected while running, so the worklet always runs and downstream
   *  processing keeps advancing after a clip ends or a microphone track pauses */
  private keepAlive: ConstantSourceNode | null = null;
  private mic: MediaStream | null = null;
  /** gain applied to the microphone only (dB); clips are played unchanged */
  private micGainDb = 0;
  private micGain: GainNode | null = null;
  /** context time (s) of stream sample 0 */
  private streamStartCtx = 0;

  /** Microphone sensitivity in dB (applies immediately while listening). */
  setMicGainDb(db: number): void {
    this.micGainDb = db;
    if (this.micGain) this.micGain.gain.value = 10 ** (db / 20);
  }

  /** Stream time now (s). */
  now(): number {
    return this.ctx ? this.ctx.currentTime - this.streamStartCtx : 0;
  }

  /**
   * Decode audio at the context's sample rate. Playing a buffer at another rate makes the browser
   * resample it in the source node (linear interpolation in Chromium); decodeAudioData resamples
   * once, with its own (better) resampler.
   */
  async decode(data: ArrayBuffer): Promise<AudioBuffer> {
    return (await this.context()).decodeAudioData(data);
  }

  /**
   * Stream the microphone. `connect` receives the port and sample rate to hand to a worker.
   * Must be called from a user gesture (iOS requires it to start audio).
   */
  async startMicrophone(connect: (port: MessagePort, sampleRate: number) => void): Promise<void> {
    const ctx = await this.context();
    // raw signal: echo cancellation / noise suppression / AGC distort piano tone and dynamics
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    await this.begin(connect);
    this.mic = mic;
    this.source = ctx.createMediaStreamSource(mic);
    this.micGain = ctx.createGain();
    this.micGain.gain.value = 10 ** (this.micGainDb / 20);
    this.source.connect(this.micGain).connect(this.node!);
  }

  /** Play `buffer` to the speakers and stream it. Resolves with the clip's start on the stream timeline. */
  async startClip(buffer: AudioBuffer, connect: (port: MessagePort, sampleRate: number) => void, onEnded: () => void): Promise<number> {
    const ctx = await this.context();
    await this.begin(connect);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    src.connect(this.node!);
    const at = ctx.currentTime + 0.1;
    src.start(at);
    src.onended = onEnded;
    this.source = src;
    return at - this.streamStartCtx;
  }

  stop(): void {
    if (!this.running) return;
    this.running = false;
    if (this.source instanceof AudioBufferSourceNode) {
      this.source.onended = null;
      try {
        this.source.stop();
      } catch {
        /* not started */
      }
    }
    this.source?.disconnect();
    this.source = null;
    this.micGain?.disconnect();
    this.micGain = null;
    this.keepAlive?.stop();
    this.keepAlive?.disconnect();
    this.keepAlive = null;
    this.mic?.getTracks().forEach((t) => t.stop());
    this.mic = null;
    this.node?.disconnect();
    this.node = null;
    this.onLevel(0);
  }

  private async context(): Promise<AudioContext> {
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
      await this.ctx.audioWorklet.addModule(captureUrl);
    }
    if (this.ctx.state !== "running") await this.ctx.resume();
    return this.ctx;
  }

  /** New stream: worklet node -> worker port; resolves once the worklet reports stream sample 0. */
  private async begin(connect: (port: MessagePort, sampleRate: number) => void): Promise<void> {
    this.stop();
    const ctx = this.ctx!;
    const node = new AudioWorkletNode(ctx, "piano-listener-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      channelCount: 1,
      channelCountMode: "explicit", // the browser downmixes stereo sources to mono
      channelInterpretation: "speakers",
    });
    // A worklet must be pulled by the destination to run; route it there through a silent gain.
    if (!this.sink) {
      this.sink = ctx.createGain();
      this.sink.gain.value = 0;
      this.sink.connect(ctx.destination);
    }
    node.connect(this.sink);
    const ch = new MessageChannel();
    connect(ch.port2, ctx.sampleRate);
    const started = new Promise<void>((resolve) => {
      node.port.onmessage = (e: MessageEvent<{ startFrame?: number; peak?: number }>) => {
        if (e.data.startFrame !== undefined) {
          this.streamStartCtx = e.data.startFrame / ctx.sampleRate;
          resolve();
        }
        if (e.data.peak !== undefined) this.onLevel(e.data.peak);
      };
    });
    node.port.postMessage({ port: ch.port1 }, [ch.port1]);
    this.node = node;
    this.running = true;
    this.keepAlive = ctx.createConstantSource();
    this.keepAlive.offset.value = 0;
    this.keepAlive.connect(node);
    this.keepAlive.start();
    await started;
  }
}
