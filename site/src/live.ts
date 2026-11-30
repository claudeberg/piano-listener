import type { NoteEvent } from "../../src/index.js";
import type { FromLive, ToLive } from "./protocol.js";
import type { RollNote } from "./roll.js";
import captureUrl from "./capture-worklet.ts?worker&url";

export interface LiveCallbacks {
  onLoading(loaded: number, total: number | undefined): void;
  onUpdate(u: Extract<FromLive, { type: "update" }>): void;
  onLevel(peak: number): void;
  onError(message: string): void;
}

/**
 * Live transcription: audio (microphone, or an example clip played through the speakers) goes
 * through an AudioWorklet to a worker running the realtime model. Notes are kept on the stream
 * timeline: t = 0 is the first sample the worklet forwarded; event times are already
 * latency-compensated by the model (they say when the key was pressed, not when it was reported).
 */
export class LiveSession {
  readonly notes: RollNote[] = [];
  readonly held = new Set<number>();
  private readonly open = new Map<number, RollNote>();
  private readonly worker = new Worker(new URL("./live-worker.ts", import.meta.url), { type: "module" });
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private sink: GainNode | null = null;
  private source: AudioNode | null = null;
  /** silent input kept connected for the whole session, so the worklet always runs and
   *  the model keeps advancing after a clip ends or a microphone track pauses */
  private keepAlive: ConstantSourceNode | null = null;
  private mic: MediaStream | null = null;
  /** gain applied to the microphone only (dB); examples are played unchanged */
  private micGainDb = 0;
  private micGain: GainNode | null = null;
  private loaded: Promise<void> | null = null;
  /** context time (s) of stream sample 0 */
  private streamStartCtx = 0;
  running = false;

  constructor(private readonly modelBase: string, private readonly cb: LiveCallbacks) {
    this.worker.onmessage = (e: MessageEvent<FromLive>) => this.onWorker(e.data);
  }

  load(): Promise<void> {
    this.loaded ??= new Promise<void>((resolve, reject) => {
      const onMsg = (e: MessageEvent<FromLive>) => {
        if (e.data.type === "ready") {
          this.worker.removeEventListener("message", onMsg);
          resolve();
        } else if (e.data.type === "error") {
          this.worker.removeEventListener("message", onMsg);
          this.loaded = null;
          reject(new Error(e.data.message));
        }
      };
      this.worker.addEventListener("message", onMsg);
      this.post({ type: "load", modelBase: this.modelBase });
    });
    return this.loaded;
  }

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
   * Decode audio at the live context's sample rate. Playing a buffer at another rate makes the
   * browser resample it in the source node (linear interpolation in Chromium); decodeAudioData
   * resamples once, with its own (better) resampler.
   */
  async decode(data: ArrayBuffer): Promise<AudioBuffer> {
    return (await this.context()).decodeAudioData(data);
  }

  /** Must be called from a user gesture (iOS requires it to start audio). */
  async startMicrophone(): Promise<void> {
    const ctx = await this.context();
    // raw signal: echo cancellation / noise suppression / AGC distort piano tone and dynamics
    this.mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    await this.load();
    await this.begin();
    this.source = ctx.createMediaStreamSource(this.mic);
    this.micGain = ctx.createGain();
    this.micGain.gain.value = 10 ** (this.micGainDb / 20);
    this.source.connect(this.micGain).connect(this.node!);
  }

  /** Play `buffer` and transcribe it live. Resolves with the clip's start on the stream timeline. */
  async startClip(buffer: AudioBuffer, onEnded: () => void): Promise<number> {
    const ctx = await this.context();
    await this.load();
    await this.begin();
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
    this.post({ type: "stop" });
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
    // close notes still sounding at the current time
    const t = this.now();
    for (const n of this.open.values()) n.end = t;
    this.open.clear();
    this.held.clear();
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
  private async begin(): Promise<void> {
    this.stop();
    const ctx = this.ctx!;
    this.notes.length = 0;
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
    this.post({ type: "start", sampleRate: ctx.sampleRate, port: ch.port2 }, [ch.port2]);
    const started = new Promise<void>((resolve) => {
      node.port.onmessage = (e: MessageEvent<{ startFrame?: number; peak?: number }>) => {
        if (e.data.startFrame !== undefined) {
          this.streamStartCtx = e.data.startFrame / ctx.sampleRate;
          resolve();
        }
        if (e.data.peak !== undefined) this.cb.onLevel(e.data.peak);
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

  private onWorker(m: FromLive) {
    if (m.type === "loading") this.cb.onLoading(m.loaded, m.total);
    else if (m.type === "error") this.cb.onError(m.message);
    else if (m.type === "update") {
      if (!this.running) return;
      for (const e of m.events) this.apply(e);
      this.cb.onUpdate(m);
    }
  }

  private apply(e: NoteEvent) {
    if (e.type === "on") {
      const prev = this.open.get(e.pitch);
      if (prev) prev.end = e.time;
      const n: RollNote = { pitch: e.pitch, start: e.time };
      this.notes.push(n);
      this.open.set(e.pitch, n);
      this.held.add(e.pitch);
    } else {
      const n = this.open.get(e.pitch);
      if (n) n.end = e.time;
      this.open.delete(e.pitch);
      this.held.delete(e.pitch);
    }
  }

  private post(m: ToLive, transfer: Transferable[] = []) {
    this.worker.postMessage(m, transfer);
  }
}
