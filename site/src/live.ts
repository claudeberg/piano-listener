import type { NoteEvent } from "../../src/index.js";
import type { FromLive, LiveMethod, ToLive } from "./protocol.js";
import type { RollNote } from "./roll.js";
import type { AudioCapture } from "./audio-capture.js";

export interface LiveCallbacks {
  onLoading(loaded: number, total: number | undefined): void;
  onUpdate(u: Extract<FromLive, { type: "update" }>): void;
  onError(message: string): void;
}

/**
 * Live transcription: audio from the AudioCapture (microphone, or an example clip) goes to a worker
 * running the chosen note finder (the realtime model, or the piano learner's NMF detector). Notes are kept on the stream timeline; event times are
 * already latency-compensated by the model (they say when the key was pressed, not when it was
 * reported).
 */
export class LiveSession {
  readonly notes: RollNote[] = [];
  readonly held = new Set<number>();
  private readonly open = new Map<number, RollNote>();
  private readonly worker = new Worker(new URL("./live-worker.ts", import.meta.url), { type: "module" });
  private loaded: Promise<void> | null = null;
  running = false;

  constructor(
    private readonly modelBase: string,
    private readonly capture: AudioCapture,
    private readonly cb: LiveCallbacks,
  ) {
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

  /** Stream time now (s). */
  now(): number {
    return this.capture.now();
  }

  /** Must be called from a user gesture (iOS requires it to start audio). */
  async startMicrophone(method: LiveMethod): Promise<void> {
    if (method === "amt") await this.load();
    this.reset();
    await this.capture.startMicrophone((port, sampleRate) => this.connect(method, port, sampleRate));
    this.running = true;
  }

  /** Play `buffer` and transcribe it live. Resolves with the clip's start on the stream timeline. */
  async startClip(method: LiveMethod, buffer: AudioBuffer, onEnded: () => void): Promise<number> {
    if (method === "amt") await this.load();
    this.reset();
    const at = await this.capture.startClip(buffer, (port, sampleRate) => this.connect(method, port, sampleRate), onEnded);
    this.running = true;
    return at;
  }

  stop(): void {
    if (!this.running) return;
    this.running = false;
    this.post({ type: "stop" });
    this.capture.stop();
    // close notes still sounding at the current time
    const t = this.now();
    for (const n of this.open.values()) n.end = t;
    this.open.clear();
    this.held.clear();
  }

  private reset() {
    this.notes.length = 0;
    this.open.clear();
    this.held.clear();
  }

  private connect(method: LiveMethod, port: MessagePort, sampleRate: number) {
    this.post({ type: "start", method, sampleRate, port }, [port]);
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
