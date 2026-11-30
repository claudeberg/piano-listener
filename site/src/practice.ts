import { midiToName } from "../../src/wait/music/notes.js";
import type { WaitDetectorKind } from "../../src/wait/detectors.js";
import type { Hand } from "../../src/wait/music/score.js";
import type { AudioCapture } from "./audio-capture.js";
import { Keyboard } from "./keyboard.js";
import type { FromPractice, ToPractice } from "./protocol.js";

export interface PracticeElements {
  status: HTMLElement;
  progress: HTMLProgressElement;
  last: HTMLElement;
  keyboard: HTMLCanvasElement;
}

const WAIT = "#f0a030"; // keys the current step waits for
const RIGHT = "#2e9d4f";
const WRONG = "#d33";
const FLASH_MS = 400;

/**
 * Wait-mode practice through the microphone: the song waits for the shown keys, like the piano
 * learner. Lets a wait-mode detector be tried on a real setup (e.g. a tablet's piano app).
 */
export class PracticeController {
  running = false;
  onStopped: () => void = () => {};
  private readonly worker = new Worker(new URL("./practice-worker.ts", import.meta.url), { type: "module" });
  private readonly keyboard: Keyboard;
  private remaining: number[] = [];
  private flashes = new Map<number, { color: string; until: number }>();
  private raf = 0;

  constructor(
    private readonly el: PracticeElements,
    private readonly capture: AudioCapture,
    private readonly modelBase: string,
  ) {
    this.keyboard = new Keyboard(el.keyboard);
    this.worker.onmessage = (e: MessageEvent<FromPractice>) => this.onWorker(e.data);
    this.fit();
    this.draw();
  }

  /** Must be called from a user gesture (starts the microphone). */
  async start(songId: string, hands: Hand[], detector: WaitDetectorKind): Promise<void> {
    this.flashes.clear();
    this.remaining = [];
    this.el.last.textContent = "";
    this.el.status.textContent = "Starting microphone…";
    this.running = true;
    try {
      await this.capture.startMicrophone((port, sampleRate) =>
        this.post({ type: "start", songId, hands, detector, modelBase: this.modelBase, sampleRate, port }, [port]));
    } catch (e) {
      this.stop();
      throw e;
    }
    this.loop();
  }

  stop(): void {
    if (!this.running) return;
    this.running = false;
    this.post({ type: "stop" });
    this.capture.stop();
    cancelAnimationFrame(this.raf);
    this.remaining = [];
    this.flashes.clear();
    this.draw();
    this.onStopped();
  }

  fit(): void {
    this.keyboard.fit(this.el.keyboard.parentElement!.clientWidth, 70);
  }

  private onWorker(m: FromPractice) {
    if (m.type === "loading") {
      this.el.progress.hidden = false;
      if (m.total) {
        this.el.progress.max = m.total;
        this.el.progress.value = m.loaded;
      } else this.el.progress.removeAttribute("value");
      this.el.status.textContent = `Loading the realtime model… ${(m.loaded / 1e6).toFixed(1)} MB`;
    } else if (m.type === "ready") {
      this.el.progress.hidden = true;
      this.el.status.textContent = "Listening. Play the orange keys.";
    } else if (m.type === "error") {
      this.el.status.textContent = `Error: ${m.message}`;
      this.stop();
    } else if (this.running) {
      this.remaining = m.remaining;
      const now = performance.now();
      for (const mv of m.moves) this.flashes.set(mv.midi, { color: mv.right ? RIGHT : WRONG, until: now + FLASH_MS });
      const last = m.moves.at(-1);
      if (last) {
        this.el.last.textContent = `${last.right ? "✓" : "✗ wrong:"} ${midiToName(last.midi)}, heard ${Math.round(last.delayMs)} ms after it was played`;
      }
      this.el.status.textContent = m.finished
        ? `Done! ${m.total} steps, ${m.mistakes} ${m.mistakes === 1 ? "mistake" : "mistakes"}.`
        : `Step ${m.position + 1} of ${m.total} · ${m.mistakes} ${m.mistakes === 1 ? "mistake" : "mistakes"}` +
          (m.detector === "bass masked" ? " · no bass in the input: listening above 250 Hz" : "");
      if (m.finished) this.stop();
    }
  }

  private loop = () => {
    this.draw();
    if (this.running) this.raf = requestAnimationFrame(this.loop);
  };

  private draw() {
    const colors = new Map<number, string>(this.remaining.map((m) => [m, WAIT]));
    const now = performance.now();
    for (const [m, f] of this.flashes) {
      if (f.until > now) colors.set(m, f.color);
      else this.flashes.delete(m);
    }
    this.keyboard.draw(colors);
  }

  private post(m: ToPractice, transfer: Transferable[] = []) {
    this.worker.postMessage(m, transfer);
  }
}
