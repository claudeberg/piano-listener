import { AMT_GATE_THRESHOLD, type Transcription } from "../../src/index.js";
import { LiveSession } from "./live.js";
import { AudioCapture } from "./audio-capture.js";
import { PracticeController } from "./practice.js";
import { WAIT_DETECTORS, type WaitDetectorKind } from "../../src/wait/detectors.js";
import { SONGS } from "../../src/wait/music/songs.js";
import type { Hand } from "../../src/wait/music/score.js";
import { PianoRoll, type RollNote } from "./roll.js";
import { Keyboard } from "./keyboard.js";
import { scoreNotes } from "./evaluate.js";
import type { FromOffline, ToOffline } from "./protocol.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const modelBase = new URL("./models/", document.baseURI).href;
const mb = (n: number) => `${(n / 1e6).toFixed(1)} MB`;

/** Model download progress; an unknown total (compressed response) shows an indeterminate bar. */
function showLoading(bar: HTMLProgressElement, status: HTMLElement, what: string, loaded: number, total: number | undefined) {
  bar.hidden = false;
  if (total) {
    bar.max = total;
    bar.value = loaded;
  } else bar.removeAttribute("value");
  status.textContent = `Loading the ${what} model… ${mb(loaded)}${total ? ` of ${mb(total)}` : ""}`;
}

/** One audio input for the page: live transcription and practice take turns using it. */
const capture = new AudioCapture();

/* ---------------- live ---------------- */

const listenBtn = $<HTMLButtonElement>("listen");
const stopBtn = $<HTMLButtonElement>("stop");
const exampleBtns = [...document.querySelectorAll<HTMLButtonElement>("button.example")];
const liveStatus = $<HTMLParagraphElement>("live-status");
const liveProgress = $<HTMLProgressElement>("live-progress");
const liveStats = $<HTMLParagraphElement>("live-stats");
const liveLegend = $<HTMLParagraphElement>("live-legend");
const level = $<HTMLDivElement>("level");
const liveRoll = new PianoRoll($<HTMLCanvasElement>("live-roll"));
const keyboard = new Keyboard($<HTMLCanvasElement>("keyboard"));

const WINDOW_S = 8; // seconds of history shown while live

/* mic sensitivity and level meter */
const gainInput = $<HTMLInputElement>("gain");
const gainValue = $<HTMLOutputElement>("gain-value");
const GAIN_KEY = "piano-listener.micGainDb";
/** meter position (%) of a peak level; sqrt keeps quiet signals visible */
const meterPos = (peak: number) => Math.min(100, Math.sqrt(peak) * 100);
// The gate measures peak-to-peak; for a signal symmetric around 0 that is twice the peak.
$<HTMLDivElement>("gate-tick").style.left = `${meterPos(AMT_GATE_THRESHOLD / 2)}%`;
let clipUntil = 0;
function setGain(db: number) {
  gainInput.value = String(db);
  gainValue.textContent = `+${db} dB`;
  capture.setMicGainDb(db);
}
gainInput.oninput = () => {
  setGain(Number(gainInput.value));
  try {
    localStorage.setItem(GAIN_KEY, gainInput.value);
  } catch {
    /* storage unavailable: the setting just isn't remembered */
  }
};
let groundTruth: RollNote[] = [];
let mode: "idle" | "mic" | "clip" = "idle";
let lastUpdate: { gated: boolean; backlog: number; stepMs: number; stepMaxMs: number; processed: number } | null = null;

capture.onLevel = (peak) => {
  level.style.width = `${meterPos(peak)}%`;
  // input is clipped to [-1, 1] before the detectors; flag it for a second so it is noticeable
  if (peak >= 0.99) clipUntil = performance.now() + 1000;
  level.classList.toggle("clip", performance.now() < clipUntil);
};

const HELD = "#2a7de1";
const live = new LiveSession(modelBase, capture, {
  onLoading(loaded, total) {
    showLoading(liveProgress, liveStatus, "realtime", loaded, total);
  },
  onUpdate(u) {
    lastUpdate = u;
  },
  onError(message) {
    liveStatus.textContent = `Error: ${message}`;
    finish();
  },
});

function setBusy(busy: boolean) {
  listenBtn.disabled = busy && mode !== "mic";
  listenBtn.classList.toggle("active", mode === "mic");
  listenBtn.textContent = mode === "mic" ? "■ Stop listening" : "● Listen";
  for (const b of exampleBtns) b.disabled = busy;
  stopBtn.disabled = !busy;
}

async function start(kind: "mic" | "bach" | "chords") {
  practice.stop();
  liveLegend.hidden = true;
  groundTruth = [];
  try {
    if (kind === "mic") {
      mode = "mic";
      setBusy(true);
      liveStatus.textContent = "Starting microphone…";
      await live.startMicrophone();
      liveProgress.hidden = true;
      liveStatus.textContent = "Listening. Play something.";
    } else {
      mode = "clip";
      setBusy(true);
      liveStatus.textContent = "Loading example…";
      const [audio, gt] = await Promise.all([
        fetch(`./examples/${kind}.flac`).then((r) => r.arrayBuffer()),
        fetch(`./examples/${kind}.gt.json`).then((r) => r.json() as Promise<RollNote[]>),
      ]);
      const buffer = await capture.decode(audio);
      const offset = await live.startClip(buffer, () => {
        // let the last hops through: 160 ms model delay + one 32 ms hop + compute backlog
        setTimeout(() => {
          if (mode === "clip") finish();
        }, 600);
      });
      liveProgress.hidden = true;
      groundTruth = gt.map((n) => ({ ...n, start: n.start + offset, end: (n.end ?? n.start) + offset }));
      liveStatus.textContent = "Playing and transcribing…";
    }
    requestAnimationFrame(frame);
  } catch (e) {
    liveStatus.textContent = `Error: ${e instanceof Error ? e.message : e}`;
    finish();
  }
}

function finish() {
  const wasClip = mode === "clip";
  live.stop();
  mode = "idle";
  setBusy(false);
  keyboard.draw(new Map());
  const end = Math.max(1, ...live.notes.map((n) => n.end ?? n.start), ...groundTruth.map((n) => n.end ?? n.start));
  if (wasClip && groundTruth.length) {
    const s = scoreNotes(live.notes, groundTruth);
    const pct = (x: number) => `${(x * 100).toFixed(1)} %`;
    liveStatus.textContent =
      `Done. Note starts (±50 ms): F1 ${pct(s.onset.f1)} — ${s.onset.matched} of ${s.reference} found, ` +
      `${s.estimated - s.onset.matched} extra. ` +
      `Starts and ends (end within 50 ms or 20 % of the note): F1 ${pct(s.onsetOffset.f1)}.`;
    liveLegend.hidden = false;
  } else if (live.notes.length) {
    liveStatus.textContent = `Stopped. ${live.notes.length} notes.`;
  }
  sizeLive();
  liveRoll.draw({ t0: 0, t1: end }, live.notes, groundTruth);
}

function frame() {
  if (mode === "idle") return;
  const now = live.now();
  sizeLive();
  liveRoll.draw({ t0: now - WINDOW_S, t1: now + 0.25, now }, live.notes, groundTruth);
  keyboard.draw(new Map([...live.held].map((p) => [p, HELD])));
  if (lastUpdate) {
    const u = lastUpdate;
    // reported delay = model delay (5 hops = 160 ms) + time to fill a hop (0-32 ms) + compute
    liveStats.textContent =
      `Delay ≈ 160 ms model + ≤ 32 ms hop + ${u.stepMs.toFixed(1)} ms compute (max ${u.stepMaxMs.toFixed(1)})` +
      (u.backlog > 0.1 ? ` · falling behind by ${u.backlog.toFixed(1)} s` : "") +
      (u.gated
        ? mode === "mic"
          ? " · input below the listening threshold (tick on the meter): raise the mic sensitivity"
          : " · input too quiet: paused (silence gate)"
        : "") +
      ` · ${live.notes.length} notes`;
  }
  requestAnimationFrame(frame);
}

function sizeLive() {
  const w = liveRoll.canvas.parentElement!.clientWidth;
  liveRoll.fit(w, 352);
  keyboard.fit(w, 70);
}

{
  let saved = 0;
  try {
    saved = Number(localStorage.getItem(GAIN_KEY) ?? 0);
  } catch {
    /* storage unavailable */
  }
  setGain(Number.isFinite(saved) ? Math.max(0, Math.min(40, Math.round(saved))) : 0);
}
listenBtn.onclick = () => (mode === "mic" ? finish() : start("mic"));
stopBtn.onclick = () => finish();
for (const b of exampleBtns) b.onclick = () => start(b.dataset.example as "bach" | "chords");
sizeLive();
keyboard.draw(new Map());

/* ---------------- practice ---------------- */

const songSelect = $<HTMLSelectElement>("practice-song");
const handsSelect = $<HTMLSelectElement>("practice-hands");
const detectorSelect = $<HTMLSelectElement>("practice-detector");
const practiceBtn = $<HTMLButtonElement>("practice-start");
for (const s of SONGS) songSelect.add(new Option(s.title, s.id));
for (const [kind, label] of Object.entries(WAIT_DETECTORS)) detectorSelect.add(new Option(label, kind));
const practice = new PracticeController(
  {
    status: $("practice-status"),
    progress: $<HTMLProgressElement>("practice-progress"),
    last: $("practice-last"),
    keyboard: $<HTMLCanvasElement>("practice-keyboard"),
  },
  capture,
  modelBase,
);
const practiceSettings = [songSelect, handsSelect, detectorSelect];
function setPracticing(on: boolean) {
  practiceBtn.textContent = on ? "■ Stop" : "● Start";
  practiceBtn.classList.toggle("active", on);
  for (const el of practiceSettings) el.disabled = on;
}
practice.onStopped = () => setPracticing(false);
practiceBtn.onclick = async () => {
  if (practice.running) return practice.stop();
  if (mode !== "idle") finish();
  setPracticing(true);
  try {
    await practice.start(songSelect.value, [...handsSelect.value] as Hand[], detectorSelect.value as WaitDetectorKind);
  } catch (e) {
    $("practice-status").textContent = `Error: ${e instanceof Error ? e.message : e}`;
    setPracticing(false);
  }
};
addEventListener("resize", () => practice.fit());

/* ---------------- file (offline) ---------------- */

const fileInput = $<HTMLInputElement>("file");
const fileStatus = $<HTMLParagraphElement>("file-status");
const fileProgress = $<HTMLProgressElement>("file-progress");
const dlMidi = $<HTMLAnchorElement>("download-midi");
const dlJson = $<HTMLAnchorElement>("download-json");
const fileRoll = new PianoRoll($<HTMLCanvasElement>("file-roll"));
let offline: Worker | null = null;

function offlineWorker(): Worker {
  if (offline) return offline;
  offline = new Worker(new URL("./offline-worker.ts", import.meta.url), { type: "module" });
  offline.onmessage = (e: MessageEvent<FromOffline>) => {
    const m = e.data;
    if (m.type === "loading") {
      showLoading(fileProgress, fileStatus, "offline", m.loaded, m.total);
    } else if (m.type === "progress") {
      fileProgress.hidden = false;
      fileProgress.max = m.total;
      fileProgress.value = m.done;
      fileStatus.textContent = `Transcribing… ${m.done} of ${m.total} segments`;
    } else if (m.type === "error") {
      fileStatus.textContent = `Error: ${m.message}`;
      fileProgress.hidden = true;
      fileInput.disabled = false;
    } else showOffline(m.transcription, m.midi, m.seconds);
  };
  return offline;
}

function showOffline(t: Transcription, midi: Uint8Array<ArrayBuffer>, seconds: number) {
  fileProgress.hidden = true;
  fileInput.disabled = false;
  const dur = Math.max(1, ...t.notes.map((n) => n.end), ...t.pedals.map((p) => p.end));
  fileStatus.textContent = `${t.notes.length} notes, ${t.pedals.length} pedal events, transcribed in ${seconds.toFixed(1)} s.`;
  for (const [a, blob] of [
    [dlMidi, new Blob([midi], { type: "audio/midi" })],
    [dlJson, new Blob([JSON.stringify(t, null, 1)], { type: "application/json" })],
  ] as const) {
    if (a.href) URL.revokeObjectURL(a.href);
    a.href = URL.createObjectURL(blob);
    a.hidden = false;
  }
  fileRoll.fit(Math.max(fileRoll.canvas.parentElement!.clientWidth, dur * 60), 352); // 60 px/s, scrollable
  fileRoll.draw({ t0: 0, t1: dur }, t.notes, [], t.pedals.filter((p) => p.controller === 64));
}

fileInput.onchange = async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  fileInput.disabled = true;
  dlMidi.hidden = dlJson.hidden = true;
  try {
    fileStatus.textContent = "Decoding audio…";
    // decoding through a 44.1 kHz context makes the browser resample to the model's rate
    const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await file.arrayBuffer());
    const channels = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c).slice());
    const w = offlineWorker();
    w.postMessage({ type: "load", modelBase } satisfies ToOffline);
    w.postMessage({ type: "transcribe", channels, sampleRate: buf.sampleRate } satisfies ToOffline, channels.map((c) => c.buffer));
  } catch (e) {
    fileStatus.textContent = `Could not decode audio: ${e instanceof Error ? e.message : e}`;
    fileInput.disabled = false;
  }
};
