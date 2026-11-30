/** Piano-roll drawing on a canvas: x = time, y = key (A0 bottom .. C8 top). */
export interface RollNote {
  pitch: number;
  start: number;
  /** undefined = still sounding (drawn up to `now`) */
  end?: number;
  velocity?: number;
  /** evaluation result, if ground truth is known */
  match?: boolean;
}

export interface RollView {
  t0: number;
  t1: number;
  /** draw a "now" line and extend open notes to it */
  now?: number;
}

const KEYS = 88;

export class PianoRoll {
  private readonly ctx: CanvasRenderingContext2D;

  constructor(readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    this.ctx = ctx;
  }

  /** Size the backing store to the element's CSS size times devicePixelRatio. */
  fit(cssWidth: number, cssHeight: number) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    // iOS Safari caps canvas area (~16.7 Mpx); stay well under it
    const w = Math.max(1, Math.min(Math.round(cssWidth * dpr), 30000));
    const h = Math.round(cssHeight * dpr);
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
    this.canvas.style.width = `${cssWidth}px`;
    this.canvas.style.height = `${cssHeight}px`;
  }

  draw(view: RollView, notes: RollNote[], groundTruth: RollNote[] = [], pedals: { start: number; end: number }[] = []) {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height, kh = H / KEYS;
    const span = Math.max(1e-6, view.t1 - view.t0);
    const x = (t: number) => ((t - view.t0) / span) * W;
    const y = (p: number) => H - (p - 20) * kh;
    ctx.clearRect(0, 0, W, H);

    // C lines and black-key lanes
    for (let p = 21; p <= 108; p++) {
      const pc = p % 12;
      if ([1, 3, 6, 8, 10].includes(pc)) {
        ctx.fillStyle = "rgba(0,0,0,0.035)";
        ctx.fillRect(0, y(p), W, kh);
      }
      if (pc === 0) {
        ctx.fillStyle = "rgba(0,0,0,0.15)";
        ctx.fillRect(0, y(p) + kh - 1, W, 1);
      }
    }
    ctx.fillStyle = "rgba(120,120,120,0.12)";
    for (const p of pedals) if (p.end > view.t0 && p.start < view.t1) ctx.fillRect(x(p.start), 0, x(p.end) - x(p.start), H);

    const end = (n: RollNote) => n.end ?? view.now ?? n.start;
    ctx.lineWidth = Math.max(1, kh / 4);
    ctx.strokeStyle = "rgba(230,140,0,0.9)";
    for (const n of groundTruth) {
      if (end(n) < view.t0 || n.start > view.t1) continue;
      ctx.strokeRect(x(n.start), y(n.pitch), Math.max(2, x(end(n)) - x(n.start)), kh);
    }
    for (const n of notes) {
      if (end(n) < view.t0 || n.start > view.t1) continue;
      const a = n.velocity === undefined ? 0.85 : 0.35 + 0.65 * (n.velocity / 127);
      ctx.fillStyle =
        n.match === undefined ? `rgba(30,80,200,${a})` : n.match ? `rgba(20,150,60,${a})` : `rgba(210,40,40,${a})`;
      ctx.fillRect(x(n.start), y(n.pitch), Math.max(2, x(end(n)) - x(n.start)), kh);
    }
    if (view.now !== undefined) {
      ctx.fillStyle = "rgba(0,0,0,0.5)";
      ctx.fillRect(x(view.now) - 1, 0, 2, H);
    }
  }
}
