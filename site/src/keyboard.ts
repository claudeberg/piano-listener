/** 88-key keyboard; `draw(colors)` fills the given MIDI pitches with their colour. */
const BLACK = new Set([1, 3, 6, 8, 10]);

export class Keyboard {
  private readonly ctx: CanvasRenderingContext2D;

  constructor(readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    this.ctx = ctx;
  }

  fit(cssWidth: number, cssHeight: number) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(cssWidth * dpr);
    this.canvas.height = Math.round(cssHeight * dpr);
    this.canvas.style.width = `${cssWidth}px`;
    this.canvas.style.height = `${cssHeight}px`;
  }

  draw(colors: ReadonlyMap<number, string>) {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;
    const whites: number[] = [];
    for (let p = 21; p <= 108; p++) if (!BLACK.has(p % 12)) whites.push(p);
    const ww = W / whites.length;
    ctx.clearRect(0, 0, W, H);
    const xOfWhite = new Map(whites.map((p, i) => [p, i * ww]));
    for (const p of whites) {
      ctx.fillStyle = colors.get(p) ?? "#fff";
      ctx.fillRect(xOfWhite.get(p)!, 0, ww - 1, H);
      ctx.strokeStyle = "#999";
      ctx.strokeRect(xOfWhite.get(p)! + 0.5, 0.5, ww - 1, H - 1);
    }
    for (let p = 22; p <= 108; p++) {
      if (!BLACK.has(p % 12)) continue;
      const x = xOfWhite.get(p - 1)! + ww * 0.65;
      ctx.fillStyle = colors.get(p) ?? "#222";
      ctx.fillRect(x, 0, ww * 0.7, H * 0.62);
    }
  }
}
