// The sound band as a graph: frequency (log, 20 Hz–20 kHz) across, level up.
//
// Grey: the clip's spectrum (live while it plays, else its mean over the clip). Blue box: the band before the
// switch; drag it to move it, an edge to widen or narrow it, or turn the wheel over it. White: the filter's
// response at the frame on screen (it opens to the whole range through the switch). Light blue: what is heard,
// while playing.
import { bandEdges, edgesAt, response, FULL } from './sound.js';

const LO = Math.log2(FULL[0]), HI = Math.log2(FULL[1]);
const TICKS = [50, 100, 200, 500, 1000, 2000, 5000, 10000];
const label = (f) => (f >= 1000 ? `${f / 1000}k` : `${f}`);
const EDGE = 6;                                         // px around an edge that grabs it

export class BandGraph {
  /** get(): { params: { f, w }, w: switch weight at the frame on screen, sound: Sound };
   *  onChange({ f, w }) with the new centre (Hz) and width (octaves). */
  constructor(parent, { get, onChange }) {
    this.get = get;
    this.onChange = onChange;
    const c = this.canvas = document.createElement('canvas');
    c.className = 'bandgraph';
    parent.append(c);
    this.drag = null;
    c.addEventListener('pointerdown', (e) => this._down(e));
    c.addEventListener('pointermove', (e) => this._move(e));
    c.addEventListener('pointerup', (e) => { this.drag = null; c.releasePointerCapture?.(e.pointerId); });
    c.addEventListener('wheel', (e) => this._wheel(e), { passive: false });
    const loop = () => { this.draw(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  _size() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return { W: w, H: h, dpr };
  }

  _x(f, W) { return (Math.log2(f) - LO) / (HI - LO) * W; }
  _f(x, W) { return 2 ** (LO + x / W * (HI - LO)); }

  draw() {
    if (!this.canvas.clientWidth) return;                 // not laid out (yet)
    const { W, H, dpr } = this._size();
    const g = this.canvas.getContext('2d');
    const { params, w, sound } = this.get();
    const top = 14 * dpr, bottom = H - 14 * dpr, h = bottom - top;
    g.fillStyle = '#080808';
    g.fillRect(0, 0, W, H);
    g.font = `${9 * dpr}px -apple-system, sans-serif`;
    g.textAlign = 'center';
    for (const f of TICKS) {                               // grid
      const x = this._x(f, W);
      g.fillStyle = '#1c1c1c';
      g.fillRect(Math.round(x), top, dpr, h);
      g.fillStyle = '#5c5f66';
      g.fillText(label(f), x, H - 3 * dpr);
    }
    const sr = sound?.sampleRate ?? 48000;
    const specY = (db) => top + h * (1 - (Math.min(Math.max(db, -110), -20) + 110) / 90);
    const spectrum = (data, fill, stroke) => {             // dB per bin of a 4096 FFT
      if (!data) return;
      g.beginPath();
      g.moveTo(0, bottom);
      const n = data.length;
      for (let x = 0; x <= W; x += dpr) {
        const k = Math.min(Math.round(this._f(x, W) / (sr / 2) * n), n - 1);
        g.lineTo(x, specY(data[k]));
      }
      if (fill) { g.lineTo(W, bottom); g.closePath(); g.fillStyle = fill; g.fill(); }
      else { g.strokeStyle = stroke; g.lineWidth = 1.2 * dpr; g.stroke(); }
    };
    const playing = sound?.src;
    if (playing) {
      const a = new Float32Array(sound.inAn.frequencyBinCount), b = new Float32Array(sound.outAn.frequencyBinCount);
      sound.inAn.getFloatFrequencyData(a);
      sound.outAn.getFloatFrequencyData(b);
      spectrum(a, '#2a2a2a');
      spectrum(b, null, '#74c0fc');
    } else {
      spectrum(sound?.average, '#242424');
    }
    {                                                      // the band before the switch: a box with edge handles
      const [lo, hi] = bandEdges(params), x0 = this._x(lo, W), x1 = this._x(hi, W);
      g.fillStyle = 'rgba(34, 139, 230, 0.16)';
      g.fillRect(x0, top, x1 - x0, h);
      g.fillStyle = '#228be6';
      g.fillRect(x0 - dpr, top, 2 * dpr, h);
      g.fillRect(x1 - dpr, top, 2 * dpr, h);
      g.fillStyle = '#a5d8ff';
      g.fillText(`${Math.round(params.f)} Hz`, (x0 + x1) / 2, top - 3 * dpr);
    }
    // the filter at the frame on screen
    const xs = [];
    for (let x = 0; x <= W; x += 2 * dpr) xs.push(x);
    const mag = response(edgesAt(params, w, sr / 2), xs.map((x) => this._f(x, W)), sr);
    g.beginPath();
    xs.forEach((x, i) => {
      const db = 20 * Math.log10(mag[i] + 1e-9);
      const y = top + h * Math.min(Math.max(-db / 48, 0), 1);    // 0 dB at the top, -48 dB at the bottom
      if (i) g.lineTo(x, y); else g.moveTo(x, y);
    });
    g.strokeStyle = '#f1f3f5';
    g.lineWidth = 1.5 * dpr;
    g.stroke();
  }

  _pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return (e.clientX - r.left) / r.width;                // 0 … 1 across
  }

  _hit(u) {
    const { params } = this.get();
    const px = EDGE / this.canvas.getBoundingClientRect().width;
    const [lo, hi] = bandEdges(params), x0 = this._x(lo, 1), x1 = this._x(hi, 1);
    if (Math.abs(u - x0) < px) return 'lo';
    if (Math.abs(u - x1) < px) return 'hi';
    return u > x0 && u < x1 ? 'move' : null;
  }

  _down(e) {
    const hit = this._hit(this._pos(e));
    if (!hit) return;
    const { params } = this.get();
    this.drag = { mode: hit, u0: this._pos(e), f: params.f, w: params.w };
    this.canvas.setPointerCapture?.(e.pointerId);
    e.preventDefault();
  }

  _move(e) {
    const u = this._pos(e);
    if (!this.drag) {
      const hit = this._hit(u);
      this.canvas.style.cursor = !hit ? 'default' : hit === 'move' ? 'grab' : 'ew-resize';
      return;
    }
    const d = this.drag, [lo, hi] = bandEdges(d), at = this._f(u, 1);
    let { f, w } = d;
    if (d.mode === 'move') {
      f = clampF(d.f * 2 ** ((u - d.u0) * (HI - LO)));
    } else {
      const [a, b] = d.mode === 'lo' ? [Math.min(at, hi / 2 ** 0.05), hi] : [lo, Math.max(at, lo * 2 ** 0.05)];
      f = clampF(Math.sqrt(a * b));
      w = clampW(Math.log2(b / a));
    }
    this.onChange({ f, w });
  }

  _wheel(e) {
    const hit = this._hit(this._pos(e));
    if (!hit) return;
    e.preventDefault();
    const { params } = this.get();
    this.onChange({ f: params.f, w: clampW(params.w * 2 ** (e.deltaY * 0.002)) });
  }
}

const clampF = (f) => Math.round(Math.min(Math.max(f, FULL[0]), FULL[1]));
const clampW = (w) => Math.round(Math.min(Math.max(w, 0.05), 6) * 100) / 100;
