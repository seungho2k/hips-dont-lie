// The clip's sound heard only through one frequency band, played in step with the video; at the switch the band
// opens to the whole audible range on the same eased curve as the disc radius.
//
// Graph: source → two high-passes at the band's low edge and two low-passes at its high edge (Linkwitz–Riley
// slopes) → master gain → output analyser → speakers; the source
// also feeds an input analyser for the band graph. The edges and the gain are automated with curves that follow
// the switch. viewer.py (sound_of) does the same for the export, with the same RBJ filters.

export const FULL = [20, 20000];
const BUTTERWORTH_DB = 20 * Math.log10(Math.SQRT1_2);   // Web Audio's lowpass / highpass Q is in dB

/** (low, high) edges in Hz of the band before the switch, from { f, w } (centre Hz, width in octaves). */
export function bandEdges(p) {
  return [p.f * 2 ** (-p.w / 2), p.f * 2 ** (p.w / 2)];
}

/** The band's edges at switch weight w: each edge moves in log frequency to 20 Hz / 20 kHz. As in viewer.py. */
export function edgesAt(p, w, nyq = 24000) {
  return bandEdges(p).map((a, i) => {
    const v = 2 ** (Math.log2(a) + (Math.log2(FULL[i]) - Math.log2(a)) * w);
    return Math.min(Math.max(v, 10), nyq * 0.95);
  });
}

/** The RBJ low / high-pass (Butterworth) as Web Audio computes it: [b0, b1, b2, a1, a2] over a0. */
function coeffs(kind, f, sr) {
  const w0 = 2 * Math.PI * f / sr, al = Math.sin(w0) / (2 * Math.SQRT1_2), c = Math.cos(w0), a0 = 1 + al;
  const b = kind === 'lowpass' ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : [(1 + c) / 2, -(1 + c), (1 + c) / 2];
  return [b[0] / a0, b[1] / a0, b[2] / a0, -2 * c / a0, (1 - al) / a0];
}

/** Magnitude (linear) of the filter at frequencies `freqs` for edges [lo, hi]. */
export function response([lo, hi], freqs, sr = 48000) {
  const secs = [coeffs('highpass', lo, sr), coeffs('highpass', lo, sr), coeffs('lowpass', hi, sr), coeffs('lowpass', hi, sr)];
  return freqs.map((f) => {
    const w = 2 * Math.PI * f / sr, c1 = Math.cos(w), s1 = Math.sin(w), c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
    let m = 1;                                            // product of the sections' |H(e^jw)|
    for (const [b0, b1, b2, a1, a2] of secs) {
      const nr = b0 + b1 * c1 + b2 * c2, ni = -(b1 * s1 + b2 * s2);
      const dr = 1 + a1 * c1 + a2 * c2, di = -(a1 * s1 + a2 * s2);
      m *= Math.hypot(nr, ni) / Math.hypot(dr, di);
    }
    return m;
  });
}

export class Sound {
  constructor() {
    this.ctx = null;
    this.buf = null;
    this.src = null;
    this.c0 = 0;            // context time at which the source started …
    this.t0 = 0;            // … from this clip time
    this.params = null;     // { on, f, w, gain, gain2 }
    this.timeline = null;   // { weight(t), ts, dur }
    this.average = null;    // the clip's mean spectrum (dB per bin of a 4096 FFT) for the graph
  }

  _graph() {
    if (this.ctx) return;
    const ctx = this.ctx = new AudioContext();
    this.master = new GainNode(ctx);
    this.outAn = new AnalyserNode(ctx, { fftSize: 4096, smoothingTimeConstant: 0.8 });
    this.inAn = new AnalyserNode(ctx, { fftSize: 4096, smoothingTimeConstant: 0.8 });
    this.master.connect(this.outAn).connect(ctx.destination);
    const mk = (type) => new BiquadFilterNode(ctx, { type, Q: BUTTERWORTH_DB });
    this.hp = [mk('highpass'), mk('highpass')];
    this.lp = [mk('lowpass'), mk('lowpass')];
    this.hp[0].connect(this.hp[1]).connect(this.lp[0]).connect(this.lp[1]).connect(this.master);
    for (const ev of ['pointerdown', 'keydown']) window.addEventListener(ev, () => ctx.resume(), true);
  }

  get suspended() { return this.ctx?.state === 'suspended'; }
  get sampleRate() { return this.ctx?.sampleRate ?? 48000; }

  /** Load a clip's sound (null: the clip has none). */
  async load(url) {
    this.stop();
    this.buf = this.average = null;
    if (!url) return false;
    this._graph();
    const r = await fetch(url);
    if (!r.ok) return false;
    this.buf = await this.ctx.decodeAudioData(await r.arrayBuffer());
    this.average = meanSpectrum(this.buf);
    return true;
  }

  /** New parameters and/or timeline; the automation is laid out again from clip time t. */
  set(params, timeline, t) {
    this.params = params;
    if (timeline) this.timeline = timeline;
    if (this.ctx && this.timeline) this._schedule(this.src ? this.position() : t ?? 0);
  }

  /** Play from clip time t (seconds). */
  start(t) {
    this.stop();
    if (!this.buf || !this.ctx || t >= this.buf.duration) return;
    const src = this.src = new AudioBufferSourceNode(this.ctx, { buffer: this.buf });
    src.connect(this.hp[0]);
    src.connect(this.inAn);
    this.c0 = this.ctx.currentTime + 0.01;
    this.t0 = t;
    this._schedule(t);
    src.start(this.c0, t);
  }

  stop() {
    if (!this.src) return;
    try { this.src.stop(); } catch { /* not started */ }
    this.src.disconnect();
    this.src = null;
  }

  /** Clip time the sound is at now (null when not playing). */
  position() {
    return this.src ? this.t0 + (this.ctx.currentTime - this.c0) : null;
  }

  /** Every automated value from clip time t on: its value now and, through the switch, a curve. */
  _schedule(t) {
    const p = this.params, { weight, ts, dur } = this.timeline, nyq = this.sampleRate / 2;
    // context time of clip time tt (playing: from where the source started; paused: now)
    const at = (tt) => (this.src ? Math.max(this.c0 + tt - this.t0, this.ctx.currentTime) : this.ctx.currentTime);
    const value = (w) => ({ edges: edgesAt(p, w, nyq), gain: p.on ? 10 ** ((p.gain + (p.gain2 - p.gain) * w) / 20) : 0 });
    const params = ({ edges: [lo, hi], gain }) => [...this.hp.map((n) => [n.frequency, lo]),
                                                   ...this.lp.map((n) => [n.frequency, hi]), [this.master.gain, gain]];
    const nodes = params(value(0)).map(([prm]) => prm);
    for (const prm of nodes) prm.cancelScheduledValues(0);
    const end = ts + dur;
    const ramping = dur > 0 && t >= ts && t < end;
    if (!ramping) params(value(weight(t))).forEach(([prm, v]) => prm.setValueAtTime(v, at(t)));
    if (t >= end || !this.src) return;
    if (dur <= 0) {                                      // a cut
      params(value(1)).forEach(([prm, v]) => prm.setValueAtTime(v, at(ts)));
      return;
    }
    const a = Math.max(t, ts), n = Math.max(2, Math.ceil((end - a) * 120));   // 120 points a second
    const vals = Array.from({ length: n }, (_, k) => params(value(weight(a + (end - a) * k / (n - 1)))).map((x) => x[1]));
    nodes.forEach((prm, i) => prm.setValueCurveAtTime(Float32Array.from(vals, (row) => row[i]), at(a) + 1e-4, end - a));
  }
}

// ------------------------------------------------------------------ the clip's mean spectrum (for the graph)
function fft(re, im) {                                   // in place, radix 2
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

/** dB per bin (4096-point FFT, Blackman window, like AnalyserNode) averaged over up to 300 windows of the clip. */
function meanSpectrum(buf, N = 4096) {
  const x = buf.getChannelData(0), y = buf.numberOfChannels > 1 ? buf.getChannelData(1) : x;
  const win = Float32Array.from({ length: N }, (_, i) =>
    0.42 - 0.5 * Math.cos(2 * Math.PI * i / N) + 0.08 * Math.cos(4 * Math.PI * i / N));
  const count = Math.min(300, Math.max(1, Math.floor(x.length / N)));
  const acc = new Float64Array(N / 2);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let c = 0; c < count; c++) {
    const s = Math.floor((x.length - N) * (count > 1 ? c / (count - 1) : 0));
    for (let i = 0; i < N; i++) { re[i] = 0.5 * (x[s + i] + y[s + i]) * win[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < N / 2; k++) acc[k] += (re[k] * re[k] + im[k] * im[k]) / (N * N);
  }
  return Float32Array.from(acc, (v) => 10 * Math.log10(v / count + 1e-20));
}
