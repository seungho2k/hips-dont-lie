// The viewer: the clip plays in a <video> element and render.js shows it only through
// discs at the joints. This file holds the panels (clip and export top left, the rest on the right), the
// playback bar under the picture, clip loading and export. The background is black.
//
// Frame sync: requestVideoFrameCallback reports the presentation time of each frame the browser shows; the
// frame index is that time times the video's frame rate (constant frame rate, first frame at 0), and that
// frame's keypoints are drawn with it. Seeking to frame i asks for the middle of its display interval.
//
// Sizes: the server measures each person's skeleton height in the clip (viewer.py person_heights), and the clip's
// source pixels are scaled so the tracked person is ref_height (400) px tall at zoom 1. Zoom and radius
// therefore mean the same body size in every clip; the radius is in px of that scaled person.
import { DiscRenderer } from './render.js';
import { Panel } from './panel.js';
import { Sound } from './sound.js';
import { BandGraph } from './bandgraph.js';

const W = 1080, H = 1350, CX = W / 2, CY = H / 2;
const NOSE = 0, HIPS = [11, 12];
const video = document.getElementById('video');
const canvas = document.getElementById('view');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', body: JSON.stringify(body ?? {}) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error ?? `HTTP ${r.status}`);
  return j;
}

// ------------------------------------------------------------------ clips and saved panel state
const lib = await getJSON('/api/clips');
// COCO-17 and `hip` (the midpoint of the two hips, added by the server), which stands for both hips
const COCO = lib.joints, J = COCO.length;
const DISC_JOINTS = lib.discs;                         // head, arms, hip, legs
const JKEY = COCO.map((name) => `g_joint_${name}`);
const SEQS = lib.clips;

const DEFAULTS = {
  g_seq: SEQS.includes('tt_best_rally') ? 'tt_best_rally' : SEQS[0],
  g_radius: 40, g_radius2: 120, g_zoom: 2,
  g_switch_frames: {}, g_ramp: 0.8,
  g_track: 'hip', g_person: '', g_solo: false,
  g_sound: true, g_f1: 150, g_w1: 0.5, g_gain: 12, g_gain2: 0,
  ...Object.fromEntries(DISC_JOINTS.map((j) => [JKEY[j], !['left_hip', 'right_hip'].includes(COCO[j])])),
};
const RANGES = {
  g_radius: [20, 160], g_radius2: [20, 160], g_ramp: [0, 3], g_zoom: [0.5, 6],
  g_f1: [20, 20000], g_w1: [0.05, 6],
  g_gain: [-24, 40], g_gain2: [-24, 24],
};
const S = { ...DEFAULTS };
{
  const saved = await getJSON('/api/state').catch(() => ({}));
  for (const [k, d] of Object.entries(DEFAULTS)) {
    const v = saved[k];
    if (typeof d === 'number' && Number.isFinite(v)) S[k] = clamp(v, ...RANGES[k]);
    else if (typeof d === 'boolean' && typeof v === 'boolean') S[k] = v;
    else if (typeof d === 'string' && typeof v === 'string') S[k] = v;
    else if (d && typeof d === 'object' && !Array.isArray(d) && v && typeof v === 'object') {
      S[k] = Object.fromEntries(Object.entries(v).filter(([, x]) => Number.isFinite(x)));   // per clip
    }
  }
  if (!SEQS.includes(S.g_seq)) S.g_seq = DEFAULTS.g_seq;
  if (!trackOptions().includes(S.g_track)) S.g_track = trackOptions()[0];
}

/** What can be tracked: the joints that have a disc, or `fixed`. */
function trackOptions() {
  return [...DISC_JOINTS.filter((j) => S[JKEY[j]]).map((j) => COCO[j]), 'fixed'];
}

/** Smoothstep: x in [0, 1] -> 0 … 1, no overshoot. As in viewer.py ease. */
const ease = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

/** The clip's switch frame (default: 2/3 of the clip). */
const switchFrame = (c) => (Number.isFinite(S.g_switch_frames[c.seq]) ? S.g_switch_frames[c.seq] : Math.round(c.n * 2 / 3));

/** The one change of the piece: 0 before the clip's switch frame, 1 after, eased (smoothstep) over g_ramp
 *  seconds (0: a cut). The radius goes g_radius -> g_radius2 and the sound band opens to the whole range with it.
 *  As in viewer.py switch_weight. */
function switchWeight(t, c = clip) {
  const ts = switchFrame(c) / c.fps;
  if (S.g_ramp <= 0) return t >= ts ? 1 : 0;
  return ease((t - ts) / S.g_ramp);
}

let saveTimer = 0;
function save() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => fetch('/api/state', { method: 'POST', body: JSON.stringify(S) }).catch(() => {}), 300);
}
window.addEventListener('pagehide', () => navigator.sendBeacon('/api/state', JSON.stringify(S)));

function set(key, value, after) {
  S[key] = value;
  save();
  after?.();
  redraw();
}

// ------------------------------------------------------------------ panel
const left = new Panel(document.getElementById('left'));      // top left: the clip, export, adding clips
const panel = new Panel(document.getElementById('panel'));    // right: how it looks and sounds
const ui = {};
{
  const f = left.folder('Clip');
  ui.seq = f.select('sequence', {
    options: SEQS, value: S.g_seq,
    hint: 'Clips in .cache/videos (scripts/prepare_video.py).',
    onChange: (v) => set('g_seq', v, loadClip),
  });
  ui.status = f.text();
  ui.source = f.link();
  ui.sourceAt = f.link();
  ui.sourceAt.text = '↗ the original at this frame';
}
{
  const f = panel.folder('Discs');
  const slider = (key, label, step, hint) => f.slider(label, {
    min: RANGES[key][0], max: RANGES[key][1], step, value: S[key], hint, onChange: (v) => set(key, v),
  });
  const unit = 'In px of the tracked person scaled to 400 px tall, so the same in every clip.';
  ui.radius = slider('g_radius', 'radius', 1, `Disc radius until the switch. ${unit}`);
  ui.radius2 = slider('g_radius2', 'radius after', 1, `Disc radius after the switch. ${unit}`);
  ui.zoom = slider('g_zoom', 'zoom', 0.05, 'At zoom 1 the tracked person is about 400 px tall, in every clip.');
}
{
  const f = panel.folder('Switch');                    // the piece's one change: radius up, sound band opens
  ui.switchFrame = f.slider('frame', {
    min: 0, max: 1, step: 1, value: 0,
    hint: 'The frame of this clip where the change starts (each clip keeps its own).',
    onChange: (v) => setSwitchFrame(v),
  });
  f.button('switch here (the frame on screen)', { onClick: () => setSwitchFrame(cur) });
  ui.ramp = f.slider('transition s', {
    min: 0, max: 3, step: 0.05, value: S.g_ramp, hint: 'How long the change takes (a smooth ease); 0 = a cut.',
    onChange: (v) => set('g_ramp', v, timelineChanged),
  });
  ui.switchNote = f.text('lines');
}
{
  // which joints get a disc (for every person of the clip): a left / right pair per row, top to bottom of the
  // body (the person's own left and right); the nose and the hip midpoint across both columns
  const f = panel.folder('Joints & tracking');
  const rows = [];
  for (const j of DISC_JOINTS) {
    const name = COCO[j];
    if (name.startsWith('right_') && DISC_JOINTS.some((k) => COCO[k] === `left_${name.slice(6)}`)) continue;
    const pair = name.startsWith('left_') ? COCO.indexOf(`right_${name.slice(5)}`) : -1;
    const cell = (k, label) => ({ label, value: S[JKEY[k]], onChange: (v) => set(JKEY[k], v, syncTrack),
                                  hint: k === NOSE ? 'The head disc.' : undefined });
    rows.push(pair >= 0 ? [cell(j, name.replace('_', ' ')), cell(pair, COCO[pair].replace('_', ' '))]
                        : [cell(j, name === 'hip' ? 'hip (midpoint of the two)' : name)]);
  }
  f.checkGrid(rows);
  ui.track = f.select('track', {
    options: trackOptions(), value: S.g_track,
    hint: 'This point stays at the canvas centre. Only joints with a disc are listed (hip: the midpoint of the '
        + "two hips); fixed: the clip's mean hip position.",
    onChange: (v) => set('g_track', v, rebuild),
  });
  ui.person = f.select('person', {
    options: [], value: '',
    hint: 'Clips with more than one person: whose joint is tracked (and whose height sets the scale).',
    onChange: (v) => set('g_person', v, () => { rebuild(); showSize(); }),
  });
  ui.person.visible = false;
  ui.solo = f.checkbox('only this person', {
    value: S.g_solo, hint: 'Discs only for the tracked person (also in the export).',
    onChange: (v) => set('g_solo', v),
  });
  ui.solo.visible = false;
}
{
  const f = panel.folder('Sound');                     // the clip's sound through one frequency band (web/sound.js)
  ui.sound = f.checkbox('sound', { value: S.g_sound, hint: 'Also in the export.',
                                   onChange: (v) => set('g_sound', v, soundChanged) });
  const wrap = document.createElement('div');
  wrap.className = 'row wide';
  f.body.append(wrap);
  ui.graph = new BandGraph(wrap, {
    get: () => ({ params: soundParams(), w: clip ? switchWeight(clamp(cur, 0, clip.n - 1) / clip.fps) : 0, sound }),
    onChange: ({ f: fv, w }) => {
      S.g_f1 = fv;
      S.g_w1 = w;
      save();
      soundChanged();
    },
  });
  ui.f1 = f.slider('band Hz', { min: 20, max: 20000, log: true, value: S.g_f1, hint: 'Centre of the band.',
                                onChange: (v) => set('g_f1', v, soundChanged) });
  ui.w1 = f.slider('band width', { min: 0.05, max: 6, step: 0.05, value: S.g_w1, hint: 'Width of the band in octaves.',
                                   onChange: (v) => set('g_w1', v, soundChanged) });
  ui.gain = f.slider('gain dB', { min: -24, max: 40, step: 0.5, value: S.g_gain,
                                  hint: 'Before the switch (a narrow band is quiet).',
                                  onChange: (v) => set('g_gain', v, soundChanged) });
  ui.gain2 = f.slider('gain after dB', { min: -24, max: 24, step: 0.5, value: S.g_gain2,
                                         hint: 'After the switch (the whole range); it moves on the same curve. '
                                             + 'The export is scaled down only if it would clip.',
                                         onChange: (v) => set('g_gain2', v, soundChanged) });
  ui.soundNote = f.text();
}
{
  const f = left.folder('Export');
  ui.export = f.button('Export MP4 (1080x1350)', {
    kind: 'go', hint: 'The whole clip with the panel as it is now, rendered by the server (the page stays usable); '
        + 'written to outputs/.',
    onClick: () => exportClip(),
  });
  f.button('open the outputs folder', {
    hint: 'Where the exports are saved (outputs/), in Finder.',
    onClick: () => postJSON('/api/open/outputs').catch((e) => status(`cannot open the folder: ${e.message}`)),
  });
}
{
  const f = left.folder('Add clip');                  // a section of a YouTube video -> a new clip (fetch_youtube.py)
  ui.addUrl = f.input('YouTube link', {
    placeholder: 'https://www.youtube.com/watch?v=…',
    hint: 'Any YouTube link (a t= in it fills the start). Other sites yt-dlp knows work too.',
    onChange: (v) => { const t = timeInLink(v); if (t != null && !ui.addStart.value) ui.addStart.value = fmtTime(t); },
  });
  ui.addStart = f.input('start', { placeholder: '5:17.6', hint: 'Time in the video: seconds, m:ss or h:mm:ss.' });
  ui.addEnd = f.input('end', { placeholder: '5:58.7', hint: 'Time in the video: seconds, m:ss or h:mm:ss.' });
  ui.addName = f.input('name', { placeholder: 'pistol_final', hint: 'The clip name: letters, digits, - and _.' });
  ui.addPeople = f.select('people', {
    options: ['1', '2'], value: '1',
    hint: 'How many people to follow: the largest one, or the two largest (named left to right).',
  });
  ui.addNames = f.input('names', { placeholder: 'optional: left,right', hint: 'Names of the people, left to right.' });
  ui.addReplace = f.checkbox('replace', { value: false, hint: 'Redo a clip that has this name already.' });
  f.button('Add: download + poses', {
    kind: 'go',
    hint: 'Downloads only this section (with its sound), then finds the poses (~0.5 s per frame). Jobs run one '
        + 'after another on the server; the page stays usable.',
    onClick: () => addClip(),
  });
  ui.jobs = f.text('lines');
}
const status = (t) => { ui.status.text = t; };

// the playback bar under the picture (it loops; Space plays / pauses, F is fullscreen)
const bar = {
  play: document.getElementById('play'), seek: document.getElementById('seek'),
  tick: document.getElementById('tick'), count: document.getElementById('count'),
};
let wantPlay = true;                                   // playing, or will be once the clip is loaded
bar.play.addEventListener('click', () => setPlaying(video.paused));
bar.seek.addEventListener('input', () => seekUser(Number(bar.seek.value)));
document.getElementById('full').addEventListener('click', () => toggleFullscreen());
for (const b of [bar.play, document.getElementById('full')]) b.addEventListener('focus', () => b.blur());  // Space stays play

function showFrame(i) {
  if (performance.now() - lastUserSeek > 300) bar.seek.value = i;
  bar.count.textContent = clip ? `${i} / ${clip.n - 1}` : '';
}

function showTick() {
  bar.tick.hidden = !clip;
  if (clip) bar.tick.style.left = `calc(${switchFrame(clip) / Math.max(clip.n - 1, 1)} * (100% - 14px) + 7px)`;
}

/** After a joint is ticked or unticked: list what can be tracked now; an unticked tracked joint hands
 *  tracking to the first choice left. */
function syncTrack() {
  const opts = trackOptions();
  ui.track.setOptions(opts);
  if (opts.includes(S.g_track)) return;
  S.g_track = opts[0];
  ui.track.value = S.g_track;
  save();
  rebuild();
}

// ------------------------------------------------------------------ drawing
let renderer;
try {
  renderer = new DiscRenderer(canvas);
} catch (e) {
  status(`${e.message}: this page needs WebGL2 (a current Chrome, Safari or Firefox)`);
  throw e;
}
if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) {
  status('this browser lacks requestVideoFrameCallback: use a current Chrome, Safari or Firefox');
}

let clip = null;          // the loaded clip: keypoints, anchor, frame counts
let cur = 0;              // the frame shown
const t0 = 0;             // presentation time of frame 0
const discs = new Float32Array(DiscRenderer.maxDiscs * 3);

const frameOf = (t) => Math.round((t - t0) * clip.vfps);
const timeOf = (i) => t0 + (i + 0.5) / clip.vfps;

/** Canvas px per source px at zoom 1: the tracked person's skeleton becomes ref_height px tall. */
const scaleOf = (c) => c.refHeight / c.heights[Math.max(c.persons.indexOf(S.g_person), 0)];

function showSize() {
  if (!clip) return;
  const h = clip.heights[Math.max(clip.persons.indexOf(S.g_person), 0)];
  status(`${clip.label}: ${clip.n} frames (${(clip.n / clip.fps).toFixed(1)} s); `
         + `skeleton ${Math.round(h)} px → ×${scaleOf(clip).toFixed(2)}`);
}

/** Draw frame `cur` from the uploaded video frame: every ticked joint of every person in view is a disc. */
function draw() {
  const c = clip;
  if (!c?.anchor) {
    renderer.render({ discs, n: 0, zoom: 1, offset: [0, 0] });
    return;
  }
  const i = clamp(cur, 0, c.nk - 1);
  const k = scaleOf(c), z = S.g_zoom * k, ax = c.anchor[2 * i], ay = c.anchor[2 * i + 1];
  let m = 0;
  const solo = S.g_solo ? Math.max(c.persons.indexOf(S.g_person), 0) : -1;
  const radius = S.g_radius + (S.g_radius2 - S.g_radius) * switchWeight(i / c.fps, c);
  for (let p = 0; p < c.P; p++) {
    if (solo >= 0 && p !== solo) continue;            // "only this person": the others get no discs
    for (const j of DISC_JOINTS) {
      const o = ((i * c.P + p) * J + j) * 2, x = c.kp[o], y = c.kp[o + 1];
      if (!S[JKEY[j]] || !Number.isFinite(x) || !Number.isFinite(y) || m >= DiscRenderer.maxDiscs) continue;
      discs[3 * m] = CX + z * (x - ax);                 // cut at the joint and pasted there
      discs[3 * m + 1] = CY + z * (y - ay);
      discs[3 * m + 2] = Math.max(radius * S.g_zoom, 0.5);
      m++;
    }
  }
  renderer.render({ discs, n: m, zoom: z, offset: [CX - z * ax, CY - z * ay] });
}

let redrawQueued = false;
function redraw() {
  if (redrawQueued) return;
  redrawQueued = true;
  requestAnimationFrame(() => { redrawQueued = false; draw(); });
}

// ------------------------------------------------------------------ tracking anchor
/** (n, 2) rows with NaN held from the nearest known row (ties: the later one); all unknown: zeros. */
function fillNaN(a, n) {
  const known = (i) => Number.isFinite(a[2 * i]) && Number.isFinite(a[2 * i + 1]);
  const prev = new Int32Array(n), next = new Int32Array(n);
  for (let i = 0, last = -1; i < n; i++) { if (known(i)) last = i; prev[i] = last; }
  for (let i = n - 1, last = -1; i >= 0; i--) { if (known(i)) last = i; next[i] = last; }
  const out = new Float64Array(2 * n);
  if (n === 0 || prev[n - 1] < 0) return out;
  for (let i = 0; i < n; i++) {
    const p = prev[i], q = next[i];
    const k = p < 0 ? q : q < 0 ? p : (i - p < q - i ? p : q);
    out[2 * i] = a[2 * k];
    out[2 * i + 1] = a[2 * k + 1];
  }
  return out;
}

/** The point kept at the canvas centre in every frame: hips midpoint, a joint, or the clip's mean hips. */
function rebuild() {
  const c = clip;
  if (!c) return;
  const { kp, P, nk } = c;
  const who = [Math.max(c.persons.indexOf(S.g_person), 0)];      // always one person
  const mean = (joints) => {               // mean over the chosen people and joints, gaps filled
    const out = new Float64Array(2 * nk);
    for (let i = 0; i < nk; i++) {
      let sx = 0, sy = 0, m = 0;
      for (const p of who) {
        for (const j of joints) {
          const o = ((i * P + p) * J + j) * 2;
          if (Number.isFinite(kp[o]) && Number.isFinite(kp[o + 1])) { sx += kp[o]; sy += kp[o + 1]; m++; }
        }
      }
      out[2 * i] = m ? sx / m : NaN;
      out[2 * i + 1] = m ? sy / m : NaN;
    }
    return fillNaN(out, nk);
  };
  const hips = mean(HIPS);
  let anchor = hips;
  if (S.g_track === 'fixed') {
    let mx = 0, my = 0;
    for (let i = 0; i < nk; i++) { mx += hips[2 * i]; my += hips[2 * i + 1]; }
    anchor = new Float64Array(2 * nk);
    for (let i = 0; i < nk; i++) { anchor[2 * i] = mx / nk; anchor[2 * i + 1] = my / nk; }
  } else if (COCO.includes(S.g_track)) {
    anchor = mean([COCO.indexOf(S.g_track)]);
  }
  c.anchor = anchor;
}

// ------------------------------------------------------------------ clip loading
let loadToken = 0, loading = false;
async function loadClip() {
  const token = ++loadToken;
  loading = true;                                      // the video is paused meanwhile; "playing" stays as it is
  try {
    await openClip(token);
  } finally {
    if (token === loadToken) loading = false;
  }
}

async function openClip(token) {
  const seq = S.g_seq, label = seq;
  const q = `seq=${encodeURIComponent(seq)}`;
  status(`loading ${label} …`);
  clip = null;
  video.pause();
  const r = await fetch(`/api/clip?${q}`);
  const meta = await r.json();
  if (token !== loadToken) return;
  if (!r.ok) {
    status(`cannot load ${label}: ${meta.error}`);
    return;
  }
  const qv = `${q}&v=${meta.ver}`;                    // the clip's version: the browser may keep what it fetched
  const kp = new Float32Array(await (await fetch(`/api/keypoints?${qv}`)).arrayBuffer());
  if (token !== loadToken) return;
  const P = meta.persons.length, nk = kp.length / (P * J * 2);
  const c = {
    seq, label, kp, P, nk, persons: meta.persons, info: meta.info, hasAudio: meta.has_audio,
    heights: meta.heights, refHeight: meta.ref_height,
    fps: meta.fps, vfps: meta.video_fps > 0 ? meta.video_fps : meta.fps,
    n: meta.frames > 0 ? Math.min(nk, meta.frames) : nk,     // keypoints can run a frame past the video
  };
  c.step = Math.max(1, Math.round(c.fps / 30));        // export: 50 fps -> every 2nd frame at 25 fps
  c.rate = c.fps / c.step;

  ui.person.visible = ui.solo.visible = P > 1;        // tracking always follows one person
  ui.person.setOptions(c.persons);
  if (!c.persons.includes(S.g_person)) { S.g_person = c.persons[0]; save(); }
  ui.person.value = S.g_person;
  video.muted = true;
  video.loop = true;
  renderer.srcSize = meta.size;                        // keypoints are in the original's px (a light copy is smaller)
  video.src = `/video?${qv}`;
  const ok = await new Promise((resolve) => {
    const done = (v) => () => {
      video.removeEventListener('loadeddata', yes);
      video.removeEventListener('error', no);
      resolve(v);
    };
    const yes = done(true), no = done(false);
    video.addEventListener('loadeddata', yes);
    video.addEventListener('error', no);
  });
  if (token !== loadToken) return;
  if (!ok) {
    status(`the browser cannot play this video (${video.error?.message || 'error'})`);
    return;
  }
  ui.soundNote.text = c.hasAudio ? 'loading the sound …' : 'this clip has no sound';
  await sound.load(c.hasAudio ? `/audio?${qv}` : null).then((ok) => {
    if (token === loadToken) ui.soundNote.text = !c.hasAudio ? 'this clip has no sound' : ok ? '' : 'the sound did not load';
  }).catch((e) => { ui.soundNote.text = `the sound did not load (${e.message})`; });
  if (token !== loadToken) return;
  clip = c;
  rebuild();
  ui.switchFrame.setRange(0, c.n - 1);
  ui.switchFrame.value = switchFrame(c);
  showSwitch();
  soundChanged();
  bar.seek.max = c.n - 1;
  bar.count.title = `${c.vfps.toFixed(2)} fps`;
  showSize();
  showSource(c);
  cur = Math.min(cur, c.n - 1);
  await seekTo(cur);
  if (token !== loadToken) return;
  show(cur);
  if (wantPlay) setPlaying(true);
}

// ------------------------------------------------------------------ playback
let lastUserSeek = -1e9;

/** The frame the video shows after a seek (seeks aim at the middle of a frame's display interval). */
const frameOfClock = () => clamp(Math.floor((video.currentTime - t0) * clip.vfps + 1e-6), 0, clip.n - 1);

/** Upload the frame the video shows now as frame i and draw it. */
function show(i) {
  if (i >= clip.n) {                                  // the keypoints end before the video does
    if (!video.paused) {
      if (video.loop) video.currentTime = timeOf(0);
      else video.pause();
    }
    return;
  }
  renderer.upload(video);
  cur = Math.max(i, 0);
  draw();
  showFrame(cur);
}

// Every frame the browser presents while playing. During a seek (Chrome) the callback can come before the
// new frame reaches WebGL, so seeks are drawn at `seeked` instead.
function onFrame(now, md) {
  video.requestVideoFrameCallback(onFrame);
  if (clip && !video.seeking) {
    show(frameOf(md.mediaTime));
    syncSound(md.mediaTime);
  }
}
if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onFrame);
video.addEventListener('seeked', () => { if (clip) show(frameOfClock()); });

function setPlaying(on) {
  wantPlay = on;
  showPlaying();
  if (!on) { video.pause(); return; }
  if (!clip) return;
  if (video.ended || cur >= clip.n - 1) video.currentTime = timeOf(0);
  video.play().catch((e) => {
    wantPlay = false;
    showPlaying();
    status(`playback did not start (${e.name}): press ▶`);
  });
}
const showPlaying = () => { bar.play.textContent = wantPlay ? '❚❚' : '▶'; };
video.addEventListener('play', () => { wantPlay = true; showPlaying(); });
video.addEventListener('pause', () => { if (!loading) { wantPlay = false; showPlaying(); } sound.stop(); });
video.addEventListener('seeking', () => sound.stop());

// ------------------------------------------------------------------ sound and the switch
const sound = new Sound();
const soundParams = () => ({ on: S.g_sound, f: S.g_f1, w: S.g_w1, gain: S.g_gain, gain2: S.g_gain2 });

function timeline() {
  const c = clip;
  return { weight: (t) => switchWeight(t, c), ts: switchFrame(c) / c.fps, dur: S.g_ramp };
}

/** After a sound setting changed: sliders follow, the automation is laid out again. */
function soundChanged() {
  ui.f1.value = S.g_f1;
  ui.w1.value = S.g_w1;
  if (clip) sound.set(soundParams(), timeline(), clamp(cur, 0, clip.n - 1) / clip.fps);
}

function setSwitchFrame(f) {
  if (!clip) return;
  S.g_switch_frames = { ...S.g_switch_frames, [clip.seq]: clamp(Math.round(f), 0, clip.n - 1) };
  ui.switchFrame.value = S.g_switch_frames[clip.seq];
  showTick();
  save();
  timelineChanged();
  redraw();
}

/** Keep the sound with the video: (re)start it when it is off by more than 60 ms (a seek, a loop, a stall). */
function syncSound(t) {
  if (!clip || video.paused || !clip.hasAudio) return;
  if (sound.suspended) { ui.soundNote.text = 'click the page to hear the sound'; return; }
  if (ui.soundNote.text.startsWith('click')) ui.soundNote.text = '';
  const at = sound.position();
  if (at == null || Math.abs(at - t) > 0.06) sound.start(t);
}

function showSwitch() {
  showTick();
  if (!clip) return;
  const total = clip.n / clip.fps, f = switchFrame(clip), ts = f / clip.fps;
  ui.switchNote.text = `frame ${f} = ${ts.toFixed(2)} s of ${total.toFixed(1)} s; `
                     + `done by ${(ts + S.g_ramp).toFixed(2)} s`;
}

function timelineChanged() {
  showSwitch();
  if (clip) sound.set(soundParams(), timeline(), clamp(cur, 0, clip.n - 1) / clip.fps);
}

function seekUser(i) {
  if (!clip) return;
  lastUserSeek = performance.now();
  video.currentTime = timeOf(clamp(i, 0, clip.n - 1));
}

// Space plays / pauses, F toggles fullscreen; not while typing a number (a focused dropdown would otherwise
// jump to an entry starting with F, or open on Space)
window.addEventListener('keydown', (e) => {
  if ((e.code !== 'Space' && e.code !== 'KeyF') || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  const a = document.activeElement;
  const typing = a && (a.tagName === 'TEXTAREA'
                       || (a.tagName === 'INPUT' && !['checkbox', 'range', 'color'].includes(a.type)));
  if (typing) return;
  e.preventDefault();
  if (e.code === 'KeyF') toggleFullscreen();
  else setPlaying(video.paused);
}, true);

// ------------------------------------------------------------------ fullscreen
const frameEl = document.getElementById('frame');      // the canvas, with the video playing under it
const fullscreenElement = () => document.fullscreenElement ?? document.webkitFullscreenElement ?? null;

function toggleFullscreen() {
  if (fullscreenElement()) {
    (document.exitFullscreen ?? document.webkitExitFullscreen)?.call(document);
    return;
  }
  const request = frameEl.requestFullscreen ?? frameEl.webkitRequestFullscreen;
  if (!request) { status('this browser has no fullscreen for a page element'); return; }
  request.call(frameEl)?.catch?.((e) => status(`fullscreen refused: ${e.message}`));
}

let idleTimer = 0;
canvas.addEventListener('dblclick', () => toggleFullscreen());
const awake = () => {                                  // the cursor hides after a moment still in fullscreen
  frameEl.classList.remove('idle');
  clearTimeout(idleTimer);
  if (fullscreenElement()) idleTimer = setTimeout(() => frameEl.classList.add('idle'), 1500);
};
frameEl.addEventListener('mousemove', awake);
for (const ev of ['fullscreenchange', 'webkitfullscreenchange']) document.addEventListener(ev, awake);

/** Seek (paused) to frame i; resolves at `seeked`, when WebGL gets the new frame, with its index. */
function seekTo(i) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => { if (!done) { done = true; resolve(frameOfClock()); } };
    video.addEventListener('seeked', finish, { once: true });
    setTimeout(finish, 5000);
    video.currentTime = timeOf(i);
  });
}

// ------------------------------------------------------------------ export
// The server renders the export from the clip file (the same drawing as here, frame by frame), so it runs at
// its own pace whatever the browser does; the page only starts it and shows the progress.
let exporting = false;
async function exportClip() {
  if (exporting) return;
  if (!clip) { status('wait until the clip is loaded'); return; }
  exporting = true;
  ui.export.disabled = true;
  try {
    const job = await postJSON('/api/export/start', { clip: clip.seq, state: { ...S } });
    for (;;) {
      await sleep(300);
      const st = await getJSON(`/api/export/status?id=${encodeURIComponent(job.id)}`);
      if (st.error) throw new Error(st.error);
      if (st.done) {
        status(`saved outputs/${st.file} (${st.frames} frames in ${st.seconds.toFixed(0)} s)`);
        break;
      }
      status(st.stage === 'sound' ? 'exporting: adding the sound' : `exporting ${st.frames}/${st.total}`);
    }
  } catch (e) {
    status(`export failed: ${e.message}`);
  } finally {
    exporting = false;
    ui.export.disabled = false;
  }
}

// ------------------------------------------------------------------ the original video
/** m:ss.s (h:mm:ss.s past an hour). */
function fmtTime(t) {
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  const ss = sec.toFixed(1).padStart(4, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`;
}

/** The t= of a YouTube link, in seconds (t=317, t=5m17s), or null. */
function timeInLink(url) {
  const m = /[?&#]t=((?:\d+h)?(?:\d+m)?\d+(?:\.\d+)?s?)(?:&|$)/.exec(url);
  if (!m) return null;
  const p = /^(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s?$/.exec(m[1]);
  return p ? 3600 * (+p[1] || 0) + 60 * (+p[2] || 0) + +p[3] : null;
}

/** Time in the original video of clip frame i: the link's offset (the time of the prepared source file's first
 *  frame in the original) plus the frame's place in that file. */
function originalTime(c, i) {
  return (c.info?.link?.offset_s ?? 0) + ((c.info?.start_frame ?? 0) + i) / c.fps;
}

/** A link to the original at time t: YouTube's t= (whole seconds), else a media fragment. */
function originalUrl(c, t) {
  const link = c.info?.link;
  if (!link?.url) return null;
  if (link.video_id && /youtu/.test(link.url)) {
    return `https://www.youtube.com/watch?v=${link.video_id}&t=${Math.floor(t)}s`;
  }
  return `${link.url.split('#')[0]}#t=${t.toFixed(2)}`;
}

function showSource(c) {
  const link = c.info?.link;
  ui.source.href = link?.url ? () => originalUrl(c, originalTime(c, 0)) : null;
  ui.sourceAt.href = link?.url ? () => originalUrl(c, originalTime(c, clamp(cur, 0, c.n - 1))) : null;
  if (!link?.url) return;
  const who = [link.title, link.channel].filter(Boolean).join(' · ') || link.url;
  ui.source.text = `↗ ${who}  ${fmtTime(originalTime(c, 0))}–${fmtTime(originalTime(c, c.n))}`;
  ui.source.title = `${link.url}\n${c.info.credit ?? ''}`;
}

// ------------------------------------------------------------------ adding clips
let pollTimer = 0;
const seenDone = new Set();

async function addClip() {
  try {
    const job = await postJSON('/api/prepare/add', {
      url: ui.addUrl.value.trim(), start: ui.addStart.value, end: ui.addEnd.value, name: ui.addName.value.trim(),
      people: Number(ui.addPeople.value), names: ui.addNames.value, replace: ui.addReplace.value,
    });
    ui.addUrl.value = ui.addStart.value = ui.addEnd.value = ui.addName.value = ui.addNames.value = '';
    ui.addReplace.value = false;
    ui.jobs.text = `added ${job.name}`;
    pollJobs();
  } catch (e) {
    ui.jobs.text = `not added: ${e.message}`;
  }
}

async function pollJobs() {
  clearTimeout(pollTimer);
  let jobs = [];
  try { ({ jobs } = await getJSON('/api/prepare/list')); } catch { /* the server restarted */ }
  const icon = { queued: '…', running: '▶', done: '✓', failed: '✗', cancelled: '–' };
  ui.jobs.text = jobs.slice().reverse().map((j) => {
    const took = j.seconds != null ? ` ${Math.round(j.seconds)} s` : '';
    const what = j.state === 'done' ? 'ready: pick it in Clip > sequence' : j.line;
    return `${icon[j.state] ?? ''} ${j.name} (${fmtTime(j.start)}–${fmtTime(j.end)})${took}\n   ${what || j.state}`;
  }).join('\n');
  const fresh = jobs.filter((j) => j.state === 'done' && !seenDone.has(j.id));
  if (fresh.length) {
    fresh.forEach((j) => seenDone.add(j.id));
    const { clips } = await getJSON('/api/clips');
    SEQS.splice(0, SEQS.length, ...clips);
    ui.seq.setOptions(SEQS);
    if (fresh.some((j) => j.name === S.g_seq)) loadClip();          // a replaced clip that is on screen
  }
  if (jobs.some((j) => j.state === 'queued' || j.state === 'running')) pollTimer = setTimeout(pollJobs, 1500);
}

// for tests and the console
window.viewer = { S, renderer, video, sound, draw, seekTo, get clip() { return clip; }, get cur() { return cur; } };

loadClip();
getJSON('/api/prepare/list').then(({ jobs }) => { jobs.forEach((j) => j.state === 'done' && seenDone.add(j.id)); pollJobs(); })
  .catch(() => {});
