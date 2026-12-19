"""hips don't lie: sports video seen only through circular holes at the joints.

    uv run python viewer.py                 # then open http://localhost:8080 (clips: the page's Add clip)

The viewer is a web page (web/) that draws in the browser with WebGL. The video plays in the page and one shader
shows it only through discs at the joints, so the disc size costs next to nothing and playback runs
at the clip's own frame rate. This script serves the page and the clips (prepared by scripts/prepare_video.py
into .cache/videos/: keypoints as float32, video with HTTP range requests). It also keeps the panel state in
.cache/viewer_state.json and renders exports itself: it decodes the clip with OpenCV, draws every frame the way
the page's shader does (render_frame) and encodes outputs/CLIP_STAMP.mp4.

Sizes are per person: each clip scales its source pixels so that the tracked person's skeleton is REF_HEIGHT px
tall (person_heights), so one zoom and radius give people of about the same size in every clip.
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import ipaddress
import json
import math
import os
import subprocess
import sys
import time
import threading
import urllib.parse
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8080))
WEB_DIR = os.path.join(ROOT, "web")
OUT_DIR = os.path.join(ROOT, "outputs")
VIDEO_DIR = os.path.join(ROOT, ".cache/videos")          # clips: NAME.mp4 + NAME.npz (scripts/prepare_video.py)
STATE_PATH = os.path.join(ROOT, ".cache/viewer_state.json")
LITE_DIR = os.path.join(VIDEO_DIR, "lite")                # light copies for remote viewers (lite_copy)
# remote viewers (any address but this machine's loopback, e.g. over Tailscale) get the light copies; LITE=1 for
# every viewer, LITE=0 for none. The copy keeps the original's size and only drops the bits the eye does not
# see: the clips are kept at CRF 14 (for exports), the copy is CRF LITE_CRF (18: visually lossless), preset slow.
# LITE_HEIGHT (px, 0: the original's) shrinks it further, at a visible cost when zoomed in.
LITE = os.environ.get("LITE", "auto")
LITE_HEIGHT = int(os.environ.get("LITE_HEIGHT", 0))
LITE_CRF = int(os.environ.get("LITE_CRF", 18))
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle")
# the joints of a clip: COCO-17 and `hip`, the midpoint of the two hips (the pose model has no pelvis point: the
# Hugging Face ViTPose++ weights carry only the COCO head); left_hip and right_hip stay as joints of their own
JOINTS = COCO + ("hip",)
HIP = len(COCO)
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css",
         ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}
CANVAS_W, CANVAS_H = 1080, 1350
MAX_DISCS = 128                                         # as in web/render.js
HIPS = (11, 12)
DISC_JOINTS = [0, 5, 6, 7, 8, 9, 10, HIP, 11, 12, 13, 14, 15, 16]   # head, arms, hip(s), legs (the panel's order)
REF_HEIGHT = 400.0                                       # skeleton height (px) of the tracked person at zoom 1
BONES = (((0,), (5, 6)), ((5, 6), (11, 12)), ((11,), (13,)), ((12,), (14,)), ((13,), (15,)), ((14,), (16,)))


def video_clips() -> list[str]:
    if not os.path.isdir(VIDEO_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(VIDEO_DIR)
                  if f.endswith(".npz") and os.path.exists(os.path.join(VIDEO_DIR, f[:-4] + ".mp4")))


def video_info(path: str) -> dict:
    """Frame count and frame rate of the video file. The page maps a frame's presentation time to its index
    with this rate."""
    cap = cv2.VideoCapture(path)
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    cap.release()
    return dict(frames=frames, video_fps=fps, size=size)


_lite_locks: dict[str, threading.Lock] = {}
_lite_guard = threading.Lock()


def lite_copy(path: str) -> str:
    """A light copy of a clip's video (CRF LITE_CRF, the original's size unless LITE_HEIGHT, no sound, moov
    first) in LITE_DIR, made on first use and again when the original is newer. Only what remote viewers
    download: the keypoints stay in the original's px (the page maps by the original's size, so the copy's own
    size does not matter) and exports render from the original. The sound is sent as it is."""
    os.makedirs(LITE_DIR, exist_ok=True)
    out = os.path.join(LITE_DIR, os.path.basename(path))
    with _lite_guard:
        lock = _lite_locks.setdefault(out, threading.Lock())
    with lock:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path):
            return out
        ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", path, "-an"]
        ff += ["-vf", f"scale=-2:'min({LITE_HEIGHT},ih)'"] if LITE_HEIGHT > 0 else []
        ff += ["-c:v", "libx264", "-preset", "slow", "-crf", str(LITE_CRF), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]
        tmp = out[:-4] + ".tmp" + out[-4:]
        subprocess.run(ff + [tmp], check=True)
        os.replace(tmp, out)
        return out


def make_lite_copies():
    """Light copies of every clip, in the background, so a remote viewer seldom waits for one."""
    for name in video_clips():
        try:
            lite_copy(os.path.join(VIDEO_DIR, name + ".mp4"))
        except Exception as e:                                               # noqa: BLE001
            print(f"light copy of {name} failed: {e}", flush=True)


def person_heights(uv: np.ndarray) -> list[float]:
    """Skeleton height of each person in source px: nose to shoulders' midpoint, then to hips' midpoint, then
    thigh and shin (the mean of left and right). Each bone is its 90th percentile length over the clip, so
    bending and foreshortening (which only shorten a bone in 2D) hardly count. As in the page (web/main.js)."""
    out = []
    for p in range(uv.shape[1]):
        lengths = []
        for a, b in BONES:
            d = np.linalg.norm(uv[:, p, list(a)].mean(1) - uv[:, p, list(b)].mean(1), axis=-1)
            d = d[np.isfinite(d)]
            lengths.append(float(np.percentile(d, 90)) if len(d) else np.nan)
        neck, torso, thl, thr, shl, shr = lengths
        h = neck + torso + np.nanmean([thl, thr]) + np.nanmean([shl, shr])
        out.append(float(h) if np.isfinite(h) and h > 1 else REF_HEIGHT)
    return out


def scale_of(clip: dict, state: dict) -> float:
    """Canvas px per source px at zoom 1: the tracked person's skeleton becomes REF_HEIGHT px tall."""
    p = state.get("g_person")
    who = clip["persons"].index(p) if p in clip["persons"] else 0
    return REF_HEIGHT / clip["heights"][who]


def load_video_clip(name: str) -> dict:
    """A prepared video clip: keypoints (n, P, 17, 2) of its P people, NaN where a joint or person is missing."""
    d = np.load(os.path.join(VIDEO_DIR, name + ".npz"))
    uv = d["uv"].astype(np.float32)
    uv[~(np.isfinite(uv).all(-1) & d["present"][..., None])] = np.nan
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # neither hip seen: NaN, as for any joint
        hip = np.nanmean(uv[:, :, list(HIPS)], axis=2)               # one hip seen: that one
    uv = np.concatenate([uv, hip[:, :, None]], axis=2)
    path, audio = os.path.join(VIDEO_DIR, name + ".mp4"), os.path.join(VIDEO_DIR, name + ".m4a")
    clip = dict(name=name, uv=uv, persons=[str(x) for x in d["persons"]], fps=float(d["fps"]), path=path,
                audio=audio if os.path.exists(audio) else None, heights=person_heights(uv),
                info=json.loads(str(d["info"])), **video_info(path))
    clip["n"] = min(len(uv), clip["frames"]) if clip["frames"] > 0 else len(uv)
    return clip


class Library:
    """The prepared clips, each loaded on first request."""

    def __init__(self):
        self.vids = video_clips()
        self.lock = threading.Lock()
        self.clips: dict[str, dict] = {}

    def rescan(self, replaced: str | None = None):
        """Pick up clips added since (and forget a replaced one, so it is loaded again)."""
        with self.lock:
            self.vids = video_clips()
            self.clips.pop(replaced, None)

    def get(self, seq: str) -> dict:
        with self.lock:
            if seq not in self.clips:
                if seq not in self.vids:
                    raise KeyError(f"no clip {seq}")
                self.clips[seq] = load_video_clip(seq)
            return self.clips[seq]


# ---------------------------------------------------------------------- the picture (same as web/)
def fill_nan(a: np.ndarray) -> np.ndarray:
    """(n, 2) rows with NaN held from the nearest known row (ties: the later one); all unknown: zeros."""
    n = len(a)
    known = np.isfinite(a).all(1)
    if not known.any():
        return np.zeros_like(a)
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(known, idx, -1))
    nxt = np.minimum.accumulate(np.where(known, idx, n)[::-1])[::-1]
    pick = np.where(prev < 0, nxt, np.where(nxt >= n, prev, np.where(idx - prev < nxt - idx, prev, nxt)))
    return a[pick]


def anchor_of(clip: dict, state: dict) -> np.ndarray:
    """(n, 2) source point kept at the canvas centre in every frame: the tracked joint (or hips midpoint) of
    the tracked person, or their mean hips position for `fixed`."""
    uv = clip["uv"]
    who = clip["persons"].index(state.get("g_person")) if state.get("g_person") in clip["persons"] else 0

    def series(joints) -> np.ndarray:
        pts = uv[:, who, list(joints)].astype(np.float64)        # (n, k, 2)
        ok = np.isfinite(pts).all(-1)
        m = ok.sum(1)
        mean = np.where(ok[..., None], pts, 0).sum(1) / np.maximum(m, 1)[:, None]
        mean[m == 0] = np.nan
        return fill_nan(mean)

    hips = series(HIPS)
    track = state.get("g_track", "hip")
    if track == "fixed":
        return np.broadcast_to(hips.mean(0), hips.shape).copy()
    if track in JOINTS:
        return series([JOINTS.index(track)])
    return hips


def ease(x):
    """Smoothstep: x in [0, 1] -> 0 … 1, no overshoot. As in web/main.js ease."""
    x = np.clip(np.asarray(x, np.float64), 0, 1)
    return x * x * (3 - 2 * x)


def switch_frame(clip: dict, state: dict) -> int:
    """The clip's switch frame (g_switch_frames[clip]; default 2/3 of the clip)."""
    f = (state.get("g_switch_frames") or {}).get(clip["name"])
    return int(f) if isinstance(f, (int, float)) else int(round(clip["n"] * 2 / 3))


def switch_weight(t, state: dict, clip: dict):
    """The one change of the piece: 0 before the switch frame, 1 after, eased (smoothstep) over g_ramp seconds from
    there (0 s: a cut). t: seconds of the clip (a number or an array). The disc radius goes from g_radius to
    g_radius2 with it, and the sound band opens to the whole audible range. As in web/main.js switchWeight."""
    ts, dur = switch_frame(clip, state) / clip["fps"], float(state.get("g_ramp", 0.8))
    t = np.asarray(t, np.float64)
    if dur <= 0:
        return (t >= ts).astype(np.float64)
    return ease((t - ts) / dur)


def discs_of(clip: dict, state: dict, i: int, anchor: np.ndarray) -> np.ndarray:
    """(m, 3) discs of frame i: centre x, centre y, radius in canvas px (the radius is in px of the person
    scaled to REF_HEIGHT, so it scales with the zoom)."""
    uv, z = clip["uv"], float(state["g_zoom"]) * scale_of(clip, state)
    ax, ay = anchor[i]
    solo = state.get("g_solo") and state.get("g_person") in clip["persons"]
    w = float(switch_weight(i / clip["fps"], state, clip))
    radius = float(state["g_radius"]) + (float(state.get("g_radius2", state["g_radius"])) - float(state["g_radius"])) * w
    out = []
    for p, name in enumerate(clip["persons"]):
        if solo and name != state["g_person"]:
            continue
        for j in DISC_JOINTS:
            x, y = uv[i, p, j]
            if not state.get(f"g_joint_{JOINTS[j]}") or not (np.isfinite(x) and np.isfinite(y)):
                continue
            r = max(radius * float(state["g_zoom"]), 0.5)
            out.append((CANVAS_W / 2 + z * (x - ax), CANVAS_H / 2 + z * (y - ay), r))
    return np.array(out[:MAX_DISCS], np.float32).reshape(-1, 3)


def render_frame(rgb: np.ndarray, discs: np.ndarray, zoom: float, offset) -> np.ndarray:
    """The page's composite shader on the CPU: canvas = zoom * source + offset, pixel centres at integers,
    bilinear sampling with the edge repeated, each disc covering clamp(r - d + 0.5, 0, 1) and their union
    1 - prod(1 - a); then mix(black, video, a)."""
    src = rgb
    keep = np.ones((CANVAS_H, CANVAS_W), np.float32)
    for cx, cy, r in discs:
        x0, x1 = max(int(math.floor(cx - r - 1)), 0), min(int(math.ceil(cx + r + 1)) + 1, CANVAS_W)
        y0, y1 = max(int(math.floor(cy - r - 1)), 0), min(int(math.ceil(cy + r + 1)) + 1, CANVAS_H)
        if x0 >= x1 or y0 >= y1:
            continue
        dx = np.arange(x0, x1, dtype=np.float32) - cx
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        keep[y0:y1, x0:x1] *= 1 - np.clip(r - np.sqrt(dx * dx + dy * dy) + 0.5, 0, 1)
    a = 1 - keep
    out = np.zeros((CANVAS_H, CANVAS_W, 3), np.float32)      # the background is black
    ys, xs = np.nonzero(a > 0)
    if len(ys):                                   # sample the video only over the discs' bounding box
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        m = np.float32([[zoom, 0, offset[0] - x0], [0, zoom, offset[1] - y0]])
        warped = cv2.warpAffine(src, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        box = out[y0:y1, x0:x1]
        box += (warped - box) * a[y0:y1, x0:x1, None]
    return np.rint(out).astype(np.uint8)


# ---------------------------------------------------------------------- the sound (same as web/sound.js)
SR = 48000


def decode_audio(path: str) -> np.ndarray:
    """(n, 2) float32 samples at SR."""
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).reshape(-1, 2).copy()


FULL = (20.0, 20000.0)                  # the whole audible range the band opens to at the switch


def band_of(state: dict) -> tuple[float, float]:
    """(low, high) edges in Hz of the band before the switch: centre g_f1, width g_w1 octaves."""
    f, w = float(state.get("g_f1", 150)), float(state.get("g_w1", 0.5))
    return f * 2 ** (-w / 2), f * 2 ** (w / 2)


def edges_at(state: dict, w: float, nyq: float) -> tuple[float, float]:
    """The band's edges at switch weight w: each edge moves in log frequency from where it is to 20 Hz / 20 kHz.
    As in web/sound.js edgesAt."""
    f = [2 ** (math.log2(a) + (math.log2(b) - math.log2(a)) * w) for a, b in zip(band_of(state), FULL)]
    return tuple(min(max(v, 10.0), nyq * 0.95) for v in f)


def biquad(kind: str, f: float, sr: float) -> list[float]:
    """Web Audio's BiquadFilterNode lowpass / highpass with Q = -3.0103 dB (Butterworth): the RBJ cookbook."""
    w0 = 2 * math.pi * f / sr
    al, c = math.sin(w0) / (2 * math.sqrt(0.5)), math.cos(w0)
    b = [(1 - c) / 2, 1 - c, (1 - c) / 2] if kind == "lowpass" else [(1 + c) / 2, -(1 + c), (1 + c) / 2]
    a0 = 1 + al
    return [b[0] / a0, b[1] / a0, b[2] / a0, 1.0, -2 * c / a0, (1 - al) / a0]


def band_sos(lo: float, hi: float, sr: float) -> np.ndarray:
    """The band: two high-passes at lo, two low-passes at hi (Linkwitz–Riley slopes)."""
    return np.array([biquad("highpass", lo, sr)] * 2 + [biquad("lowpass", hi, sr)] * 2)


def sound_of(clip: dict, state: dict) -> np.ndarray:
    """The clip's sound through one band that opens to the whole range at the switch, on the same eased curve as the
    radius: the filters are updated every 128 samples through the change. The gain goes from g_gain dB to
    g_gain2 dB on the same curve. Scaled down only if it would clip."""
    from scipy.signal import sosfilt
    x = decode_audio(clip["audio"])
    x = x[:int(round(clip["n"] / clip["fps"] * SR))]
    n, nyq = len(x), SR / 2
    w = switch_weight(np.arange(n) / SR, state, clip)
    ts = switch_frame(clip, state) / clip["fps"]
    i0 = min(max(int(round(ts * SR)), 0), n)
    dur = max(float(state.get("g_ramp", 0.8)), 0.0)
    i1 = min(max(int(round((ts + dur) * SR)), i0), n)
    y = np.zeros_like(x)
    zi = np.zeros((4, 2, 2))
    spans = [(0, i0, 0.0)] + [(a, min(a + 128, i1), None) for a in range(i0, i1, 128)] + [(i1, n, 1.0)]
    for a, b, wb in spans:
        if b <= a:
            continue
        wv = float(w[(a + b) // 2]) if wb is None else wb
        lo, hi = edges_at(state, wv, nyq)
        y[a:b], zi = sosfilt(band_sos(lo, hi, SR), x[a:b], axis=0, zi=zi)
    g0, g1 = float(state.get("g_gain", 12)), float(state.get("g_gain2", 0))
    y *= (10 ** ((g0 + (g1 - g0) * w) / 20))[:, None].astype(np.float32)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    return y / peak * 0.98 if peak > 0.98 else y


def add_sound(video: str, sound: np.ndarray):
    """Put the sound into the exported video (the video stream is copied)."""
    tmp = video[:-4] + ".tmp.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", video, "-f", "f32le", "-ar", str(SR),
                    "-ac", "2", "-i", "-", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-shortest", tmp], input=np.ascontiguousarray(sound, np.float32).tobytes(),
                   check=True)
    os.replace(tmp, video)


class Exports:
    """Exports rendered here, each in a background thread: every `step`-th frame of the clip, decoded in order,
    drawn by render_frame and encoded to H.264. The page polls the progress."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def start(self, req: dict) -> dict:
        clip = LIB.get(str(req["clip"]))
        state = dict(req["state"])
        os.makedirs(OUT_DIR, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(req["clip"]))
        path = os.path.join(OUT_DIR, f"{name}_{stamp}.mp4")
        n = clip["n"]
        step = max(1, round(clip["fps"] / 30))                  # 50 fps -> every 2nd frame at 25 fps
        job = dict(path=path, file=os.path.basename(path), total=len(range(0, n, step)), frames=0,
                   done=False, error=None, t0=time.time())
        with self.lock:
            eid = f"{stamp}_{len(self.jobs)}"
            self.jobs[eid] = job
        threading.Thread(target=self._run, args=(job, clip, state, n, step), daemon=True).start()
        return dict(id=eid, file=job["file"], total=job["total"])

    def _run(self, job: dict, clip: dict, state: dict, n: int, step: int):
        writer = None
        try:
            anchor = anchor_of(clip, state)
            k = scale_of(clip, state)
            z = float(state["g_zoom"]) * k
            fps = clip["fps"] / step
            writer = imageio.get_writer(job["path"], fps=fps, codec="libx264", quality=8, macro_block_size=1)
            cap = cv2.VideoCapture(clip["path"])
            for i in range(n):
                if i % step:
                    if not cap.grab():
                        break
                    continue
                ok, bgr = cap.read()
                if not ok:
                    break
                f = min(i, len(anchor) - 1)
                offset = (CANVAS_W / 2 - z * anchor[f, 0], CANVAS_H / 2 - z * anchor[f, 1])
                img = render_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), discs_of(clip, state, f, anchor), z,
                                   offset)
                writer.append_data(img)
                job["frames"] += 1
            cap.release()
            writer.close()
            writer = None
            if clip["audio"] and state.get("g_sound", True):
                job["stage"] = "sound"
                add_sound(job["path"], sound_of(clip, state))
        except Exception as e:                                                   # noqa: BLE001
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            if writer is not None:
                writer.close()
            job["seconds"] = time.time() - job["t0"]
            job["done"] = True

    def status(self, eid: str) -> dict:
        job = self.jobs.get(eid)
        if job is None:
            raise KeyError(f"no export {eid}")
        return {k: job.get(k) for k in ("file", "frames", "total", "done", "error", "seconds", "stage")}


class Prepares:
    """Clips added from the page: each job runs scripts/fetch_youtube.py (download the section, find the poses)
    in a child process, one job at a time in the order they were added. The page polls the list."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: list[dict] = []
        self.wake = threading.Condition(self.lock)
        threading.Thread(target=self._worker, daemon=True).start()

    def add(self, req: dict) -> dict:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from fetch_youtube import MAX_SECONDS, parse_time, valid_name
        url, name = str(req.get("url", "")).strip(), str(req.get("name", "")).strip()
        times = {}
        for k in ("start", "end"):
            try:
                times[k] = parse_time(req.get(k, ""))
            except ValueError:
                raise ValueError(f"{k}: give a time in the video (seconds, m:ss or h:mm:ss)") from None
        start, end = times["start"], times["end"]
        people = int(req.get("people", 1))
        if not url.startswith(("http://", "https://")):
            raise ValueError("the link must start with https://")
        if not end > start:
            raise ValueError("the end must come after the start")
        if end - start > MAX_SECONDS:
            raise ValueError(f"at most {MAX_SECONDS:.0f} s per clip")
        if not valid_name(name):
            raise ValueError("name: letters, digits, - and _ only")
        if people not in (1, 2):
            raise ValueError("people: 1 or 2")
        names = [x.strip() for x in str(req.get("names", "")).split(",") if x.strip()]
        if names and len(names) != people:
            raise ValueError(f"give {people} name(s) for the people, or none")
        with self.lock:
            busy = any(j["name"] == name and j["state"] in ("queued", "running") for j in self.jobs)
            if busy or (name in video_clips() and not req.get("replace")):
                raise ValueError(f"a clip named {name} exists already (tick replace to redo it)")
            job = dict(id=f"p{len(self.jobs)}", name=name, url=url, start=start, end=end, people=people,
                       names=",".join(names), replace=bool(req.get("replace")), state="queued", line="",
                       proc=None, t0=None, seconds=None)
            self.jobs.append(job)
            self.wake.notify()
        return self.view(job)

    def cancel(self, jid: str) -> dict:
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == jid), None)
            if job is None:
                raise KeyError(f"no job {jid}")
            if job["state"] == "queued":
                job["state"], job["line"] = "cancelled", ""
            elif job["state"] == "running" and job["proc"] is not None:
                job["state"] = "cancelled"
                try:                                   # the script and its children (yt-dlp, the pose models)
                    os.killpg(job["proc"].pid, 15)
                except ProcessLookupError:
                    pass
        return self.view(job)

    @staticmethod
    def view(job: dict) -> dict:
        out = {k: job[k] for k in ("id", "name", "url", "start", "end", "people", "state", "line", "seconds")}
        if job["t0"] and job["seconds"] is None:
            out["seconds"] = time.time() - job["t0"]
        return out

    def list(self) -> list[dict]:
        with self.lock:
            return [self.view(j) for j in self.jobs[-12:]]

    def _worker(self):
        while True:
            with self.lock:
                while not (job := next((j for j in self.jobs if j["state"] == "queued"), None)):
                    self.wake.wait()
                job["state"], job["t0"] = "running", time.time()
                cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts/fetch_youtube.py"), job["url"],
                       f"{job['start']:.3f}", f"{job['end']:.3f}", job["name"], "--people", str(job["people"])]
                cmd += ["--names", job["names"]] if job["names"] else []
                cmd += ["--force"] if job["replace"] else []
                job["proc"] = proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                                      stderr=subprocess.STDOUT, bufsize=0,
                                                      start_new_session=True)
            buf, tail = b"", []
            while chunk := proc.stdout.read(256):              # progress lines end in \r or \n
                buf += chunk
                *lines, buf = buf.replace(b"\r", b"\n").split(b"\n")
                for ln in lines:
                    t = ln.decode("utf-8", "replace").strip()
                    if t:
                        job["line"] = t[:200]
                        tail = (tail + [t])[-20:]
            code = proc.wait()
            with self.lock:
                job["proc"], job["seconds"] = None, time.time() - job["t0"]
                if job["state"] == "cancelled":
                    job["line"] = "cancelled"
                elif code == 0:
                    job["state"] = "done"
                else:
                    job["state"] = "failed"
                    err = [t for t in tail if "rror" in t or "failed" in t or "must" in t or "exists" in t]
                    job["line"] = (err[-1] if err else tail[-1] if tail else f"exit {code}")[:300]
            if job["state"] == "done":
                LIB.rescan(job["name"])
                if LITE != "0":
                    threading.Thread(target=make_lite_copies, daemon=True).start()


LIB = Library()
EXPORTS = Exports()
PREPARES = Prepares()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):                       # quiet: the video is fetched in many range requests
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):  # the browser dropped a kept-alive connection
            pass

    # ------------------------------------------------------------------ replies
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None, cache: str = "no-store"):
        """A reply. cache "no-store": never kept; "revalidate": kept, asked again each time with its ETag (304
        when unchanged); "immutable": kept (the URL names the version). Gzipped when that is worth it."""
        extra = dict(extra or {})
        if cache != "no-store" and code == 200:
            etag = '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            extra["ETag"] = etag
        if len(body) > 512 and "gzip" in self.headers.get("Accept-Encoding", "") and not ctype.startswith(
                ("video/", "audio/", "image/")):
            body = gzip.compress(body, 6)
            extra["Content-Encoding"] = "gzip"
            extra["Vary"] = "Accept-Encoding"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", {"no-store": "no-store", "revalidate": "no-cache",
                                           "immutable": "private, max-age=31536000, immutable"}[cache])
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _lite(self, q: dict) -> bool:
        """Whether this viewer gets the light copies (lite=0/1 in the URL overrides)."""
        if q.get("lite") in ("0", "1"):
            return q["lite"] == "1"
        if LITE in ("0", "1"):
            return LITE == "1"
        try:
            return not ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            return True

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def _file(self, path: str, ctype: str):
        """A file, with byte ranges (browsers seek in video that way; Safari needs it to play at all). The URL
        carries the clip's version, so the browser may keep what it fetched."""
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].strip().partition("-")
            if a:
                start, end = int(a), (int(b) if b else size - 1)
            elif b:
                start = max(size - int(b), 0)
            end, code = min(end, size - 1), 206
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=31536000, immutable")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    # ------------------------------------------------------------------ routes
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path == "/api/clips":
                LIB.rescan()
                return self._json(dict(clips=LIB.vids, joints=JOINTS, discs=DISC_JOINTS))
            if url.path == "/api/prepare/list":
                return self._json(dict(jobs=PREPARES.list()))
            if url.path == "/api/state":
                state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
                return self._json(state)
            if url.path == "/api/export/status":
                return self._json(EXPORTS.status(q.get("id", "")))
            if url.path in ("/api/clip", "/api/keypoints", "/video", "/audio"):
                got = LIB.get(q.get("seq", ""))
                lite = self._lite(q)
                if url.path == "/audio":
                    if not got["audio"]:
                        raise KeyError("this clip has no sound")
                    return self._file(got["audio"], "audio/mp4")
                if url.path == "/api/keypoints":
                    return self._send(200, got["uv"].astype("<f4").tobytes(), "application/octet-stream",
                                      cache="immutable")
                if url.path == "/video":
                    return self._file(lite_copy(got["path"]) if lite else got["path"], "video/mp4")
                files = [got["path"], got["path"][:-4] + ".npz"] + ([got["audio"]] if got["audio"] else [])
                ver = f"{max(os.path.getmtime(f) for f in files):.0f}{'l' if lite else ''}"
                return self._json(dict(fps=got["fps"], n=len(got["uv"]), frames=got["frames"],
                                       video_fps=got["video_fps"], size=got["size"], persons=got["persons"],
                                       heights=got["heights"], ref_height=REF_HEIGHT, info=got["info"],
                                       has_audio=bool(got["audio"]), ver=ver, lite=lite))
            name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            path = os.path.realpath(os.path.join(WEB_DIR, name))
            if path.startswith(os.path.realpath(WEB_DIR) + os.sep) and os.path.isfile(path):
                return self._send(200, open(path, "rb").read(), TYPES.get(os.path.splitext(path)[1],
                                                                          "application/octet-stream"),
                                  cache="revalidate")
            return self._json(dict(error="not found"), 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except KeyError as e:
            self._json(dict(error=str(e)), 404)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        try:
            body = self._body()                        # always read: the connection is kept alive
            if url.path == "/api/state":
                path = STATE_PATH
                state = json.loads(body)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(state, f, indent=1)
                os.replace(path + ".tmp", path)
                return self._json(dict(ok=True))
            if url.path == "/api/export/start":
                return self._json(EXPORTS.start(json.loads(body)))
            if url.path == "/api/prepare/add":
                return self._json(PREPARES.add(json.loads(body)))
            if url.path == "/api/prepare/cancel":
                return self._json(PREPARES.cancel(str(json.loads(body).get("id", ""))))
            if url.path == "/api/open/outputs":            # the exports' folder, in Finder (this machine)
                os.makedirs(OUT_DIR, exist_ok=True)
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", OUT_DIR])
                return self._json(dict(ok=True, path=OUT_DIR))
            return self._json(dict(error="not found"), 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self._json(dict(error=str(e)), 400)
        except Exception as e:                                                   # noqa: BLE001
            self._json(dict(error=f"{type(e).__name__}: {e}"), 500)


def main():
    if not LIB.vids:
        print("no clips yet: add one in the page (Add clip), or run scripts/fetch_youtube.py", flush=True)
    if LITE != "0":
        threading.Thread(target=make_lite_copies, daemon=True).start()
    server = ThreadingHTTPServer(("", PORT), Handler)
    server.daemon_threads = True
    print(f"open http://localhost:{PORT} (remote viewers get light copies: LITE={LITE})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
