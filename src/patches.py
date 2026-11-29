"""Experiment 7 renderer: circular video patches cut at the joints and pasted at noised positions."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

MAX_RADIUS = 160          # source px; crops keep this margin around the body


def alpha_bar(tau: np.ndarray | float, T: float = 15.0) -> np.ndarray:
    """Cosine schedule (Nichol & Dhariwal): 1 at tau=0, 0 at tau=T."""
    s = 0.008
    f = lambda t: np.cos((np.asarray(t, np.float64) / T + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(f(tau) / f(0.0), 0.0, 1.0)


def coherent_noise(n: int, shape: tuple, rho: float, seed: int) -> np.ndarray:
    """(n, *shape) unit gaussian noise, AR(1)-correlated over the first axis."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, *shape))
    out[0] = rng.standard_normal(shape)
    a = np.sqrt(max(1.0 - rho * rho, 0.0))
    for i in range(1, n):
        out[i] = rho * out[i - 1] + a * rng.standard_normal(shape)
    return out


class FrameStore:
    """Decodes a video once in a background thread, keeping a JPEG crop around the body per frame."""

    def __init__(self, path: str, uv: np.ndarray, on_progress=None):
        self.n = len(uv)
        self.crops: list[bytes | None] = [None] * self.n
        self.origin = np.zeros((self.n, 2), np.int32)
        self.loaded = 0
        self.done = False
        self._stop = False
        self._uv = uv
        self._path = path
        self._cb = on_progress
        self._lock = threading.Lock()
        self._cache: dict[int, np.ndarray] = {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop = True

    def _run(self):
        cap = cv2.VideoCapture(self._path)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0:
            self.n = min(self.n, count)       # annotations can run a frame or two past the video
        i = 0
        while not self._stop and i < self.n:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            lo = np.floor(self._uv[i].min(0) - MAX_RADIUS).astype(int)
            hi = np.ceil(self._uv[i].max(0) + MAX_RADIUS).astype(int)
            x0, y0 = np.clip(lo, 0, [w - 1, h - 1])
            x1, y1 = np.clip(hi, 1, [w, h])
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                crop = np.zeros((2, 2, 3), np.uint8)
            self.origin[i] = (x0, y0)
            self.crops[i] = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            i += 1
            self.loaded = i
            if self._cb and i % 60 == 0:
                self._cb(i / self.n)
        cap.release()
        if not self._stop:
            self.n = i                         # exact usable length
            self.done = True
        if self._cb:
            self._cb(1.0)

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray] | None:
        """BGR crop and its top-left pixel in the source frame (None while not decoded yet)."""
        b = self.crops[i]
        if b is None:
            return None
        with self._lock:
            img = self._cache.get(i)
            if img is None:
                img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                if len(self._cache) > 8:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[i] = img
        return img, self.origin[i]


@dataclass
class Look:
    width: int = 1080
    height: int = 1350
    radius: float = 30.0        # source px
    feather: float = 2.0        # output px of soft edge
    zoom: float = 2.0           # output px per source px
    background: tuple = (0, 0, 0)
    grayscale: bool = False
    depth_order: bool = True


def render(crop: np.ndarray, origin: np.ndarray, src: np.ndarray, dst: np.ndarray, depth: np.ndarray,
           look: Look) -> np.ndarray:
    """RGB canvas with one disc per joint: content around `src` (source px) drawn at `dst` (output px)."""
    W, H, z = look.width, look.height, look.zoom
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = np.asarray(look.background, np.float32)[::-1]          # BGR
    r_out = max(look.radius * z, 0.5)
    half = int(np.ceil(r_out + look.feather)) + 1
    order = np.argsort(-depth) if look.depth_order else np.arange(len(src))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    for j in order:
        q = dst[j]
        cx, cy = int(np.floor(q[0])), int(np.floor(q[1]))
        wx0, wy0 = cx - half, cy - half
        if wx0 >= W or wy0 >= H or wx0 + 2 * half < 0 or wy0 + 2 * half < 0:
            continue
        # window pixel (u, v) -> source crop pixel: (u + wx0 - q) / z + src - origin
        p = src[j] - origin
        M = np.array([[1 / z, 0, (wx0 - q[0]) / z + p[0]],
                      [0, 1 / z, (wy0 - q[1]) / z + p[1]]], np.float64)
        patch = cv2.warpAffine(crop, M, (2 * half + 1, 2 * half + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        d = np.hypot(xx + half + wx0 - q[0], yy + half + wy0 - q[1])
        a = np.clip((r_out - d) / max(look.feather, 1e-3) + 0.5, 0.0, 1.0)[..., None]
        # clip window to canvas
        x0, y0 = max(wx0, 0), max(wy0, 0)
        x1, y1 = min(wx0 + 2 * half + 1, W), min(wy0 + 2 * half + 1, H)
        sl = (slice(y0 - wy0, y1 - wy0), slice(x0 - wx0, x1 - wx0))
        c = canvas[y0:y1, x0:x1]
        c += a[sl] * (patch[sl] - c)
    out = canvas.clip(0, 255).astype(np.uint8)
    if look.grayscale:
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return np.repeat(g[..., None], 3, axis=2)
    return out[..., ::-1].copy()
