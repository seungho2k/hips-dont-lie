"""AIST++ data: COCO-17 3D keypoints projected into an AIST Dance DB camera view.

Annotations (keypoints3d + cameras) come from scripts/fetch_aist.sh into .cache/aist/;
videos are downloaded per sequence and camera on first use.
"""
from __future__ import annotations

import json
import os
import pickle
import urllib.request

import numpy as np
from scipy.spatial.transform import Rotation

COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle")
FACE = (1, 2, 3, 4)                       # eyes and ears (hidden by default: they overlap the nose)
VIDEO_URL = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/{}.mp4"
ANNO_FPS = 60


class Aist:
    def __init__(self, root: str):
        self.root = root
        self.mapping = dict(l.split() for l in open(os.path.join(root, "cameras/mapping.txt")) if l.strip())

    def sequences(self, genre: str = "gJB") -> list[str]:
        d = os.path.join(self.root, "keypoints3d")
        return sorted(f[:-4] for f in os.listdir(d) if f.startswith(genre) and f.endswith(".pkl"))

    def keypoints3d(self, seq: str) -> np.ndarray:
        """(N, 17, 3) in cm, temporally smoothed (60 fps)."""
        d = pickle.load(open(os.path.join(self.root, "keypoints3d", seq + ".pkl"), "rb"))
        return np.asarray(d["keypoints3d_optim"], np.float64)

    def smpl_sequences(self, genre: str = "gJB") -> list[str]:
        d = os.path.join(self.root, "motions")
        if not os.path.isdir(d):
            return []
        return sorted(f[:-4] for f in os.listdir(d) if f.startswith(genre) and f.endswith(".pkl"))

    def smpl_joints(self, seq: str, model) -> np.ndarray:
        """(N, 24, 3) SMPL joints in the keypoints3d world frame (cm, 60 fps); model: smpl.Smpl."""
        d = pickle.load(open(os.path.join(self.root, "motions", seq + ".pkl"), "rb"))
        s = float(np.asarray(d["smpl_scaling"]).reshape(-1)[0])
        return model.joints(np.asarray(d["smpl_poses"], np.float64), np.asarray(d["smpl_trans"], np.float64), s)

    def camera(self, seq: str, cam: str = "c01") -> dict:
        cams = json.load(open(os.path.join(self.root, "cameras", self.mapping[seq] + ".json")))
        return next(c for c in cams if c["name"] == cam)

    def project(self, X: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (..., 2) and camera depth (...) of world points X (..., 3)."""
        R = Rotation.from_rotvec(cam["rotation"]).as_matrix()
        K = np.asarray(cam["matrix"])
        k = list(cam["distortions"]) + [0.0] * 5
        Xc = X @ R.T + np.asarray(cam["translation"])
        xn = Xc[..., :2] / Xc[..., 2:3]
        r2 = (xn ** 2).sum(-1, keepdims=True)
        xn = xn * (1 + k[0] * r2 + k[1] * r2 ** 2)
        uv = xn * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        return uv, Xc[..., 2]

    def video_path(self, seq: str, cam: str = "c01", progress=None) -> str:
        name = seq.replace("cAll", cam)
        path = os.path.join(self.root, "videos", name + ".mp4")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            with urllib.request.urlopen(VIDEO_URL.format(name)) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0)) or None
                got = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    if progress and total:
                        progress(got / total)
            os.replace(tmp, path)
        return path
