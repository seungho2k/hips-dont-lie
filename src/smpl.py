"""Minimal SMPL joint forward kinematics (24 joints, no vertices) for the AIST++ SMPL fits.

Loads the official SMPL v1.1.0 model pickle without chumpy (its arrays are unpickled into a stub) and
needs only numpy / scipy. Joints are those of the rest shape (betas = 0, as in the AIST++ fits), posed
by the 24 axis-angle rotations.
"""
from __future__ import annotations

import os
import pickle
import sys
import types

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
          "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hand", "right_hand")
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
BONES = [(PARENTS[j], j) for j in range(1, 24)]
ENDS = (10, 11, 22, 23)                  # foot and hand end joints (hidden by "body")


class _Ch:
    """Stand-in for chumpy arrays: keeps the pickled state, exposes the value as .r."""

    def __init__(self, *_a, **_k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"x": state})

    @property
    def r(self):
        return np.asarray(self.__dict__.get("x"))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Ch
        if module.startswith("scipy.sparse"):
            import scipy.sparse as sp                       # old pickles name private submodules
            return getattr(sp, name)
        return super().find_class(module, name)


def _arr(v) -> np.ndarray:
    if isinstance(v, _Ch):
        return v.r
    if hasattr(v, "toarray"):
        return v.toarray()
    return np.asarray(v)


def find_model(root: str) -> str | None:
    """Prefer the male model (used for the AIST++ fits), then neutral, then female."""
    hits = {}
    for d, _, files in os.walk(root):
        for f in files:
            lf = f.lower()
            if lf.endswith(".pkl") and ("smpl" in lf or "basicmodel" in lf):
                for g in ("_m_", "male", "neutral", "_f_", "female"):
                    if g in lf and not (g == "male" and "female" in lf):
                        hits.setdefault(g, os.path.join(d, f))
    for g in ("_m_", "male", "neutral", "_f_", "female"):
        if g in hits:
            return hits[g]
    return None


class Smpl:
    def __init__(self, path: str):
        sys.modules.setdefault("chumpy", types.ModuleType("chumpy"))
        with open(path, "rb") as f:
            d = _Unpickler(f, encoding="latin1").load()
        v = _arr(d["v_template"]).astype(np.float64)
        Jr = _arr(d["J_regressor"]).astype(np.float64)
        with np.errstate(all="ignore"):                      # spurious BLAS warnings on macOS
            self.rest = Jr @ v                               # (24, 3) rest joints, metres
        if not np.isfinite(self.rest).all():
            raise ValueError(f"bad SMPL joints from {path}")
        self.path = path

    def joints(self, poses: np.ndarray, trans: np.ndarray | None = None, scale: float = 1.0) -> np.ndarray:
        """(N, 72) axis-angle poses -> (N, 24, 3) joints: scale * FK(poses) + trans."""
        N = len(poses)
        R = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(N, 24, 3, 3)
        G = np.zeros((N, 24, 3, 3))
        P = np.zeros((N, 24, 3))
        for j in range(24):
            p = PARENTS[j]
            if p < 0:
                G[:, j], P[:, j] = R[:, j], self.rest[j]
            else:
                G[:, j] = G[:, p] @ R[:, j]
                P[:, j] = P[:, p] + np.einsum("nij,j->ni", G[:, p], self.rest[j] - self.rest[p])
        out = scale * P
        if trans is not None:
            out = out + trans[:, None]
        return out
