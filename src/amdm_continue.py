"""Continue an AIST++ clip with A-MDM: seed the LaFAN1 model with the dancer's pose at a branch frame,
generate, and bring the generated joints back into the AIST++ world (cm, y up) in SMPL joint order.

The seed frame needs positions, velocities and local rotations in LaFAN1 conventions. Positions and
velocities come from the SMPL joints (renamed to the LaFAN1 skeleton, scaled to LaFAN1 leg length, put in
the heading-free frame A-MDM uses). Rotations are left to the model: a few frames before the branch are
generated with the known channels inpainted, so the rotation channels are ones the model finds plausible.
"""
from __future__ import annotations

import numpy as np
import torch

from amdm_runtime import AMDMRuntime
import smpl as smpl_mod

# LaFAN1 joint -> SMPL joint
L2S = {"Hips": "pelvis", "LeftUpLeg": "left_hip", "LeftLeg": "left_knee", "LeftFoot": "left_ankle",
       "LeftToe": "left_foot", "RightUpLeg": "right_hip", "RightLeg": "right_knee", "RightFoot": "right_ankle",
       "RightToe": "right_foot", "Spine": "spine1", "Spine1": "spine2", "Spine2": "spine3", "Neck": "neck",
       "Head": "head", "LeftShoulder": "left_collar", "LeftArm": "left_shoulder", "LeftForeArm": "left_elbow",
       "LeftHand": "left_wrist", "RightShoulder": "right_collar", "RightArm": "right_shoulder",
       "RightForeArm": "right_elbow", "RightHand": "right_wrist"}
SRC_FPS, FPS = 60, 30
STEP = SRC_FPS // FPS


def _rot_yaw(h: float) -> np.ndarray:
    c, s = np.cos(h), np.sin(h)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Continuer:
    def __init__(self, device: str = "cpu"):
        self.rt = rt = AMDMRuntime("lafan1", device)
        names = rt.joint_names
        self.s_idx = np.array([smpl_mod.JOINTS.index(L2S[n]) for n in names])
        self.i = {n: k for k, n in enumerate(names)}
        off = rt.offsets
        self.leg = float(np.linalg.norm(off[self.i["LeftLeg"]]) + np.linalg.norm(off[self.i["LeftFoot"]]))
        self.phi_c = self._canonical_side_angle()
        self.mask = torch.zeros(rt.D)
        self.mask[:rt.ang_lo] = 1.0                       # root, positions, velocities known

    # ------------------------------------------------------------------ conventions
    def _side(self, P: np.ndarray) -> np.ndarray:
        i = self.i
        return (P[..., i["LeftUpLeg"], :] - P[..., i["RightUpLeg"], :]
                + P[..., i["LeftArm"], :] - P[..., i["RightArm"], :])

    def _canonical_side_angle(self) -> float:
        """Mean direction (xz angle) of the body's left vector in A-MDM's heading-free frame."""
        rt = self.rt
        x = rt.denorm(torch.tensor(rt.sample_frames())).numpy()
        P = x[:, rt.jnt_lo:rt.jnt_hi].reshape(-1, rt.J, 3)
        v = self._side(P)
        a = np.arctan2(v[:, 2], v[:, 0])
        return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))

    def _heading(self, P: np.ndarray) -> float:
        v = self._side(P)
        return float(_wrap(np.arctan2(v[2], v[0]) - self.phi_c))   # R(h) turns the left vector to phi_c

    # ------------------------------------------------------------------ AIST -> features
    def setup(self, joints_cm: np.ndarray):
        """joints_cm: (N, 24, 3) SMPL joints of the clip (60 fps). Fixes floor and scale."""
        J = joints_cm
        self.floor = float(np.percentile(J[..., 1].min(1), 1))
        legs = (np.linalg.norm(J[:, 1] - J[:, 4], axis=-1) + np.linalg.norm(J[:, 4] - J[:, 7], axis=-1))
        self.scale = self.leg / (np.median(legs) / 100.0)           # LaFAN1 m per AIST m
        self.J = J

    def _pose(self, f: int) -> np.ndarray:
        P = self.J[f][self.s_idx].copy()
        P[:, 1] -= self.floor
        return P / 100.0 * self.scale

    def _features(self, f_prev: int, f: int) -> np.ndarray:
        rt = self.rt
        P0, P1 = self._pose(f_prev), self._pose(f)
        h0, h1 = self._heading(P0), self._heading(P1)

        def canon(P, h):
            q = P - np.array([P[0, 0], 0.0, P[0, 2]])
            return q @ _rot_yaw(h).T

        c0, c1 = canon(P0, h0), canon(P1, h1)
        x = np.zeros(rt.D)
        x[0:2] = (_rot_yaw(h0) @ (P1[0] - P0[0]))[[0, 2]]
        x[2] = _wrap(h1 - h0)
        x[rt.jnt_lo:rt.jnt_hi] = c1.reshape(-1)
        x[rt.jnt_hi:rt.ang_lo] = (c1 - c0).reshape(-1)
        return x

    def _norm(self, x: np.ndarray) -> torch.Tensor:
        rt = self.rt
        return ((torch.tensor(x, dtype=torch.float32) - rt.avg) / torch.where(rt.std > 1e-8, rt.std, 1.0))

    @torch.no_grad()
    def _inpaint(self, cond: torch.Tensor, known: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        rt, d, m = self.rt, self.rt.diff, self.mask
        ab = d.alphas_cumprod
        x = torch.randn(rt.D, generator=g)
        for t in range(rt.T - 1, -1, -1):
            ts = torch.full((1,), t, dtype=torch.long)
            eps = d.model(cond[None], x[None], d.time_mlp(ts))
            x0 = d.get_x0_from_xt(x[None], ts, eps)[0].clamp(-4, 4)
            x0 = m * known + (1 - m) * x0
            x = rt.coef_x0[t] * x0 + rt.coef_xt[t] * x
            if t > 0:
                x = x + d.sigma[t] * torch.randn(rt.D, generator=g)
                n = torch.randn(rt.D, generator=g)
                x = m * (ab[t - 1].sqrt() * known + (1 - ab[t - 1]).sqrt() * n) + (1 - m) * x
        return m * known + (1 - m) * x

    def seed(self, f0: int, g: torch.Generator, warm: int = 4) -> torch.Tensor:
        """Normalised condition frame for source frame f0 (60 fps index)."""
        frames = [max(f0 - STEP * k, STEP) for k in range(warm, -1, -1)]
        cond = torch.zeros(self.rt.D)
        for f in frames:
            cond = self._inpaint(cond, self._norm(self._features(f - STEP, f)), g)
        return cond

    # ------------------------------------------------------------------ generate
    @torch.no_grad()
    def generate_feats(self, f0: int, n: int, seed: int = 0, progress=None) -> np.ndarray:
        """Denormalised features (n, D) of n clean frames generated after source frame f0."""
        rt = self.rt
        g = torch.Generator().manual_seed(seed)
        cond = self.seed(f0, g)
        feats = torch.zeros(n, rt.D)
        for k in range(n):
            x, _, _ = rt.denoise_to(cond, 0.0, torch.randn(rt.T + 1, rt.D, generator=g), 4.0)
            feats[k] = x
            cond = x.clamp(-4, 4)
            if progress and k % 30 == 0:
                progress(k / n)
        return rt.denorm(feats).numpy()

    def to_world(self, x: np.ndarray, f0: int, in_place: bool = False) -> np.ndarray:
        """Denormalised features (n, D) generated after f0 -> SMPL-order joints in cm.
        in_place: drop the root translation (turns are kept), so the body stays where it branched."""
        rt = self.rt
        root = x[:, :3].copy()
        if in_place:
            root[:, :2] = 0.0
        L = rt.decode(x, root, "position")                     # heading-free start, metres (LaFAN1 scale)
        P0 = self._pose(f0)
        h0 = self._heading(P0)
        W = L @ _rot_yaw(h0)                                   # undo the seed's heading
        W[..., 0] += P0[0, 0]
        W[..., 2] += P0[0, 2]
        W = W / self.scale * 100.0
        W[..., 1] += self.floor
        out = np.zeros((len(x), 24, 3))
        out[:, self.s_idx] = W
        for hand, wrist, elbow in ((22, 20, 18), (23, 21, 19)):        # SMPL hand ends: extend the forearm
            out[:, hand] = out[:, wrist] + 0.2 * (out[:, wrist] - out[:, elbow])
        return out
