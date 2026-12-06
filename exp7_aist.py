"""Experiment 7: real dance video seen only through circular holes at the joints.

    ./scripts/fetch_aist.sh                 # once: AIST++ cameras + 3D keypoints (Ballet Jazz)
    uv run python exp7_aist.py              # then open http://localhost:8080

AIST++ 3D keypoints (COCO-17, 60 fps) are projected into one AIST Dance DB camera. Around each
joint a disc of the video is cut out; the disc is pasted at a position noised like a diffusion
forward process, x_tau = sqrt(abar) x0 + sqrt(1 - abar) eps, in body-normalised coordinates, with
tau(f) following the same pulse / ramp / dip schedules as the motion experiments. The view can
track any joint (that joint stays at the canvas centre).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import threading
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import viser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from aist import ANNO_FPS, COCO, FACE, Aist  # noqa: E402
import smpl as smpl_mod  # noqa: E402
from patches import Look, alpha_bar, blank_canvas, coherent_noise, draw_bones, draw_discs, finish, FrameStore  # noqa: E402
from schedule import DipSchedule, PulseSchedule, RampSchedule  # noqa: E402
from viewer_common import CurvePlot, PersistentGui, add_space_toggle  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
VIDEO_W, VIDEO_H, OUT_FPS = 1080, 1350, 30
T = 15.0
PLANE_H = 1.35                      # scene units for the image plane
TRACK = ("hips mid", "fixed", *COCO, *(j for j in smpl_mod.JOINTS if j not in COCO))
SKELETONS = ("COCO-17", "SMPL-24")
# COCO: points 17 (neck) and 18 (pelvis) are virtual, the midpoints of the (noised) shoulders and hips.
# The torso is either the box of shoulders and hips or a spine (pelvis -> neck) with collar / hip lines.
COCO_SKEL = dict(names=COCO, hips=(11, 12), hidden=FACE, virtual=[(5, 6), (11, 12)], head=(0, 1, 2, 3, 4),
                 bones=[(0, 17), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
                        (0, 1), (0, 2), (1, 3), (2, 4)],
                 torso_box=[(5, 6), (5, 11), (6, 12), (11, 12)],
                 torso_spine=[(17, 18), (17, 5), (17, 6), (18, 11), (18, 12)], spine_points=[17, 18])
SMPL_SKEL = dict(names=smpl_mod.JOINTS, hips=(1, 2), hidden=smpl_mod.ENDS, virtual=[], head=(15,),
                 bones=smpl_mod.BONES, torso_box=[], torso_spine=[], spine_points=[])
SMPL_DIR = os.path.join(ROOT, "data/smpl")
# SMPL joints in COCO-17 order (eyes / ears / nose all at the SMPL head joint), to show SMPL with COCO's joints
SMPL_AS_COCO = np.array([15, 15, 15, 15, 15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def main():
    data = Aist(os.path.join(ROOT, ".cache/aist"))
    seqs = data.sequences("gJB")
    if not seqs:
        sys.exit("no AIST++ keypoints found: run ./scripts/fetch_aist.sh")
    default_seq = "gJB_sFM_cAll_d07_mJB2_ch03" if "gJB_sFM_cAll_d07_mJB2_ch03" in seqs else seqs[0]

    server = viser.ViserServer(port=8080)
    server.gui.configure_theme(dark_mode=True)
    server.scene.set_up_direction("+y")

    # ------------------------------------------------------------------ GUI
    smpl_seqs = data.smpl_sequences("gJB")
    smpl_path = smpl_mod.find_model(SMPL_DIR) if os.path.isdir(SMPL_DIR) else None
    smpl_model = smpl_mod.Smpl(smpl_path) if smpl_path else None

    with server.gui.add_folder("Clip"):
        g_skel = server.gui.add_dropdown("skeleton", SKELETONS, initial_value="COCO-17",
                                         hint="COCO-17: AIST++ keypoints (no spine). SMPL-24: AIST++ SMPL fits "
                                              "(pelvis, spine1-3, neck, collars, hands, feet); only some "
                                              "sequences have one, and the list is limited to those.")
        g_smplset = server.gui.add_dropdown("SMPL joints", ("COCO set", "all 24"), initial_value="COCO set",
                                            hint="COCO set: with SMPL-24, show only the joints COCO has (head, "
                                                 "shoulders, elbows, wrists, hips, knees, ankles: 13 with "
                                                 "joints = body) and draw them like COCO (torso box / spine "
                                                 "option). all 24: every SMPL joint and bone.")
        g_seq = server.gui.add_dropdown("sequence", tuple(seqs), initial_value=default_seq,
                                        hint="sBM = basic dance (short loops), sFM = advanced choreography.")
        g_cam = server.gui.add_dropdown("camera", tuple(f"c{k:02d}" for k in range(1, 10)), initial_value="c01")
        g_status = server.gui.add_markdown("")
    with server.gui.add_folder("Motion"):
        g_motion = server.gui.add_dropdown("motion", ("original", "A-MDM from frame"), initial_value="original",
                                           hint="A-MDM from frame: the original plays up to the branch, then the "
                                                "pose is handed to A-MDM (LaFAN1) and the generated motion is "
                                                "shown, still cut from the playing video at the dancer's real "
                                                "joints. Needs skeleton SMPL-24.")
        g_branch = server.gui.add_slider("branch at (s)", 0.1, 60.0, 0.1, 5.0)
        g_gseed = server.gui.add_number("A-MDM seed", 0, step=1)
        g_groot = server.gui.add_dropdown("root motion", ("free", "in place"), initial_value="free",
                                          hint="in place: the generated body turns but does not travel, so it "
                                               "stays on stage instead of walking away from the camera.")
        g_gen = server.gui.add_button("Generate continuation", color="violet")
    with server.gui.add_folder("Playback"):
        g_play = server.gui.add_checkbox("playing", True)
        g_frame = server.gui.add_slider("frame", 0, 1, 1, 0)
        g_speed = server.gui.add_dropdown("speed", ("real (60→30)", "slow ×0.5"), initial_value="real (60→30)",
                                          hint="Source is 60 fps; real speed shows every 2nd frame at 30 fps.")
        g_loop = server.gui.add_checkbox("loop", True)
    with server.gui.add_folder("Schedule  τ(f)"):
        g_stype = server.gui.add_dropdown("type", ("pulses", "ramp", "dip", "none"), initial_value="pulses")
        g_pframes = server.gui.add_text("pulse frames", "", hint="Output frames (30 fps). Empty = evenly spaced.")
        g_pcount = server.gui.add_slider("pulse count", 0, 20, 1, 3)
        g_ppeak = server.gui.add_slider("pulse peak τ", 0.5, T, 0.5, 12.0)
        g_pattack = server.gui.add_slider("pulse attack (fr)", 0, 30, 1, 4)
        g_pdecay = server.gui.add_slider("pulse decay (fr)", 1, 120, 1, 20)
        g_rfade = server.gui.add_slider("ramp in end", 0.0, 0.99, 0.01, 0.2)
        g_rstart = server.gui.add_slider("ramp out start", 0.0, 0.99, 0.01, 0.7)
        g_rpeak = server.gui.add_slider("ramp max τ", 0.5, T, 0.5, T)
        g_rcurve = server.gui.add_dropdown("ramp curve", ("linear", "ease in", "ease out", "ease in-out", "exponential"),
                                           initial_value="ease in")
        g_rpower = server.gui.add_slider("ramp steepness", 0.2, 10.0, 0.1, 2.0)
        g_dhigh = server.gui.add_slider("dip high τ", 0.0, T, 0.5, T)
        g_dlow = server.gui.add_slider("dip low τ", 0.0, T, 0.5, 0.0)
        g_dcenter = server.gui.add_slider("dip center", 0.0, 1.0, 0.01, 0.5)
        g_dwidth = server.gui.add_slider("dip half width (fr)", 5, 1200, 5, 300)
        g_dsharp = server.gui.add_slider("dip sharpness", 1.0, 12.0, 0.5, 4.0)
        g_base = server.gui.add_slider("base τ", 0.0, T, 0.1, 0.0)
        plot = CurvePlot(server)
    with server.gui.add_folder("Noise"):
        g_nscale = server.gui.add_slider("noise scale", 0.0, 4.0, 0.05, 1.0,
                                         hint="ε in units of half the body height (at τ = 15 the discs are "
                                              "scattered around the hips with this spread).")
        g_ncoh = server.gui.add_slider("temporal coherence", 0.0, 0.999, 0.001, 0.9,
                                       hint="AR(1) correlation of ε between output frames (0 = new noise every frame).")
        g_nshrink = server.gui.add_checkbox("shrink √ᾱ", True,
                                            hint="Diffusion forward process: the clean offset is scaled by √ᾱ. "
                                                 "Off: only noise is added.")
        g_seed = server.gui.add_number("seed", 0, step=1)
    with server.gui.add_folder("Discs"):
        g_shape = server.gui.add_dropdown("cut shape", ("discs", "bones", "bones + discs", "bones + head disc"),
                                          initial_value="discs",
                                          hint="discs: a circle at each joint. bones: a capsule along each bone "
                                               "(nose to shoulder midpoint for the head), stretched between its "
                                               "noised end joints. bones + head disc: the head is a circle and "
                                               "has no bone to the neck.")
        g_joints = server.gui.add_dropdown("joints", ("body", "all"), initial_value="body",
                                           hint="body: COCO without eyes / ears, SMPL without the hand and foot "
                                                "end joints (and their bones).")
        g_torso = server.gui.add_dropdown("torso", ("box", "spine"), initial_value="box",
                                          hint="COCO only (SMPL already has a spine). box: shoulders and hips "
                                               "joined in a rectangle. spine: a centre line from the pelvis "
                                               "(hips midpoint) to the neck (shoulders midpoint), with short "
                                               "lines out to the shoulders and hips; discs also at the pelvis "
                                               "and neck.")
        g_radius = server.gui.add_slider("radius (src px)", 4.0, 150.0, 1.0, 30.0,
                                         hint="Disc radius, or half the bone width.")
        g_head = server.gui.add_slider("face size ×", 0.5, 5.0, 0.05, 1.0,
                                       hint="Radius / width multiplier for the head: COCO nose, eyes, ears and "
                                            "their bones; SMPL head joint and the neck-head bone.")
        g_feather = server.gui.add_slider("soft edge (px)", 0.0, 40.0, 0.5, 2.0)
        g_zoom = server.gui.add_slider("zoom", 0.5, 6.0, 0.05, 2.0, hint="Output px per source px.")
        g_bg = server.gui.add_rgb("background", (0, 0, 0))
        g_pick = server.gui.add_button("eyedropper: pick background from video",
                                       hint="Shows the whole (unnoised) video frame; click a spot to use its "
                                            "colour as the background. Click the button again to cancel.")
        g_gray = server.gui.add_checkbox("grayscale", False)
        g_depth = server.gui.add_checkbox("near on top", True, hint="Discs nearer to the camera are drawn last.")
    with server.gui.add_folder("Tracking"):
        g_track = server.gui.add_dropdown("track", TRACK, initial_value="hips mid",
                                          hint="This point (unnoised) stays at the canvas centre. fixed: the clip's "
                                               "mean hips position.")
        g_tsmooth = server.gui.add_slider("smoothing (fr)", 0.0, 30.0, 0.5, 0.0, hint="Gaussian σ; 0 = exact.")
        g_tflat = server.gui.add_checkbox("ignore height", False,
                                          hint="Follow the tracked point horizontally only; its height on screen "
                                               "is held at the clip average, so jumps and drops show.")
    with server.gui.add_folder("Export"):
        g_xstart = server.gui.add_slider("start (s)", 0.0, 60.0, 0.1, 0.0)
        g_xlen = server.gui.add_slider("length (s, 0 = to end)", 0.0, 60.0, 0.5, 0.0)
        g_export = server.gui.add_button("Export MP4 (1080x1350)", color="green")
        g_resetgui = server.gui.add_button("reset panel to defaults")
        g_fit = server.gui.add_button("fit view")
    add_space_toggle(server)

    persisted = {k: v for k, v in locals().items()
                 if k.startswith("g_") and k not in ("g_play", "g_frame")
                 and type(v).__name__ in ("GuiSliderHandle", "GuiCheckboxHandle", "GuiDropdownHandle",
                                          "GuiNumberHandle", "GuiRgbHandle", "GuiTextHandle")}
    pstate = PersistentGui(os.path.join(ROOT, ".cache/gui_state/exp7.json"), persisted)
    pstate.restore()
    pstate.start_saving()
    g_resetgui.on_click(lambda _: (pstate.reset(), setattr(g_status, "content", "panel state cleared; restart to apply")))

    groups = {"pulses": (g_pframes, g_pcount, g_ppeak, g_pattack, g_pdecay),
              "ramp": (g_rfade, g_rstart, g_rpeak, g_rcurve, g_rpower),
              "dip": (g_dhigh, g_dlow, g_dcenter, g_dwidth, g_dsharp)}

    def sched_visibility(_=None):
        for k, hs in groups.items():
            for h in hs:
                h.visible = g_stype.value == k
        g_base.visible = g_stype.value in ("pulses", "ramp")
    g_stype.on_update(sched_visibility)
    sched_visibility()

    # ------------------------------------------------------------------ clip state
    st: dict = {"clip": None, "tau": None, "eps": None, "anchor": None, "picking": False, "was_playing": False}
    lock = threading.RLock()

    def set_status(msg: str):
        g_status.content = msg

    def load_clip(_=None):
        seq, cam_name = g_seq.value, g_cam.value
        key = (seq, cam_name, g_skel.value, g_smplset.value)
        with lock:
            if st.get("loading") == key:                          # duplicate trigger for the same clip
                return
            st["loading"] = key
        set_status(f"loading {seq} / {cam_name} …")
        X = data.keypoints3d(seq)
        cam = data.camera(seq, cam_name)
        uv, depth = data.project(X, cam)
        crop_uv = uv
        skel = COCO_SKEL
        Xs = None
        if g_skel.value == "SMPL-24":
            if smpl_model is None:
                set_status("SMPL-24 needs the SMPL model in data/smpl/ (showing COCO-17)")
                time.sleep(1.5)
            elif seq not in smpl_seqs:
                set_status(f"{seq} has no SMPL fit (showing COCO-17)")
                time.sleep(1.5)
            else:
                Xs = data.smpl_joints(seq, smpl_model)[:len(X)]
                uv_s, depth_s = data.project(Xs, cam)
                crop_uv = np.concatenate([uv[:len(uv_s)], uv_s], axis=1)    # crops cover both skeletons
                uv, depth, skel = uv_s, depth_s, SMPL_SKEL
                if g_smplset.value == "COCO set":
                    uv, depth, skel = uv_s[:, SMPL_AS_COCO], depth_s[:, SMPL_AS_COCO], COCO_SKEL
        try:
            path = data.video_path(seq, cam_name, progress=lambda p: set_status(f"downloading video {p:.0%}"))
        except Exception as e:                                           # noqa: BLE001
            set_status(f"video download failed: {e}")
            st["loading"] = None
            return
        with lock:
            if st["clip"] is not None:
                st["clip"]["store"].stop()
            hips = uv[:, list(skel["hips"])].mean(1)
            height = np.median(crop_uv[..., 1].max(1) - crop_uv[..., 1].min(1))
            box: list[FrameStore] = []

            def progress(p):
                n = box[0].n if box else len(uv)
                set_status(f"{seq} / {cam_name}: {n} frames ({n / ANNO_FPS:.1f} s), decoded {p:.0%}")
                if box and box[0].done:
                    g_frame.max = n - 1
            store = FrameStore(path, crop_uv, on_progress=progress)
            box.append(store)
            st["clip"] = dict(seq=seq, cam=cam_name, uv=uv, depth=depth, hips=hips, scale=0.5 * height,
                              store=store, skel=skel, X3=Xs, camera=cam,
                              jmap=SMPL_AS_COCO if Xs is not None and skel is COCO_SKEL else None)
            g_branch.max = max(round(len(uv) / ANNO_FPS - 0.5, 1), 0.2)
            g_frame.max = store.n - 1
            g_frame.value = min(g_frame.value, store.n - 1)
            g_xstart.max = round(len(uv) / ANNO_FPS, 1)
            g_xlen.max = round(len(uv) / ANNO_FPS, 1)
        rebuild()

    def step() -> int:
        return 2 if g_speed.value.startswith("real") else 1

    def schedule():
        if g_stype.value == "pulses":
            return PulseSchedule(frames=g_pframes.value, count=int(g_pcount.value), peak=g_ppeak.value,
                                 attack=int(g_pattack.value), decay=int(g_pdecay.value), base=g_base.value)
        if g_stype.value == "ramp":
            return RampSchedule(fade_in=g_rfade.value, start=g_rstart.value, peak=g_rpeak.value, base=g_base.value,
                                curve=g_rcurve.value, power=g_rpower.value)
        if g_stype.value == "dip":
            return DipSchedule(high=g_dhigh.value, low=g_dlow.value, center=g_dcenter.value,
                               half_width=g_dwidth.value, sharpness=g_dsharp.value)
        return None

    def display_motion(c: dict):
        """Points the cut discs / bones are pasted at (before noise): the clip's own joints, or after the
        branch the A-MDM continuation projected into the same camera."""
        gen = st.get("gen")
        st["disp_note"] = ""
        if g_motion.value == "original":
            return c["uv"], c["depth"], c["hips"]
        if c["X3"] is None:
            st["disp_note"] = "A-MDM mode needs skeleton SMPL-24 (and a sequence with an SMPL fit)"
            return c["uv"], c["depth"], c["hips"]
        if gen is None or gen["seq"] != c["seq"]:
            st["disp_note"] = "A-MDM: press Generate continuation"
            return c["uv"], c["depth"], c["hips"]
        f0, n_src = gen["f0"], len(c["uv"])
        W = st["cont"].to_world(gen["feats"], f0, in_place=g_groot.value == "in place")
        key = np.concatenate([c["X3"][f0][None], W])            # at source frames f0, f0+2, f0+4, ...
        X = c["X3"][:n_src].copy()
        idx = np.arange(f0, n_src)
        kf = np.minimum((idx - f0) / 2.0, len(key) - 1)
        k0 = np.floor(kf).astype(int)
        k1 = np.minimum(k0 + 1, len(key) - 1)
        w = (kf - k0)[:, None, None]
        X[f0:] = (1 - w) * key[k0] + w * key[k1]
        if c["jmap"] is not None:
            X = X[:, c["jmap"]]
        uv, depth = data.project(X, c["camera"])
        return uv, depth, uv[:, list(c["skel"]["hips"])].mean(1)

    def rebuild(_=None):
        """Recompute tau per source frame, noise and the tracking anchor."""
        with lock:
            c = st["clip"]
            if c is None:
                return
            d_uv, d_depth, d_hips = display_motion(c)
            st["disp"] = (d_uv, d_depth, d_hips)
            if st["disp_note"]:
                set_status(st["disp_note"])
            n_src, s = len(c["uv"]), step()
            n_out = (n_src + s - 1) // s
            sch = schedule()
            lv = sch.levels(n_out) if sch is not None else np.zeros(n_out)
            st["tau"] = np.repeat(lv, s)[:n_src]
            eps = coherent_noise(n_out, (c["uv"].shape[1], 2), float(g_ncoh.value), int(g_seed.value))
            st["eps"] = np.repeat(eps, s, axis=0)[:n_src]
            t = g_track.value
            if t == "fixed":
                anchor = np.repeat(d_hips.mean(0, keepdims=True), n_src, 0)
            elif t == "hips mid":
                anchor = d_hips.copy()
            elif t in c["skel"]["names"]:
                anchor = d_uv[:, c["skel"]["names"].index(t)].copy()
            else:
                set_status(f"{t} is not in {g_skel.value if c['skel'] is SMPL_SKEL else 'COCO-17'}: tracking hips mid")
                anchor = d_hips.copy()
            sig = g_tsmooth.value * s                           # output frames -> source frames
            if sig > 0:
                from scipy.ndimage import gaussian_filter1d
                anchor = gaussian_filter1d(anchor, sig, axis=0, mode="nearest")
            if g_tflat.value:
                anchor[:, 1] = anchor[:, 1].mean()
            st["anchor"] = anchor
            plot.set_values(lv, vmax=T)

    for h in (g_stype, g_pframes, g_pcount, g_ppeak, g_pattack, g_pdecay, g_rfade, g_rstart, g_rpeak, g_rcurve,
              g_rpower, g_dhigh, g_dlow, g_dcenter, g_dwidth, g_dsharp, g_base, g_ncoh, g_seed, g_track, g_tsmooth, g_tflat,
              g_speed, g_motion, g_groot):
        h.on_update(rebuild)

    @g_gen.on_click
    def _(_):
        c = st["clip"]
        if c is None or c["X3"] is None:
            set_status("Generate needs skeleton SMPL-24 (and a sequence with an SMPL fit)")
            return
        g_gen.disabled = True

        def work():
            try:
                if st.get("cont") is None:
                    set_status("loading A-MDM …")
                    from amdm_continue import Continuer
                    st["cont"] = Continuer()
                cont = st["cont"]
                cont.setup(c["X3"])
                st["busy"] = True                                  # pause redraws: they slow the model 4x
                n_src = len(c["uv"])
                f0 = int(np.clip(g_branch.value * ANNO_FPS, 4, n_src - 4))
                n = (n_src - 1 - f0) // 2
                seed = int(g_gseed.value)
                t0 = time.time()
                feats = cont.generate_feats(f0, n, seed,
                                            progress=lambda p: set_status(f"A-MDM: generating {p:.0%} of {n} frames"))
                with lock:
                    st["gen"] = dict(seq=c["seq"], f0=f0, seed=seed, feats=feats)
                if g_motion.value == "original":
                    g_motion.value = "A-MDM from frame"           # triggers rebuild
                else:
                    rebuild()
                set_status(f"A-MDM: {n} frames from {f0 / ANNO_FPS:.1f} s in {time.time() - t0:.0f} s")
            except Exception as e:                                # noqa: BLE001
                set_status(f"A-MDM failed: {e}")
                raise
            finally:
                st["busy"] = False
                g_gen.disabled = False
        threading.Thread(target=work, daemon=True).start()
    def seq_options():
        """Limit the sequence list to SMPL-fitted ones for SMPL-24 (keeping the selection when possible)."""
        opts = smpl_seqs if g_skel.value == "SMPL-24" and smpl_seqs and smpl_model is not None else seqs
        old = g_seq.value
        g_seq.options = tuple(opts)
        g_seq.value = old if old in opts else next((q for q in opts if "_sFM_" in q), opts[0])

    def start_load(_=None):
        threading.Thread(target=load_clip, daemon=True).start()

    def on_skel(_):
        seq_options()
        start_load()

    seq_options()
    g_seq.on_update(start_load)
    g_skel.on_update(on_skel)
    g_smplset.on_update(lambda _: start_load() if g_skel.value == "SMPL-24" else None)
    g_cam.on_update(lambda _: threading.Thread(target=load_clip, daemon=True).start())

    def look() -> Look:
        return Look(VIDEO_W, VIDEO_H, radius=g_radius.value, feather=g_feather.value, zoom=g_zoom.value,
                    background=tuple(int(v) for v in g_bg.value), grayscale=g_gray.value,
                    depth_order=g_depth.value)

    def frame_image(i: int) -> np.ndarray | None:
        with lock:
            c = st["clip"]
            if c is None or st["tau"] is None:
                return None
            got = c["store"].get(i)
            if got is None:
                return None
            crop, origin = got
            if st["picking"]:                                     # whole crop, aligned like the discs
                z = g_zoom.value
                M = np.array([[1 / z, 0, st["anchor"][i][0] - origin[0] - VIDEO_W / 2 / z],
                              [0, 1 / z, st["anchor"][i][1] - origin[1] - VIDEO_H / 2 / z]])
                lk = look()
                img = cv2.warpAffine(crop, M, (VIDEO_W, VIDEO_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=tuple(float(v) for v in lk.background[::-1]))
                return finish(img.astype(np.float32), lk)
            sk = c["skel"]
            full = g_joints.value.startswith("all")
            nj = c["uv"].shape[1]
            keep = np.array([j for j in range(nj) if full or j not in sk["hidden"]])
            src = c["uv"][i]                                          # cut at the dancer's real joints
            d_uv, d_depth, d_hips = st["disp"]
            center, scale = d_hips[i], c["scale"]
            ab = float(alpha_bar(st["tau"][i], T))
            y0 = (d_uv[i] - center) / scale
            k = np.sqrt(ab) if g_nshrink.value else 1.0
            y = k * y0 + np.sqrt(1 - ab) * g_nscale.value * st["eps"][i]
            pos = center + scale * y                                  # noised source-px position
            dst = np.array([VIDEO_W / 2, VIDEO_H / 2]) + g_zoom.value * (pos - st["anchor"][i])
            depth = d_depth[i]
            lk = look()
            canvas = blank_canvas(lk)
            ext = lambda a: np.concatenate([a] + [a[list(v)].mean(0, keepdims=True) for v in sk["virtual"]])
            src_e, dst_e, depth_e = ext(src), ext(dst), ext(depth)
            spine = g_torso.value == "spine"
            head, hs = set(sk["head"]), float(g_head.value)
            head_disc = g_shape.value == "bones + head disc"
            if g_shape.value.startswith("bones"):
                bones = [(a, b) for a, b in sk["bones"] + sk["torso_spine" if spine else "torso_box"]
                         if (full or (a not in sk["hidden"] and b not in sk["hidden"]))
                         and not (head_disc and (a in head or b in head))]
                bscale = np.array([hs if (a in head or b in head) else 1.0 for a, b in bones])
                draw_bones(canvas, crop, origin, src_e, dst_e, bones, depth_e, lk, bscale)
            if g_shape.value.endswith("discs") or head_disc:
                idx = list(keep) + (sk["spine_points"] if spine else [])
                if head_disc:
                    idx = [j for j in idx if j in head]
                dscale = np.array([hs if j in head else 1.0 for j in idx])
                draw_discs(canvas, crop, origin, src_e[idx], dst_e[idx], depth_e[idx], lk, dscale)
            return finish(canvas, lk)

    # ------------------------------------------------------------------ view
    blank = np.zeros((VIDEO_H // 4, VIDEO_W // 4, 3), np.uint8)
    plane = server.scene.add_image("/frame", blank, PLANE_H * VIDEO_W / VIDEO_H, PLANE_H, format="jpeg",
                                   jpeg_quality=90, cast_shadow=False, receive_shadow=False)

    def fit(client: viser.ClientHandle):
        fov = np.deg2rad(40.0)
        client.camera.fov = fov
        client.camera.up_direction = (0.0, 1.0, 0.0)
        client.camera.look_at = (0.0, 0.0, 0.0)
        client.camera.position = (0.0, 0.0, 1.08 * PLANE_H / 2 / np.tan(fov / 2))

    fov0 = np.deg2rad(40.0)
    server.initial_camera.fov = fov0
    server.initial_camera.up = (0.0, 1.0, 0.0)
    server.initial_camera.look_at = (0.0, 0.0, 0.0)
    server.initial_camera.position = (0.0, 0.0, 1.08 * PLANE_H / 2 / np.tan(fov0 / 2))
    g_fit.on_click(lambda e: [fit(c) for c in server.get_clients().values()])

    # 2D only: zoom and pan stay; an orbit snaps the camera back to the last straight-on view
    @server.on_client_connect
    def _(client: viser.ClientHandle):
        good = {"look_at": np.zeros(3), "dist": 1.08 * PLANE_H / 2 / np.tan(fov0 / 2)}

        @client.camera.on_update
        def _(cam):
            look_at, pos = np.asarray(cam.look_at, float), np.asarray(cam.position, float)
            off = pos - look_at
            dist = float(np.linalg.norm(off))
            if dist > 1e-9 and off[2] / dist > 1 - 1e-4 and abs(look_at[2]) < 1e-3:
                good["look_at"], good["dist"] = look_at, dist       # straight on: pan / zoom are fine
                return
            la, d = good["look_at"], good["dist"]
            with client.atomic():
                cam.up_direction = (0.0, 1.0, 0.0)
                cam.look_at = (la[0], la[1], 0.0)
                cam.position = (la[0], la[1], d)

    def end_pick():
        st["picking"] = False
        server.scene.remove_click_callback()
        g_pick.label = "eyedropper: pick background from video"
        g_play.value = st["was_playing"]

    def on_pick(ev):
        o, d = np.asarray(ev.ray_origin), np.asarray(ev.ray_direction)
        if abs(d[2]) < 1e-9:
            return
        x, y, _ = o - o[2] / d[2] * d                             # hit on the image plane z = 0
        u = (x / (PLANE_H * VIDEO_W / VIDEO_H) + 0.5) * VIDEO_W
        v = (0.5 - y / PLANE_H) * VIDEO_H
        with lock:
            c = st["clip"]
            i = int(g_frame.value)
            got = c["store"].get(i) if c is not None else None
            if got is None or not (0 <= u < VIDEO_W and 0 <= v < VIDEO_H):
                set_status("eyedropper: click inside the frame")
                return
            crop, origin = got
            p = st["anchor"][i] + (np.array([u, v]) - [VIDEO_W / 2, VIDEO_H / 2]) / g_zoom.value - origin
            px, py = int(round(p[0])), int(round(p[1]))
            h, w = crop.shape[:2]
            if not (0 <= px < w and 0 <= py < h):
                set_status("eyedropper: that spot is outside the decoded area")
                return
            box = crop[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3].reshape(-1, 3)
            b, g, r = np.median(box, axis=0)
            g_bg.value = (int(r), int(g), int(b))
            set_status(f"background ← rgb({int(r)}, {int(g)}, {int(b)})")
        end_pick()

    @g_pick.on_click
    def _(_):
        if st["picking"]:
            end_pick()
            return
        st["picking"], st["was_playing"] = True, g_play.value
        g_play.value = False
        g_pick.label = "cancel eyedropper"
        server.scene.on_click()(on_pick)
        set_status("eyedropper: click a spot in the video")

    def loop():
        while True:
            t0 = time.time()
            c = st["clip"]
            if c is not None and not st.get("busy"):
                i = int(g_frame.value)
                if g_play.value:
                    nxt = i + step()
                    end = c["store"].n
                    if nxt >= end:
                        nxt = 0 if g_loop.value else i
                    if c["store"].crops[nxt] is not None:
                        i = nxt
                        g_frame.value = i
                img = frame_image(i)
                if img is not None:
                    plane.image = img[::-1]     # viser image planes put row 0 at -y
                    plot.set_cursor(i // step())
            time.sleep(max(0.0, 1.0 / OUT_FPS - (time.time() - t0)))

    # ------------------------------------------------------------------ export
    @g_export.on_click
    def _(_):
        c = st["clip"]
        if c is None or not c["store"].done:
            set_status("wait until the video is fully decoded")
            return
        s = step()
        a = int(g_xstart.value * ANNO_FPS)
        n = c["store"].n
        b = n if g_xlen.value <= 0 else min(n, a + int(g_xlen.value * ANNO_FPS))
        os.makedirs(OUT_DIR, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(OUT_DIR, f"exp7_{stamp}.mp4")
        g_export.disabled = True
        writer = imageio.get_writer(path, fps=OUT_FPS, codec="libx264", quality=8, macro_block_size=1)
        frames = range(a - a % s, b, s)
        for k, i in enumerate(frames):
            writer.append_data(frame_image(i))
            if k % 30 == 0:
                set_status(f"exporting {k}/{len(frames)}")
        writer.close()
        meta = {k: (list(v.value) if isinstance(v.value, tuple) else v.value) for k, v in persisted.items()}
        meta.update(source_frames=[a, b], file=os.path.basename(path))
        json.dump(meta, open(path[:-4] + ".json", "w"), indent=1)
        g_export.disabled = False
        set_status(f"saved outputs/{os.path.basename(path)}")

    threading.Thread(target=load_clip, daemon=True).start()
    print("open http://localhost:8080")
    loop()


if __name__ == "__main__":
    main()
