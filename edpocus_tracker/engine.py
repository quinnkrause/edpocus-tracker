"""Tracking engine: marker detection, reference + probe poses, calibration tasks, projection and the trainer feed."""
import threading
import time

import cv2
import numpy as np

from . import geom
from .config import asset

LANDMARKS = [("sternal_notch", "Sternal notch"), ("xiphoid", "Xiphoid"), ("asis_r", "Right ASIS"), ("asis_l", "Left ASIS")]
CUBE_IDS = (10, 11, 12, 13, 14)


def default_K(w, h, fov_diag):
    f = 0.5 * np.hypot(w, h) / np.tan(np.radians(fov_diag) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


class Body:
    def __init__(self):
        z = np.load(asset("body.npz"))
        self.lm = {str(n): p.astype(float) for n, p in zip(z["landmark_names"], z["landmarks"])}
        self.organ_pts = z["organ_pts"].astype(np.float64)
        self.organ_id = z["organ_id"]
        self.organ_names = [str(n) for n in z["organ_names"]]
        self.organ_colors = z["organ_colors"]
        self.skin_pts = z["skin_pts"].astype(np.float64)
        self.skin_nrm = z["skin_nrm"].astype(np.float64)


class ProbeModel:
    """The printed probe's shape: cross-sections in the cube frame. Its outline in a picture is the union of the
    hulls of neighbouring sections."""
    def __init__(self):
        z = np.load(asset("probe.npz"))
        self.rings = z["rings"].astype(np.float64)

    def _project_rings(self, T_cam_cube, K, dist, scale=1.0):
        n, m, _ = self.rings.shape
        P = geom.apply(T_cam_cube, self.rings.reshape(-1, 3))
        if P[:, 2].min() < 50:
            return None
        uv = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, dist)[0].reshape(n, m, 2) * scale
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
            return None
        return uv

    def silhouette(self, T_cam_cube, K, dist, shape, scale=1.0):
        mask = np.zeros(shape[:2], np.uint8)
        uv = self._project_rings(T_cam_cube, K, dist, scale)
        if uv is None:
            return mask
        uv = np.round(uv * 16).astype(np.int32)
        for a, b in zip(uv[:-1], uv[1:]):
            cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate([a, b])), 255, cv2.LINE_8, 4)
        return mask

    def outline(self, T_cam_cube, K, dist, shape, scale=1.0):
        """Return external contours of the probe silhouette using a mask sized only to its bounding box."""
        uv = self._project_rings(T_cam_cube, K, dist, scale)
        if uv is None:
            return []
        H, W = shape[:2]
        flat = uv.reshape(-1, 2)
        x0 = max(0, int(np.floor(flat[:, 0].min())) - 2)
        y0 = max(0, int(np.floor(flat[:, 1].min())) - 2)
        x1 = min(W, int(np.ceil(flat[:, 0].max())) + 3)
        y1 = min(H, int(np.ceil(flat[:, 1].max())) + 3)
        if x1 <= x0 or y1 <= y0:
            return []
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        loc = np.round((uv - np.array([x0, y0])) * 16).astype(np.int32)
        for a, b in zip(loc[:-1], loc[1:]):
            cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate([a, b])), 255, cv2.LINE_8, 4)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        off = np.array([[[x0, y0]]], dtype=np.int32)
        return [c + off for c in cs]


class Engine:
    def __init__(self, settings, source, projector=None, server=None):
        self.S, self.src, self.proj, self.server = settings, source, projector, server
        self.body = Body()
        self.probe_model = ProbeModel()
        self.det = geom.make_detector()
        self.fine = geom.make_fine_detector()
        self.roi_det = geom.make_roi_detector()
        self.board = geom.make_board()
        self.board_det = geom.make_board_detector(self.board)
        self.lock = threading.Lock()
        self.frame = None; self.frame_count = -1; self.frame_time = 0.0
        self.obs = {}; self.T_cam_ref = None; self.T_cam_cube = None; self.ref_seen = 0.0; self.cube_seen = 0.0
        self.tip_ref = None; self.R_ref_cube = None; self.msg = {"t": "lost"}
        self.fps = 0.0; self._fps_t = time.time(); self._fps_n = 0
        self.task = None; self.task_name = None; self.status = ""; self.progress = 0.0
        self._wait_until = 0.0; self._task_frames = []
        self.btn = None; self._btn_until = 0.0
        self.ref_rms, self.ref_n, self.cube_n = None, 0, 0
        self.calib_views = []; self.proj_poses = []
        self.sweep = []
        self._since_full = 99; self._tiles = {}; self._tiles_dirty = True; self._turn = 0; self._cube_box = None; self.step_ms = 0.0
        self.luma = 0.0; self.sharpness = 0.0; self._qual_n = 0
        self._organ_key = None; self._organ_layer = None
        self._proj_key = None; self._proj_overlay_id = None
        self._load_camera()
        self.running = False

    # ------------------------------------------------------------ settings
    def _load_camera(self):
        S = self.S
        self.K = S.arr("K"); self.dist = S.arr("dist")
        if self.K is None:
            self.K = default_K(S["camera_width"], S["camera_height"], S["fov_diag_deg"])
            self.dist = np.zeros(5)
        self.ref_map = S.ref_map()
        self.cube_frames = geom.cube_frames(S["cube_mm"], S["cube_marker_mm"])
        self.tip = np.array(S["tip"], float)
        reg = S.arr("registration")
        self.T_body_ref = reg
        pT = S.arr("proj_T")
        self.proj_cal = None if pT is None else (S.arr("proj_K"), S.arr("proj_dist"), pT)

    def calibrated(self):
        return self.S.get("K") is not None

    def _scale_K_to(self, w, h):
        """Use the calibration at whatever resolution the camera delivers."""
        cs = self.S.get("calib_size")
        if cs and (cs[0] != w or cs[1] != h) and self.S.get("K") is not None:
            K = self.S.arr("K").copy(); sx, sy = w / cs[0], h / cs[1]
            K[0] *= sx; K[1] *= sy; return K
        if self.S.get("K") is None and (abs(self.K[0, 2] * 2 - w) > 2 or abs(self.K[1, 2] * 2 - h) > 2):
            return default_K(w, h, self.S["fov_diag_deg"])
        return self.K

    # ------------------------------------------------------------ per frame
    def step(self):
        """Grab the newest frame and process it. Returns True when a new frame was processed."""
        frame, stamp, count = self.src.latest()
        if frame is None or count == self.frame_count:
            return False
        h, w = frame.shape[:2]
        self.K = self._scale_K_to(w, h)
        t_in = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._qual_n += 1
        if self._qual_n % 10 == 1:
            sw = 320
            sh = max(1, int(round(h * sw / w)))
            small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_NEAREST)
            self.luma = float(small.mean())
            self.sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())
        skip_det = self.task_name in ("cal", "proj")
        obs = {} if skip_det else self._detect(gray)
        now = time.time()
        # reference (mannequin tiles)
        T_ref = None
        if not skip_det and self.ref_map:
            if self._tiles_dirty or self.T_cam_ref is None:
                r = geom.solve_set({i: c for i, c in obs.items() if i in self.ref_map}, self.ref_map, self.S["ref_marker_mm"],
                                   self.K, self.dist, self.T_cam_ref)
                self.ref_rms, self.ref_n = (r[1], r[2]) if r else (None, 0)
                if r and r[1] < 8.0 and (r[2] >= 2 or r[1] < 2.0):
                    T_ref = r[0]
                self._tiles_dirty = False
            else:
                T_ref = self.T_cam_ref
        if T_ref is not None:
            self.T_cam_ref, self.ref_seen = T_ref, now
        elif not skip_det and self.T_cam_ref is not None and now - self.ref_seen > 5.0:
            self.T_cam_ref = None               # held 5 s while hidden (camera and mannequin assumed still)
        # probe cube
        cube_obs = {} if skip_det else {i: c for i, c in obs.items() if i in self.cube_frames}
        prev = self.T_cam_cube if now - self.cube_seen < 0.25 else None
        r = None if skip_det else geom.solve_set(cube_obs, self.cube_frames, self.S["cube_marker_mm"], self.K, self.dist, prev)
        self.cube_n = len(cube_obs)
        T_cube = r[0] if (r and r[1] < 4.0) else None
        if T_cube is not None and r[2] == 1 and r[3] > 6.0:
            # One face, two mirror-image fits: follow the branch that continues the last good pose; with no recent
            # pose to follow, wait for a view that shows two faces.
            if prev is None or geom.rot_angle_deg(prev[:3, :3], T_cube[:3, :3]) > 15:
                T_cube = None
        if T_cube is not None:
            self.T_cam_cube, self.cube_seen = T_cube, now
        cube_ok = T_cube is not None
        # probe in the reference frame (or the camera frame before the markers are mapped)
        tip_ref = R_rc = None
        if cube_ok:
            T_base = self.T_cam_ref if self.T_cam_ref is not None else (np.eye(4) if not self.ref_map else None)
            if T_base is not None:
                T_rc = geom.T_inv(T_base) @ T_cube
                tip_ref = geom.apply(T_rc, self.tip[None])[0]
                R_rc = T_rc[:3, :3]
        msg = {"t": "lost"}
        if tip_ref is not None and self.T_body_ref is not None and self.T_cam_ref is not None:
            Rb, _ = geom.split_scale(self.T_body_ref)
            O = geom.apply(self.T_body_ref, tip_ref[None])[0]
            d = Rb @ R_rc @ np.array([0, -1.0, 0])
            l = Rb @ R_rc @ np.array([1.0, 0, 0])
            msg = {"t": "pose", "O": [round(float(v), 2) for v in O], "d": [round(float(v), 5) for v in d],
                   "l": [round(float(v), 5) for v in l]}
            if self.btn and now < self._btn_until:
                msg["btn"] = self.btn
        with self.lock:
            self.frame, self.frame_count, self.frame_time = frame, count, stamp
            self.gray = gray
            self.obs, self.tip_ref, self.R_ref_cube, self.msg = obs, tip_ref, R_rc, msg
        if self.server:
            self.server.send(msg)
        self.step_ms += 0.1 * ((time.perf_counter() - t_in) * 1e3 - self.step_ms)
        self._fps_n += 1
        if now - self._fps_t > 1.0:
            self.fps = self._fps_n / (now - self._fps_t); self._fps_n = 0; self._fps_t = now
        if self.task is not None:
            self._task_frames.append((now, gray, obs, tip_ref, R_rc, T_cube, self.T_cam_ref if T_ref is not None else None))
            if len(self._task_frames) > 400:
                self._task_frames = self._task_frames[-400:]
        return True

    FULL_EVERY = 24         # periodic tile refresh roughly once a second while the probe is being followed

    def _check_tile_crop(self, gray, tid, coarse_c):
        pts = coarse_c
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        m = 0.45 * max(x1 - x0, y1 - y0) + 12
        found = geom.find_in_window(gray, (x0 - m, y0 - m, x1 + m, y1 + m), self.roi_det, enhance=True, allowed_ids={tid})
        return found.get(tid)

    def _detect(self, gray):
        """Markers in this frame. The probe is located fast in a window around its last position with roi_det
        (~1 ms) and refined in a tight crop with AprilTag (~2.3 ms). Stationary mannequin tiles are spot-checked
        one every 3rd frame with roi_det (~1 ms) and only re-refined when moved. Periodic refreshes scan tiles
        at 0.5x scale; full-resolution full-frame search runs for re-acquisition and marker mapping."""
        box = self._cube_box
        if box is not None and self.task_name != "map":
            c0 = geom.find_in_window(gray, box, self.roi_det, enhance=True, allowed_ids=CUBE_IDS)
            if c0:
                cube = geom.refine_in_crops(gray, c0, [list(CUBE_IDS)], self.fine, margin=0.2)
                cube = {i: c for i, c in cube.items() if i in CUBE_IDS}
                self._follow(cube)
                if self._since_full < self.FULL_EVERY - 1 and (self._tiles or not self.ref_map):
                    self._since_full += 1
                    if self._tiles and self._since_full % 3 == 0:
                        tids = sorted(self._tiles)
                        tid = tids[self._turn % len(tids)]
                        self._turn += 1
                        old_coarse, _ = self._tiles[tid]
                        checked = self._check_tile_crop(gray, tid, old_coarse)
                        if checked is None or np.abs(checked - old_coarse).max() > 1.2:
                            kept = {}
                            for i in tids:
                                oc, ore = self._tiles[i]
                                nc = checked if i == tid else self._check_tile_crop(gray, i, oc)
                                if nc is not None:
                                    if np.abs(nc - oc).max() > 1.2:
                                        rc = geom.refine_in_crops(gray, {i: nc}, [[i]], self.fine, margin=0.2)[i]
                                        kept[i] = (nc, rc)
                                    else:
                                        kept[i] = (oc, ore)
                            self._tiles = kept
                            self._tiles_dirty = True
                            if len(kept) < 2 and self.ref_map:
                                self._since_full = self.FULL_EVERY
                    return {**{i: t[1] for i, t in self._tiles.items()}, **cube}
                # Periodic refresh while probe stayed locked in ROI: scan tiles at 0.5x scale for speed/denoising
                self._since_full = 0
                small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                corners, ids, _ = self.det.detectMarkers(small)
                coarse = {} if ids is None else {int(i): (c.reshape(4, 2) + 0.5) * 2.0 - 0.5 for c, i in zip(corners, ids.ravel())}
                tiles = {i: c for i, c in coarse.items() if i not in CUBE_IDS and i < 50}
                self._update_tiles(gray, tiles, refine_all=False, move_thresh=1.5)
                self._tiles_dirty = True
                return {**{i: c for i, c in coarse.items() if i >= 50}, **{i: t[1] for i, t in self._tiles.items()}, **cube}
        # Re-acquisition (probe lost or jumped) or marker mapping: full-res full-frame search
        self._since_full = 0
        corners, ids, _ = self.det.detectMarkers(gray)
        coarse = {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}
        cube = {i: c for i, c in coarse.items() if i in CUBE_IDS}
        if cube:
            cube = geom.refine_in_crops(gray, cube, [list(CUBE_IDS)], self.fine, margin=0.2)
            cube = {i: c for i, c in cube.items() if i in CUBE_IDS}
        tiles = {i: c for i, c in coarse.items() if i not in CUBE_IDS and i < 50}
        self._update_tiles(gray, tiles, refine_all=(self.task_name == "map"), move_thresh=0.7)
        self._tiles_dirty = True
        self._follow(cube)
        return {**{i: c for i, c in coarse.items() if i >= 50}, **{i: t[1] for i, t in self._tiles.items()}, **cube}

    def _update_tiles(self, gray, tiles, refine_all=False, move_thresh=0.7):
        ids = sorted(tiles)
        new = {}
        for i in ids:
            old = self._tiles.get(i)
            moved = old is None or np.abs(tiles[i] - old[0]).max() > move_thresh
            if refine_all or moved:
                c = geom.refine_in_crops(gray, {i: tiles[i]}, [[i]], self.fine, margin=0.2)[i]
                new[i] = (tiles[i], c)
            else:
                new[i] = old
        self._tiles = new

    def _follow(self, cube):
        """Window for the next frame: around the probe, moved on by its last step, wider the faster it goes."""
        if not cube:
            self._cube_box = None; self._cube_mid = None
            return
        P = np.concatenate(list(cube.values())); lo, hi = P.min(0), P.max(0)
        mid = (lo + hi) / 2; last = getattr(self, "_cube_mid", None)
        v = np.clip(mid - last, -120.0, 120.0) if last is not None else np.zeros(2)
        self._cube_mid = mid
        m = max(0.8 * float((hi - lo).max()) + 18.0, 40.0) + np.abs(v)
        self._cube_box = (*(lo + v - m), *(hi + v + m))

    def press(self, b):
        self.btn, self._btn_until = b, time.time() + 0.35

    def run_thread(self):
        self.running = True

        def loop():
            while self.running:
                if not self.step():
                    if hasattr(self.src, "wait_next"):
                        self.src.wait_next(self.frame_count, 0.05)
                    else:
                        time.sleep(0.003)
        threading.Thread(target=loop, daemon=True).start()

    # ------------------------------------------------------------ tasks (generators driven by tick())
    def start(self, name, gen):
        self.task, self.task_name, self.status, self.progress = gen, name, "", 0.0
        self._task_frames = []; self._wait_until = 0.0

    def cancel(self):
        self.task = None; self.task_name = None; self.status = "Stopped"; self.progress = 0.0
        if self.proj:
            self.proj.overlay = None

    def tick(self):
        """Advance the running task; render the projector when a new frame, show toggle, or overlay arrives."""
        if self.task is not None and time.time() >= self._wait_until:
            try:
                req = next(self.task)
                if isinstance(req, (int, float)):
                    self._wait_until = time.time() + req
            except StopIteration:
                self.task = None; self.task_name = None
            except Exception as e:
                self.task = None; self.task_name = None; self.status = "Error: %s" % e
                if self.proj:
                    self.proj.overlay = None
        if self.proj and self.proj.is_open():
            if self.proj.overlay is not None:
                ov_id = id(self.proj.overlay)
                if ov_id != self._proj_overlay_id:
                    self._proj_overlay_id = ov_id
                    self._proj_key = None
                    self.proj.show(self.proj.overlay)
            else:
                self._proj_overlay_id = None
                key = (self.frame_count, tuple(sorted(self.S["show"].items())))
                if key != self._proj_key:
                    self._proj_key = key
                    self.proj.show(self.render_projection())

    def frames_since(self, t):
        return [f for f in self._task_frames if f[0] >= t]

    # --- camera calibration with the ChArUco board
    def task_camera_calibration(self, target=18):
        self.calib_views = []
        last = []; prev_pts = {}
        t0 = time.time()
        while len(self.calib_views) < target:
            fr = self.frames_since(t0)
            if fr:
                now, gray, *_ = fr[-1]
                t0 = now + 1e-6
                cc, ci, mc, mi = self.board_det.detectBoard(gray)
                still = False
                if ci is not None and len(ci) >= 12:
                    cur = {int(i): p for i, p in zip(ci.ravel(), cc.reshape(-1, 2))}
                    common = [i for i in cur if i in prev_pts]
                    if len(common) >= 8:
                        move = np.mean([np.linalg.norm(cur[i] - prev_pts[i]) for i in common])
                        still = move < 1.0
                    prev_pts = cur
                else:
                    prev_pts = {}
                if still:
                    obj, img = self.board.matchImagePoints(cc, ci)
                    c = img.reshape(-1, 2)
                    sig = np.array([c[:, 0].mean(), c[:, 1].mean(), c[:, 0].std(), c[:, 1].std()])
                    if all(np.abs(sig - s).max() > 25 for s in last):
                        self.calib_views.append((obj.astype(np.float32), img.astype(np.float32)))
                        last.append(sig)
            self.status = "Calibration board views %d / %d: hold the board still at each new angle" % (len(self.calib_views), target)
            self.progress = len(self.calib_views) / target
            yield 0.05
        h, w = gray.shape
        objs = [o for o, _ in self.calib_views]; imgs = [i for _, i in self.calib_views]
        rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, (w, h), None, None,
                                                 flags=cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)
        self.S.update(K=K, dist=dist.ravel()[:5], calib_size=[w, h], calib_rms=float(rms)); self.S.save()
        self._load_camera()
        self.status = "Camera calibrated: %.2f px" % rms + ("" if rms < 0.8 else ": high. Calibrate again, holding the board still, then Map markers again")
        self.progress = 1.0

    # --- mannequin markers
    def task_map_markers(self, seconds=2.0):
        t0 = time.time()
        self.status = "Hold still"
        yield seconds
        fr = [f for f in self.frames_since(t0)]
        acc = {}
        for _, _, obs, *_ in fr:
            for i, c in obs.items():
                if i not in CUBE_IDS and i < 50:
                    acc.setdefault(i, []).append(c)
        ids = sorted(i for i, cs in acc.items() if len(cs) >= max(3, len(fr) // 3))
        if len(ids) < 3:
            self.status = "Only %d mannequin markers in view: need 3 or more" % len(ids)
            return
        L = self.S["ref_marker_mm"]
        poses, alts = {}, {}
        for i in ids:
            c = np.median(np.array(acc[i]), 0).reshape(-1, 1, 2)
            n, rv, tv, err = cv2.solvePnPGeneric(geom.marker_local(L), c, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            cands = sorted([(geom.reproj_rms(geom.marker_local(L), c, r, t, self.K, self.dist), geom.rvec_T(r, t)) for r, t in zip(rv, tv)],
                           key=lambda x: x[0])
            poses[i] = cands[0][1]; alts[i] = cands
        # ambiguous tiles: pick the branch whose normal agrees with the confident ones
        conf = [poses[i][:3, 2] for i in ids if len(alts[i]) < 2 or alts[i][1][0] > 1.8 * alts[i][0][0] + 0.05]
        if conf:
            nm = np.mean(conf, 0); nm /= np.linalg.norm(nm)
            for i in ids:
                if len(alts[i]) == 2 and alts[i][1][0] <= 1.8 * alts[i][0][0] + 0.05:
                    poses[i] = max(alts[i], key=lambda x: x[1][:3, 2] @ nm)[1]
        ref_map = {i: poses[i] for i in ids}        # reference frame = the camera frame at mapping time
        self.S["ref_map"] = {str(i): T for i, T in ref_map.items()}
        self.S["registration"] = None; self.S["touches"] = {}
        self.S.save(); self._load_camera(); self.T_cam_ref = None
        self.status = "Mapped %d markers (%s)" % (len(ids), ", ".join(map(str, ids)))
        self.progress = 1.0

    # --- probe tip (pivot)
    def task_pivot(self, seconds=10.0):
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.progress = (time.time() - t0) / seconds
            self.status = "Pivot: keep the tip still, swing the pen"
            yield 0.1
        Ts = []
        for now, _, _, _, _, T_cube, T_ref in self.frames_since(t0):
            if T_cube is None:
                continue
            base = T_ref if T_ref is not None else (np.eye(4) if not self.ref_map else None)
            if base is None:
                continue
            Ts.append(geom.T_inv(base) @ T_cube)
        if len(Ts) < 20:
            self.status = "Only %d probe poses seen: try again" % len(Ts); return
        R0 = Ts[0][:3, :3]
        spread = max(geom.rot_angle_deg(R0, T[:3, :3]) for T in Ts)
        if spread < 20:
            self.status = "Swing the pen further (%.0f° seen, need 20°)" % spread; return
        tip, piv, rms = geom.pivot(Ts)
        # drop outliers once
        res = np.array([np.linalg.norm(geom.apply(T, tip[None])[0] - piv) for T in Ts])
        keep = res < max(3 * np.median(res), 2.0)
        if keep.sum() >= 15:
            tip, piv, rms = geom.pivot([T for T, k in zip(Ts, keep) if k])
        if rms > 5.0:                                # a bad swing must not overwrite a good tip
            self.status = "Tip moved while swinging (%.0f mm spread): not saved, try again" % rms; return
        self.S.update(tip=tip, tip_rms=rms, probe="pen"); self.S.save(); self._load_camera()
        self.status = "Tip %.0f mm from the cube, %.1f mm spread" % (np.linalg.norm(tip), rms)
        self.progress = 1.0

    def use_printed_probe(self):
        """The 3D printed probe: 40 mm cube, 32 mm markers, scanning face 130 mm below the cube centre."""
        self.S.update(tip=np.array([0.0, -130.0, 0.0]), tip_rms=None, probe="printed", cube_mm=40.0, cube_marker_mm=32.0,
                      touches={}, registration=None, reg_rms=None, reg_scale=None)      # touches used the old tip
        self.S.save(); self._load_camera()
        self.status = "Printed probe set: 130 mm. Touch the four landmarks again"

    # --- registration
    def task_touch(self, name, seconds=1.0):
        t_start = time.time()
        while True:
            t0 = time.time()
            yield seconds
            pts = [f[3] for f in self.frames_since(t0) if f[3] is not None]
            if len(pts) >= 5:
                P = np.array(pts)
                if np.linalg.norm(P.std(0)) < 2.5:
                    break
                self.status = "Hold the tip still"
            else:
                self.status = "Probe not seen"
            if time.time() - t_start > 15:
                self.status = "Gave up: probe not seen or moving"; return
        p = np.median(P, 0)
        touches = dict(self.S.get("touches") or {}); touches[name] = p
        self.S["touches"] = touches
        self.fit_landmarks()
        self.progress = 1.0

    def fit_landmarks(self):
        touches = {k: np.array(v) for k, v in (self.S.get("touches") or {}).items() if k in self.body.lm}
        if len(touches) < 3:
            self.status = "%d of 4 landmarks" % len(touches); self.S.save(); return None
        names = list(touches)
        src = np.array([touches[n] for n in names]); dst = np.array([self.body.lm[n] for n in names])
        T, s, rms = geom.umeyama(src, dst, scale=len(names) >= 4)
        if len(names) == 3:
            T, s, rms = geom.umeyama(src, dst, scale=False)
        per = np.linalg.norm(geom.apply(T, src) - dst, axis=1)
        self.S.update(registration=T, reg_rms=rms, reg_scale=s); self.S.save(); self._load_camera()
        self.status = "Registered: %.1f mm (scale %.2f). " % (rms, s) + ", ".join(
            "%s %.0f" % (dict(LANDMARKS)[n], e) for n, e in zip(names, per))
        return rms

    def task_sweep(self, seconds=20.0):
        if self.T_body_ref is None:
            self.status = "Touch the landmarks first"; return
        t0 = time.time(); pts = []
        while time.time() - t0 < seconds:
            for f in self.frames_since(max(t0, time.time() - 0.2)):
                if f[3] is not None and (not pts or np.linalg.norm(pts[-1] - f[3]) > 4):
                    pts.append(f[3])
            self.progress = (time.time() - t0) / seconds
            self.status = "Glide the tip over the chest and abdomen: %d points" % len(pts)
            yield 0.1
        if len(pts) < 40:
            self.status = "Only %d points: sweep more of the surface" % len(pts); return
        touches = {k: np.array(v) for k, v in (self.S.get("touches") or {}).items() if k in self.body.lm}
        names = list(touches)
        src = np.array([touches[n] for n in names]) if names else None
        dst = np.array([self.body.lm[n] for n in names]) if names else None
        T, rms = geom.refine_surface(self.T_body_ref, np.array(pts), self.body.skin_pts, self.body.skin_nrm, src, dst)
        _, s = geom.split_scale(T)
        self.S.update(registration=T, reg_rms=rms, reg_scale=s); self.S.save(); self._load_camera()
        self.status = "Surface fit: %.1f mm over %d points (scale %.2f)" % (rms, len(pts), s)
        self.progress = 1.0

    # --- projector calibration (board under the projector; several tilts)
    def _dots(self, size, nx=24, ny=14):
        w, h = size
        xs = np.linspace(0.08, 0.92, nx) * w; ys = np.linspace(0.08, 0.92, ny) * h
        return np.array([(x, y) for y in ys for x in xs])

    def _pattern(self, size, dots, mask=None, r=None):
        w, h = size; r = r or max(4, int(h / 110))
        img = np.zeros((h, w, 3), np.uint8)
        for k, (x, y) in enumerate(dots):
            if mask is None or mask[k]:
                cv2.circle(img, (int(round(x)), int(round(y))), r, (255, 255, 255), -1, cv2.LINE_AA)
        return img

    def _grab(self, delay=0.45, n=3):
        t0 = time.time() + delay
        yield delay
        while len(self.frames_since(t0)) < n:
            yield 0.03
        g = [f[1].astype(np.float32) for f in self.frames_since(t0)[:n]]
        self._grabbed = np.mean(g, 0)

    def task_projector_pose(self):
        if not self.proj or not self.proj.is_open():
            self.status = "Open the projector first"; return
        size = self.proj.size()
        dots = self._dots(size)
        nb = int(np.ceil(np.log2(len(dots) + 1)))
        self.proj.overlay = np.zeros((size[1], size[0], 3), np.uint8)
        self.status = "Projector calibration: hold the board still"
        yield from self._grab(); black = self._grabbed
        cc, ci, _, _ = self.board_det.detectBoard(black.astype(np.uint8))
        if ci is None or len(ci) < 10:
            self.proj.overlay = None; self.status = "Calibration board not seen"; return
        obj, img = self.board.matchImagePoints(cc, ci)
        ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.dist)
        T_cb = geom.rvec_T(rv, tv)
        self.proj.overlay = self._pattern(size, dots)
        yield from self._grab(); allimg = self._grabbed
        bits = []
        for b in range(nb):
            m = np.array([((k + 1) >> b) & 1 for k in range(len(dots))], bool)
            self.proj.overlay = self._pattern(size, dots, m)
            yield from self._grab(); bits.append(self._grabbed)
            self.progress = (b + 1) / nb
        self.proj.overlay = None
        # board outline in the image
        bw, bh = self.board.getChessboardSize(); sq = self.board.getSquareLength()
        quad = geom.apply(T_cb, np.array([[0, 0, 0], [bw * sq, 0, 0], [bw * sq, bh * sq, 0], [0, bh * sq, 0]], float))
        qi, _ = cv2.projectPoints(quad, np.zeros(3), np.zeros(3), self.K, self.dist)
        poly = qi.reshape(-1, 2).astype(np.float32)
        diff = np.clip(allimg - black, 0, 255)
        thr = max(25.0, 0.4 * np.percentile(diff, 99.9))
        n, lab, stats, cents = cv2.connectedComponentsWithStats((diff > thr).astype(np.uint8))
        Xs, uvs = [], []
        n_plane = T_cb[:3, 2]; p0 = T_cb[:3, 3]
        for k in range(1, n):
            a = stats[k, cv2.CC_STAT_AREA]
            if a < 4 or a > 4000:
                continue
            cx, cy = cents[k]
            if cv2.pointPolygonTest(poly, (float(cx), float(cy)), True) < 6:
                continue
            m = lab == k
            ys, xs = np.nonzero(m); wgt = diff[ys, xs]
            cx, cy = (xs * wgt).sum() / wgt.sum(), (ys * wgt).sum() / wgt.sum()
            code = 0
            for b, im in enumerate(bits):
                on = np.clip(im - black, 0, 255)[ys, xs].mean() > 0.5 * diff[ys, xs].mean()
                code |= int(on) << b
            idx = code - 1
            if idx < 0 or idx >= len(dots):
                continue
            ray = cv2.undistortPoints(np.array([[[cx, cy]]], np.float64), self.K, self.dist).reshape(2)
            ray = np.array([ray[0], ray[1], 1.0])
            s = (n_plane @ p0) / (n_plane @ ray)
            Xs.append(ray * s); uvs.append(dots[idx])
        if len(Xs) < 8:
            self.status = "Only %d projected dots found on the board: move the board under the light" % len(Xs); return
        self.proj_poses.append((np.array(Xs), np.array(uvs), T_cb[:3, 2].copy()))
        self.status = "Board %d: %d dots. Move and tilt the board to another part of the light (4 or more)" % (len(self.proj_poses), len(Xs))
        self.progress = 1.0

    def solve_projector(self):
        if len(self.proj_poses) < 4:
            self.status = "Need 4 board positions (%d so far)" % len(self.proj_poses); return None
        normals = np.array([p[2] for p in self.proj_poses])
        tilt = max(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))) for a in normals for b in normals)
        if tilt < 10:
            self.status = "Board poses too similar: tilt the board 15° or more between captures"; return None
        X = np.vstack([p[0] for p in self.proj_poses]); uv = np.vstack([p[1] for p in self.proj_poses])
        K, dist, T, rms = geom.fit_projector(X, uv, self.proj.size(), free_centre=len(self.proj_poses) >= 6,
                                             free_k1=len(self.proj_poses) >= 6)
        self.S.update(proj_K=K, proj_dist=dist, proj_T=T, proj_size=list(self.proj.size()), proj_rms=rms); self.S.save()
        self._load_camera()
        self.status = "Projector calibrated: %.1f px over %d dots" % (rms, len(X))
        return rms

    # ------------------------------------------------------------ projection
    def render_projection(self):
        w, h = self.proj.size()
        img = np.zeros((h, w, 3), np.uint8)
        show = self.S["show"]
        if show.get("grid"):
            for x in range(0, w, 80):
                cv2.line(img, (x, 0), (x, h), (90, 90, 90), 1)
            for y in range(0, h, 80):
                cv2.line(img, (0, y), (w, y), (90, 90, 90), 1)
            cv2.rectangle(img, (2, 2), (w - 3, h - 3), (255, 255, 255), 3)
        if self.proj_cal is None or self.T_cam_ref is None:
            return img
        Kp, dp, T_pc = self.proj_cal
        T_p_ref = T_pc @ self.T_cam_ref
        rv = cv2.Rodrigues(T_p_ref[:3, :3])[0]; tv = T_p_ref[:3, 3]

        def proj_ref(P):
            pr, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 3), rv, tv, Kp, dp)
            return pr.reshape(-1, 2)
        if self.T_body_ref is not None:
            T_ref_body = np.linalg.inv(self.T_body_ref)
            if show.get("organs") or show.get("lungs"):
                # redrawn only when the mannequin has moved on the skin by about a pixel: faster, and the light holds still
                probe_pts = proj_ref(geom.apply(T_ref_body, np.array([self.body.lm[n] for n, _ in LANDMARKS])))
                key = (bool(show.get("organs")), bool(show.get("lungs")), w, h)
                old = self._organ_key
                if old is None or old[0] != key or np.abs(old[1] - probe_pts).max() > 1.2:
                    self._organ_layer = self._draw_organs(np.zeros((h, w, 3), np.uint8), geom.apply(T_ref_body, self.body.organ_pts), proj_ref, show)
                    self._organ_key = (key, probe_pts)
                if show.get("grid"):
                    m = self._organ_layer.any(-1); img[m] = self._organ_layer[m]
                else:
                    img = self._organ_layer.copy()
            if show.get("landmarks"):
                for n, _ in LANDMARKS:
                    p = proj_ref(geom.apply(T_ref_body, self.body.lm[n][None]))[0]
                    cv2.circle(img, tuple(np.round(p).astype(int)), 14, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(img, tuple(np.round(p).astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if show.get("probe") and self.tip_ref is not None and self.R_ref_cube is not None:
            l = self.R_ref_cube @ np.array([1.0, 0, 0])
            P = np.array([self.tip_ref, self.tip_ref + 25 * l, self.tip_ref - 25 * l])
            q = np.round(proj_ref(P)).astype(int)
            cv2.line(img, tuple(q[1]), tuple(q[2]), (80, 255, 80), 4, cv2.LINE_AA)
            cv2.circle(img, tuple(q[1]), 7, (80, 255, 80), -1, cv2.LINE_AA)
        return img

    def _draw_organs(self, img, pts, proj_ref, show):
        h, w = img.shape[:2]
        uv = proj_ref(pts)
        sc = 0.5
        for k, name in enumerate(self.body.organ_names):
            if name == "lung" and not show.get("lungs"):
                continue
            if name != "lung" and not show.get("organs"):
                continue
            m = self.body.organ_id == k
            u = np.round(uv[m] * sc).astype(int)
            ok = (u[:, 0] >= 0) & (u[:, 0] < int(w * sc)) & (u[:, 1] >= 0) & (u[:, 1] < int(h * sc))
            if ok.sum() < 3:
                continue
            mask = np.zeros((int(h * sc), int(w * sc)), np.uint8)
            mask[u[ok, 1], u[ok, 0]] = 255
            mask = cv2.morphologyEx(cv2.dilate(mask, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            col = tuple(int(c) for c in self.body.organ_colors[k])          # stored as BGR
            cs = [(c / sc).astype(np.int32) for c in cs if cv2.contourArea(c) > 20]
            dim = tuple(int(c * 0.22) for c in col)
            cv2.drawContours(img, cs, -1, dim, -1)
            cv2.drawContours(img, cs, -1, col, 3, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------ camera view overlay
    def overlay(self, frame, scale=1.0):
        """The camera picture with what the tracker sees, drawn at display size."""
        out = frame.copy() if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        with self.lock:
            obs, T_ref, T_cube = dict(self.obs), self.T_cam_ref, self.T_cam_cube
        z3 = np.zeros(3); t = max(1, int(round(3 * scale)))

        def px(P):
            return np.round(cv2.projectPoints(P, z3, z3, self.K, self.dist)[0].reshape(-1, 2) * scale).astype(np.int32)
        for i, c in obs.items():
            col = (0, 170, 255) if i in CUBE_IDS else ((200, 200, 60) if (self.ref_map and i in self.ref_map) else (160, 160, 160))
            cv2.polylines(out, [np.round(c * scale).astype(np.int32)], True, col, t, cv2.LINE_AA)
        if T_cube is not None and time.time() - self.cube_seen < 0.3:
            if self.S["probe"] == "printed":
                cs = self.probe_model.outline(T_cube, self.K, self.dist, out.shape, scale)
                if cs:
                    cv2.drawContours(out, cs, -1, (120, 255, 80), max(1, t - 1), cv2.LINE_AA)
            cv2.drawMarker(out, tuple(int(v) for v in px(geom.apply(T_cube, self.tip[None]))[0]), (0, 255, 0), cv2.MARKER_CROSS, int(40 * scale), t)
        if T_ref is not None and self.ref_map and time.time() - self.ref_seen < 0.5:
            for i, F in self.ref_map.items():          # the mapped tiles, as the reference pose places them
                cv2.polylines(out, [px(geom.corners_in(T_ref @ F, self.S["ref_marker_mm"]))], True, (90, 230, 120), 1, cv2.LINE_AA)
        return out
