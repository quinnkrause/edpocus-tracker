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


def _bin_to_gray(n):
    return n ^ (n >> 1)


def _gray_to_bin(g):
    n = g
    g >>= 1
    while g:
        n ^= g
        g >>= 1
    return n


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


class Engine:
    def __init__(self, settings, source, projector=None, server=None):
        self.S, self.src, self.proj, self.server = settings, source, projector, server
        self.body = Body()
        self.det = geom.make_detector()
        self.fine = geom.make_fine_detector()
        self.board = geom.make_board()
        self.board_det = cv2.aruco.CharucoDetector(self.board)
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
        self._load_camera()
        self.running = False

    # ------------------------------------------------------------ settings
    def _load_camera(self):
        S = self.S
        K = S.arr("K"); dist = S.arr("dist")
        if K is None:
            K = default_K(S["camera_width"], S["camera_height"], S["fov_diag_deg"])
            dist = np.zeros(5)
        ref_map = S.ref_map()
        cube_frames = geom.cube_frames(S["cube_mm"], S["cube_marker_mm"])
        tip = np.array(S["tip"], float)
        reg = S.arr("registration")
        pT = S.arr("proj_T")
        proj_cal = None if pT is None else (S.arr("proj_K"), S.arr("proj_dist"), pT)
        with self.lock:
            self.K, self.dist = K, dist
            self.ref_map = ref_map
            self.cube_frames = cube_frames
            self.tip = tip
            self.T_body_ref = reg
            self.proj_cal = proj_cal

    def calibrated(self):
        return self.S.get("K") is not None

    def _scale_K_to(self, w, h, K_cur):
        """Use the calibration at whatever resolution the camera delivers."""
        cs = self.S.get("calib_size")
        if cs and (cs[0] != w or cs[1] != h) and self.S.get("K") is not None:
            K = self.S.arr("K").copy(); sx, sy = w / cs[0], h / cs[1]
            K[0] *= sx; K[1] *= sy; return K
        if self.S.get("K") is None and (abs(K_cur[0, 2] * 2 - w) > 2 or abs(K_cur[1, 2] * 2 - h) > 2):
            return default_K(w, h, self.S["fov_diag_deg"])
        return K_cur

    # ------------------------------------------------------------ per frame
    def step(self):
        """Grab the newest frame and process it. Returns True when a new frame was processed."""
        frame, stamp, count = self.src.latest()
        if frame is None or count == self.frame_count:
            return False
        h, w = frame.shape[:2]
        with self.lock:
            K_cur, dist = self.K, self.dist
            ref_map, cube_frames, tip = self.ref_map, self.cube_frames, self.tip
            T_body_ref = self.T_body_ref
            T_cam_ref, ref_seen = self.T_cam_ref, self.ref_seen
            T_cam_cube, cube_seen = self.T_cam_cube, self.cube_seen
            btn, btn_until = self.btn, self._btn_until
        K = self._scale_K_to(w, h, K_cur)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        obs = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                obs[int(i)] = c.reshape(4, 2)
            groups = [list(CUBE_IDS)] + [[i] for i in obs if i not in CUBE_IDS and i < 50]
            obs = geom.refine_in_crops(gray, obs, groups, self.fine)
        now = time.time()
        # reference (mannequin tiles)
        T_ref = None
        ref_rms, ref_n = None, 0
        if ref_map:
            r = geom.solve_set({i: c for i, c in obs.items() if i in ref_map}, ref_map, self.S["ref_marker_mm"],
                               K, dist, T_cam_ref)
            ref_rms, ref_n = (r[1], r[2]) if r else (None, 0)
            if r and r[1] < 8.0 and (r[2] >= 2 or r[1] < 2.0):
                T_ref = r[0]
        if T_ref is not None:
            T_cam_ref, ref_seen = T_ref, now
        elif T_cam_ref is not None and now - ref_seen > 5.0:
            T_cam_ref = None               # held 5 s while hidden (camera and mannequin assumed still)
        # probe cube
        cube_obs = {i: c for i, c in obs.items() if i in cube_frames}
        prev = T_cam_cube if now - cube_seen < 0.25 else None
        r = geom.solve_set(cube_obs, cube_frames, self.S["cube_marker_mm"], K, dist, prev)
        cube_n = len(cube_obs)
        T_cube = r[0] if (r and r[1] < 4.0) else None
        if T_cube is not None and r[2] == 1 and r[3] > 6.0:
            # One face, two mirror-image fits: follow the branch that continues the last good pose; with no recent
            # pose to follow, wait for a view that shows two faces.
            if prev is None or geom.rot_angle_deg(prev[:3, :3], T_cube[:3, :3]) > 15:
                T_cube = None
        if T_cube is not None:
            T_cam_cube, cube_seen = T_cube, now
        cube_ok = T_cube is not None
        # probe in the reference frame (or the camera frame before the markers are mapped)
        tip_ref = R_rc = None
        if cube_ok:
            T_base = T_cam_ref if T_cam_ref is not None else (np.eye(4) if not ref_map else None)
            if T_base is not None:
                T_rc = geom.T_inv(T_base) @ T_cube
                tip_ref = geom.apply(T_rc, tip[None])[0]
                R_rc = T_rc[:3, :3]
        msg = {"t": "lost"}
        if tip_ref is not None and T_body_ref is not None and T_cam_ref is not None:
            Rb, _ = geom.split_scale(T_body_ref)
            O = geom.apply(T_body_ref, tip_ref[None])[0]
            d = Rb @ R_rc @ np.array([0, -1.0, 0])
            l = Rb @ R_rc @ np.array([1.0, 0, 0])
            msg = {"t": "pose", "O": [round(float(v), 2) for v in O], "d": [round(float(v), 5) for v in d],
                   "l": [round(float(v), 5) for v in l]}
            if btn and now < btn_until:
                msg["btn"] = btn
        self._fps_n += 1
        fps = self.fps
        if now - self._fps_t > 1.0:
            fps = self._fps_n / (now - self._fps_t); self._fps_n = 0; self._fps_t = now
        with self.lock:
            self.K = K
            self.T_cam_ref, self.ref_seen = T_cam_ref, ref_seen
            self.T_cam_cube, self.cube_seen = T_cam_cube, cube_seen
            self.ref_rms, self.ref_n, self.cube_n = ref_rms, ref_n, cube_n
            self.fps = fps
            self.frame, self.frame_count, self.frame_time = frame, count, stamp
            self.gray = gray
            self.obs, self.tip_ref, self.R_ref_cube, self.msg = obs, tip_ref, R_rc, msg
            if self.task is not None:
                self._task_frames.append((now, gray, obs, tip_ref, R_rc, T_cube, T_cam_ref if T_ref is not None else None))
                if len(self._task_frames) > 400:
                    self._task_frames = self._task_frames[-400:]
        if self.server:
            self.server.send(msg)
        return True

    def press(self, b):
        with self.lock:
            self.btn, self._btn_until = b, time.time() + 0.35

    def run_thread(self):
        self.running = True

        def loop():
            while self.running:
                if not self.step():
                    time.sleep(0.003)
        threading.Thread(target=loop, daemon=True).start()

    # ------------------------------------------------------------ tasks (generators driven by tick())
    def start(self, name, gen):
        with self.lock:
            self._task_frames = []
        self.task, self.task_name, self.status, self.progress = gen, name, "", 0.0
        self._wait_until = 0.0

    def cancel(self):
        self.task = None; self.task_name = None; self.status = "Stopped"; self.progress = 0.0
        if self.proj:
            self.proj.overlay = None

    def tick(self):
        """Advance the running task; render the projector. Call ~30 times a second from the UI thread."""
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
            self.proj.show(self.proj.overlay if self.proj.overlay is not None else self.render_projection())

    def frames_since(self, t):
        with self.lock:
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
        if not np.isfinite(rms) or rms >= 0.8:
            self.status = "Camera calibration rejected (%.2f px >= 0.80 px): hold the board still and try again" % rms
            self.progress = 0.0
            return
        self.S.update(K=K, dist=dist.ravel()[:5], calib_size=[w, h], calib_rms=float(rms),
                      map_stale=bool(self.S.get("ref_map")),
                      reg_stale=self.S.get("registration") is not None,
                      proj_stale=self.S.get("proj_T") is not None)
        self.S.save()
        self._load_camera()
        self.status = "Camera calibrated: %.2f px" % rms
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
        self.S.update(ref_map={str(i): T for i, T in ref_map.items()}, map_stale=False,
                      registration=None, reg_rms=None, reg_scale=None, reg_stale=False, touches={})
        self.S.save(); self._load_camera()
        with self.lock:
            self.T_cam_ref = None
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
        self.S.update(tip=tip, tip_rms=rms, touches={}, registration=None, reg_rms=None, reg_scale=None, reg_stale=False)
        self.S.save(); self._load_camera()
        self.status = "Tip %.0f mm from the cube, %.1f mm spread. Touch the four landmarks again" % (np.linalg.norm(tip), rms)
        self.progress = 1.0

    def use_printed_probe(self):
        """The 3D printed probe: 40 mm cube, 32 mm markers, scanning face 130 mm below the cube centre."""
        self.S.update(tip=np.array([0.0, -130.0, 0.0]), tip_rms=0.0, cube_mm=40.0, cube_marker_mm=32.0,
                      touches={}, registration=None, reg_rms=None, reg_scale=None, reg_stale=False)      # touches used the old tip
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
        if not np.isfinite(rms) or not np.isfinite(s) or not (0.5 <= s <= 2.0) or rms > 30.0:
            self.status = "Registration rejected (%.1f mm, scale %.2f): check landmarks and try again" % (rms, s)
            self.S.save()
            return None
        self.S.update(registration=T, reg_rms=rms, reg_scale=s, reg_stale=False); self.S.save(); self._load_camera()
        warn = " — WARNING: check setup (>8 mm or scale outside 0.85..1.15)" if (rms > 8.0 or not (0.85 <= s <= 1.15)) else ""
        self.status = "Registered: %.1f mm (scale %.2f). " % (rms, s) + ", ".join(
            "%s %.0f" % (dict(LANDMARKS)[n], e) for n, e in zip(names, per)) + warn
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
        if not np.isfinite(rms) or not np.isfinite(s) or not (0.5 <= s <= 2.0) or rms > 25.0:
            self.status = "Surface fit rejected (%.1f mm, scale %.2f): kept previous registration" % (rms, s)
            self.progress = 0.0
            return
        self.S.update(registration=T, reg_rms=rms, reg_scale=s, reg_stale=False); self.S.save(); self._load_camera()
        warn = " — WARNING: check setup (>8 mm or scale outside 0.85..1.15)" if (rms > 8.0 or not (0.85 <= s <= 1.15)) else ""
        self.status = "Surface fit: %.1f mm over %d points (scale %.2f)%s" % (rms, len(pts), s, warn)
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
            m = np.array([(_bin_to_gray(k + 1) >> b) & 1 for k in range(len(dots))], bool)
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
        # Group decoded blobs by dot index; a dot straddling a black/white ChArUco edge can split into
        # nearby fragments (merge them by intensity-weighted centroid), whereas distant collisions are decode errors.
        by_idx = {}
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
            base_val = float(wgt.mean())
            if base_val < 1e-3:
                continue
            wsum = float(wgt.sum())
            cx, cy = float((xs * wgt).sum() / wsum), float((ys * wgt).sum() / wsum)
            gray_code = 0
            ambiguous = False
            for b, im in enumerate(bits):
                ratio = float(np.clip(im - black, 0, 255)[ys, xs].mean()) / base_val
                if 0.35 < ratio < 0.65:
                    ambiguous = True
                    break
                gray_code |= int(ratio >= 0.65) << b
            if ambiguous:
                continue
            idx = _gray_to_bin(gray_code) - 1
            if idx < 0 or idx >= len(dots):
                continue
            by_idx.setdefault(idx, []).append((cx, cy, wsum))
        Xs, uvs = [], []
        for idx, blobs in by_idx.items():
            # Reject if blobs sharing the same ID are far apart (true bit-decode collision)
            if len(blobs) > 1:
                pts2 = np.array([[b[0], b[1]] for b in blobs])
                if np.max(np.linalg.norm(pts2 - pts2[0], axis=1)) > 25.0:
                    continue
            tot_w = sum(b[2] for b in blobs)
            cx = sum(b[0] * b[2] for b in blobs) / tot_w
            cy = sum(b[1] * b[2] for b in blobs) / tot_w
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
        pw, ph = self.proj.size()
        K, dist, T, rms = geom.fit_projector(X, uv, (pw, ph), free_centre=len(self.proj_poses) >= 6,
                                             free_k1=len(self.proj_poses) >= 6)
        if not np.isfinite(rms) or rms > 12.0 or not (0.2 * pw < K[0, 0] < 10.0 * pw):
            self.status = "Projector calibration rejected (%.1f px): hold the board still and recapture" % rms
            return None
        self.S.update(proj_K=K, proj_dist=dist, proj_T=T, proj_size=[pw, ph], proj_rms=rms, proj_stale=False); self.S.save()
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
        with self.lock:
            proj_cal, T_cam_ref, T_body_ref = self.proj_cal, self.T_cam_ref, self.T_body_ref
            tip_ref, R_ref_cube = self.tip_ref, self.R_ref_cube
        if proj_cal is None or T_cam_ref is None:
            return img
        Kp, dp, T_pc = proj_cal
        T_p_ref = T_pc @ T_cam_ref
        rv = cv2.Rodrigues(T_p_ref[:3, :3])[0]; tv = T_p_ref[:3, 3]

        def proj_ref(P):
            pr, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 3), rv, tv, Kp, dp)
            return pr.reshape(-1, 2)
        if T_body_ref is not None:
            T_ref_body = np.linalg.inv(T_body_ref)
            if show.get("organs") or show.get("lungs"):
                pts = geom.apply(T_ref_body, self.body.organ_pts)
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
            if show.get("landmarks"):
                for n, _ in LANDMARKS:
                    p = proj_ref(geom.apply(T_ref_body, self.body.lm[n][None]))[0]
                    cv2.circle(img, tuple(np.round(p).astype(int)), 14, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(img, tuple(np.round(p).astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if show.get("probe") and tip_ref is not None and R_ref_cube is not None:
            l = R_ref_cube @ np.array([1.0, 0, 0])
            P = np.array([tip_ref, tip_ref + 25 * l, tip_ref - 25 * l])
            q = np.round(proj_ref(P)).astype(int)
            cv2.line(img, tuple(q[1]), tuple(q[2]), (80, 255, 80), 4, cv2.LINE_AA)
            cv2.circle(img, tuple(q[1]), 7, (80, 255, 80), -1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------ camera view overlay
    def overlay(self, frame):
        out = frame.copy()
        with self.lock:
            obs, T_ref, T_cube = dict(self.obs), self.T_cam_ref, self.T_cam_cube
            K, dist, ref_map, tip = self.K, self.dist, self.ref_map, self.tip
            cube_seen, ref_seen = self.cube_seen, self.ref_seen
        for i, c in obs.items():
            col = (0, 170, 255) if i in CUBE_IDS else ((200, 200, 60) if (ref_map and i in ref_map) else (160, 160, 160))
            cv2.polylines(out, [c.astype(np.int32)], True, col, 3, cv2.LINE_AA)
        if T_cube is not None and time.time() - cube_seen < 0.3:
            tip_pt = geom.apply(T_cube, tip[None])
            p, _ = cv2.projectPoints(tip_pt, np.zeros(3), np.zeros(3), K, dist)
            p = tuple(np.round(p.reshape(2)).astype(int))
            cv2.drawMarker(out, p, (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
        if T_ref is not None and ref_map and time.time() - ref_seen < 0.5:
            for i, F in ref_map.items():          # the mapped tiles, as the reference pose places them
                c = geom.corners_in(T_ref @ F, self.S["ref_marker_mm"])
                p, _ = cv2.projectPoints(c, np.zeros(3), np.zeros(3), K, dist)
                cv2.polylines(out, [np.round(p.reshape(-1, 2)).astype(np.int32)], True, (90, 230, 120), 1, cv2.LINE_AA)
        return out
