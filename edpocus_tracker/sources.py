"""Frame sources: a real camera (background thread, newest frame wins) and a synthetic camera for tests and demos."""
import threading
import time

import cv2
import numpy as np

from . import geom


def list_cameras(max_index=6):
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(i)
        if cap is not None and cap.isOpened():
            found.append(i)
        if cap is not None:
            cap.release()
    return found


class CameraSource:
    def __init__(self, index=0, width=1920, height=1080, exposure=None):
        self.index, self.want = index, (width, height)
        self.lock = threading.Lock()
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.error = None
        self.running = True
        self.exposure = exposure
        self.info = None; self._mode = None; self.fps = 0.0; self._n = 0; self._t = time.time()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _try(self, api, w, h):
        cap = cv2.VideoCapture(self.index, api)
        if not cap.isOpened():
            return None
        mj = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mj)            # some drivers want the format before the size,
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FOURCC, mj)            # others after it
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        except Exception:
            pass
        self._apply_exposure(cap)
        return cap

    def _measure(self, cap, seconds=1.5):
        t0, n, img = time.time(), 0, None
        while time.time() - t0 < seconds:
            ok, f = cap.read()
            if ok and f is not None:
                n += 1; img = f
        return n / max(time.time() - t0, 1e-3), img

    def _open(self):
        """Pick the fastest way the camera delivers a picture: MJPG at the wanted size through DirectShow, then
        Media Foundation, then 1280 x 720. Only one handle is open at a time (two handles on one webcam can stall
        both); the best mode is then opened again."""
        import os
        w, h = self.want
        tries = ([(cv2.CAP_DSHOW, w, h), (cv2.CAP_MSMF, w, h), (cv2.CAP_DSHOW, 1280, 720)] if os.name == "nt"
                 else [(cv2.CAP_ANY, w, h), (cv2.CAP_ANY, 1280, 720)])
        if self._mode is not None:
            tries = [self._mode]
        best = None
        for mode in tries:
            cap = self._try(*mode)
            if cap is None:
                continue
            fps, img = self._measure(cap)
            if img is not None and fps >= 18:
                self._mode = mode; self.info = (fps, img.shape[1], img.shape[0], mode[0]); return cap
            cap.release(); time.sleep(0.3)
            if img is not None and (best is None or fps > best[0]):
                best = (fps, mode)
        if best is None:
            return None
        self._mode = best[1]
        cap = self._try(*best[1])
        if cap is not None:
            fps, img = self._measure(cap, 0.5)
            if img is not None:
                self.info = (fps, img.shape[1], img.shape[0], best[1][0])
        return cap

    def _apply_exposure(self, cap):
        try:
            if self.exposure is None:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        except Exception:
            pass

    def set_exposure(self, value):
        self.exposure = value
        self._exp_dirty = True

    def _run(self):
        tries = 0
        while self.running:
            cap = self._open()
            if cap is None or not cap.isOpened():
                tries += 1
                self.error = ("Camera %d could not be opened: close other apps that use it (Camera, Zoom, Teams, "
                              "Discord, an older EDPOCUS Tracker window)" % self.index)
                self._mode = None
                time.sleep(2.0); continue
            fails = 0
            while self.running:
                if getattr(self, "_exp_dirty", False):
                    self._exp_dirty = False
                    self._apply_exposure(cap)
                ok, img = cap.read()
                if not ok or img is None:
                    fails += 1
                    if fails > 50:
                        break                      # reopen the camera
                    time.sleep(0.01); continue
                fails = 0
                self.error = None
                self._n += 1
                if time.time() - self._t > 1.0:
                    self.fps = self._n / (time.time() - self._t); self._n = 0; self._t = time.time()
                with self.lock:
                    self.frame, self.stamp, self.count = img, time.time(), self.count + 1
            cap.release()
            if self.running:
                self.fps = 0.0
                self.error = ("Camera %d stopped sending frames, reopening. If this repeats, close other apps that "
                              "use the camera, or unplug it and plug it back in" % self.index)
                self._mode = None
                time.sleep(1.0)

    def latest(self):
        with self.lock:
            return self.frame, self.stamp, self.count

    def close(self):
        self.running = False


# ---------------------------------------------------------------- synthetic camera
def _tile(id_, dictionary, px=240, margin=0.25):
    m = cv2.aruco.generateImageMarker(dictionary, id_, px)
    pad = int(px * margin)
    return cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), 1 + 2 * margin


def look_at(eye, target, up=(0, 0, 1)):
    """camera <- world for an OpenCV camera at eye looking at target; 'up' appears at the top of the image."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float)); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return geom.T_inv(geom.T_of(np.stack([x, y, z], 1), eye))


class SimScene:
    """World frame: table top z = 0, patient supine along +y (head), patient's left = +x, mm. The camera stands at the
    patient's left, 1.25 m up, looking down at the chest about 30 degrees from vertical, so the cube shows two faces.
    Poses handed to the engine are in the camera frame; the reference frame is the camera frame at mapping time."""

    def __init__(self, width=1920, height=1080, fov_diag=70.0, seed=1, eye=(520, -80, 1250), target=(0, -80, 180)):
        self.size = (width, height)
        f = 0.5 * np.hypot(width, height) / np.tan(np.radians(fov_diag) / 2)
        self.K = np.array([[f, 0, width / 2 - 3.5], [0, f, height / 2 + 2.0], [0, 0, 1]])
        self.dist = np.zeros(5)                 # the renderer warps flat quads, so it can only model a distortion-free lens
        self.rng = np.random.default_rng(seed)
        self.ref_mm, self.cube_mm, self.cube_marker = 60.0, 40.0, 32.0
        self.T_cam_world = look_at(eye, target, up=(0, 1, 0))

        def tile_W(x, y, z, tx=0, ty=0, yaw=0):
            R = cv2.Rodrigues(np.radians([tx, ty, 0]))[0] @ cv2.Rodrigues(np.array([0, 0, np.radians(yaw)]))[0]
            return geom.T_of(R, [x, y, z])          # marker z = up
        self.tiles_world = {0: tile_W(40, 200, 205, 4, 3, 2), 1: tile_W(-170, 160, 170, -6, -14, -5),
                            2: tile_W(175, 150, 172, 5, 14, 8), 3: tile_W(-150, -300, 140, 6, -12, 3),
                            4: tile_W(150, -310, 135, -5, 12, -4), 5: tile_W(330, -60, 2, 0, 0, 15)}
        self.tiles = {i: self.T_cam_world @ T for i, T in self.tiles_world.items()}
        self.T_cam_ref = np.eye(4)
        self.pen_len = 130.0                  # scanning face to cube centre (printed probe)
        from .engine import ProbeModel
        self.probe_model = ProbeModel()
        self.tip_local = np.array([0, -self.pen_len, 0.0])
        self.cube = geom.cube_frames(self.cube_mm, self.cube_marker)
        self.board_T = None                   # camera <- board, when the calibration board is in view
        self.projector = None                 # (K, dist, T_proj_cam, size) ground truth
        self.proj_image = None
        self.pen_T = None
        self._tiles_img = {i: _tile(i, geom.DICT) for i in list(self.tiles) + list(self.cube)}
        brd = geom.make_board()
        self._board_img = brd.generateImage((1500, 2100), marginSize=0)   # 150 x 210 mm at 10 px/mm
        self._board_size = (150.0, 210.0)

    def world_to_cam(self, P):
        return geom.apply(self.T_cam_world, np.atleast_2d(P))

    # -- pen placement (world frame)
    def place_pen(self, tip_world, tilt_deg=(10, -15), roll_deg=0):
        """Pen tip at tip_world; the pen points up (+z world), tilted about world x and y, rolled about its axis.
        Cube +x (probe marker side) starts toward the patient's head."""
        up = np.stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]], 1).astype(float)
        R = cv2.Rodrigues(np.radians([tilt_deg[0], tilt_deg[1], 0]))[0] @ up @ cv2.Rodrigues(np.array([0, np.radians(roll_deg), 0]))[0]
        c = np.asarray(tip_world, float) - R @ self.tip_local
        self.pen_T = self.T_cam_world @ geom.T_of(R, c)
        return self.pen_T

    # -- rendering
    def _warp_quad(self, canvas, img, quad_mm_cam, white_light=None):
        pts, _ = cv2.projectPoints(quad_mm_cam, np.zeros(3), np.zeros(3), self.K, self.dist)
        dst = pts.reshape(4, 2).astype(np.float32)
        span = max(np.ptp(dst[:, 0]), np.ptp(dst[:, 1]), 1.0)
        while max(img.shape[:2]) > 2.5 * span:          # avoid aliasing when the texture is shrunk a lot
            img = cv2.pyrDown(img)
        h, w = img.shape[:2]
        W, Hh = self.size
        x0, y0 = np.floor(dst.min(0)).astype(int) - 2
        x1, y1 = np.ceil(dst.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, Hh)
        full = np.zeros((Hh, W), np.uint8)
        if x1 <= x0 or y1 <= y0:
            return None, full
        src = np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])   # pixel edges
        H = cv2.getPerspectiveTransform(src, dst - np.float32([x0, y0]))
        warped = cv2.warpPerspective(img, H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
        roi = canvas[y0:y1, x0:x1]
        roi[mask > 0] = warped[mask > 0]
        full[y0:y1, x0:x1] = mask
        return H, full

    def _quad(self, T, size_w, size_h=None):
        size_h = size_w if size_h is None else size_h
        a, b = size_w / 2, size_h / 2
        return geom.apply(T, np.array([[-a, b, 0], [a, b, 0], [a, -b, 0], [-a, -b, 0]], float))

    def render(self):
        W, H = self.size
        img = np.full((H, W), 92, np.uint8)
        # mannequin body: a lighter blob under the tiles
        cv2.ellipse(img, (W // 2 - 60, H // 2), (int(W * 0.30), int(H * 0.42)), 0, 0, 360, 168, -1)
        for i, T in self.tiles.items():
            tile, k = self._tiles_img[i]
            self._warp_quad(img, tile, self._quad(T, self.ref_mm * k))
        if self.board_T is not None:
            bw, bh = self._board_size
            q = geom.apply(self.board_T, np.array([[0, 0, 0], [bw, 0, 0], [bw, bh, 0], [0, bh, 0]], float))
            bimg = cv2.copyMakeBorder(self._board_img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
            m = 8.0
            q = geom.apply(self.board_T, np.array([[-m, -m, 0], [bw + m, -m, 0], [bw + m, bh + m, 0], [-m, bh + m, 0]], float))
            Hb, mask = self._warp_quad(img, bimg, q)
            if self.projector is not None and self.proj_image is not None:
                self._add_projection(img, mask)
        if self.pen_T is not None:
            # the white printed probe, darker towards its edge
            m = self.probe_model.silhouette(self.pen_T, self.K, self.dist, img.shape)
            x, y, w, h = cv2.boundingRect(m)
            if w and h:
                roi, mm = img[y:y + h, x:x + w], m[y:y + h, x:x + w]
                d = cv2.distanceTransform(cv2.copyMakeBorder(mm, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]
                shade = (150 + 85 * np.clip(d / 14, 0, 1)).astype(np.uint8)
                roi[mm > 0] = shade[mm > 0]
            faces = []
            for i, F in self.cube.items():
                T = self.pen_T @ F
                n = T[:3, 2]; c = T[:3, 3]
                if np.dot(n, -c) / np.linalg.norm(c) > 0.08:      # facing the camera
                    faces.append((np.linalg.norm(c), i, T))
            for _, i, T in sorted(faces, reverse=True):
                tile = cv2.aruco.generateImageMarker(geom.DICT, i, 192)
                pad = int(192 * (self.cube_mm / self.cube_marker - 1) / 2)
                tile = cv2.copyMakeBorder(tile, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=245)
                self._warp_quad(img, tile, self._quad(T, self.cube_mm))
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = np.clip(img.astype(np.int16) + self.rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def _add_projection(self, img, board_mask):
        Kp, dp, T_pc, (pw, ph) = self.projector
        # board plane in the projector frame
        T_pb = T_pc @ self.board_T
        n = T_pb[:3, 2]; p0 = T_pb[:3, 3]; d = n @ p0
        # pixel grid of the projector image (coarse) -> 3D on the plane -> camera pixels; splat
        ys, xs = np.mgrid[0:ph:2, 0:pw:2]
        val = self.proj_image[ys, xs]
        if val.ndim == 3:
            val = val.max(-1)
        on = val > 0
        if not on.any():
            return
        uv = np.stack([xs[on], ys[on]], -1).astype(np.float64).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(uv, Kp, dp).reshape(-1, 2)
        rays = np.hstack([rays, np.ones((len(rays), 1))])
        s = d / (rays @ n)
        Xp = rays * s[:, None]
        Xc = geom.apply(geom.T_inv(T_pc), Xp)
        pc, _ = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), self.K, self.dist)
        pc = np.round(pc.reshape(-1, 2)).astype(int)
        W, H = self.size
        ok = (pc[:, 0] >= 0) & (pc[:, 0] < W) & (pc[:, 1] >= 0) & (pc[:, 1] < H)
        pc = pc[ok]
        ok2 = board_mask[pc[:, 1], pc[:, 0]] > 0
        pc = pc[ok2]
        light = np.zeros(img.shape, np.float32)
        np.add.at(light, (pc[:, 1], pc[:, 0]), 1.0)
        light = cv2.GaussianBlur(light, (0, 0), 1.2)
        light = np.clip(light / (light.max() + 1e-6) * 1.6, 0, 1)
        out = img.astype(np.float32) * (1 - 0.15 * (light > 0)) + light * 150
        img[:] = np.clip(out, 0, 255).astype(np.uint8)


class SimSource:
    """Feeds SimScene frames; the scene can be animated by a callback (demo mode)."""

    def __init__(self, scene, animate=None):
        self.scene, self.animate = scene, animate
        self.info = (30.0, scene.size[0], scene.size[1], 0); self.fps = 30.0
        self.count, self.t0 = 0, time.time()
        self.error = None

    def latest(self):
        t = time.time() - self.t0
        if self.animate:
            self.animate(self.scene, t)
        self.count += 1
        return self.scene.render(), time.time(), self.count

    def set_exposure(self, v):
        pass

    def close(self):
        pass


def demo_animation(engine_ref=None):
    """Pen gliding over the chest and abdomen, used by --sim."""
    def anim(scene, t):
        x = 40 * np.sin(t * 0.5)
        y = -40 + 180 * np.sin(t * 0.23)
        scene.place_pen([x, y, 215], tilt_deg=(18 * np.sin(t * 0.7), 15 * np.cos(t * 0.4)), roll_deg=25 * np.sin(t * 0.3))
    return anim
