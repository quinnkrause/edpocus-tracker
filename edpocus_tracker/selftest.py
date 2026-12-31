"""End-to-end test on the synthetic camera: calibration, marker map, pivot, registration, surface fit, projector
calibration, projection and the trainer feed. Run: EDPOCUS-Tracker.exe --selftest report.txt"""
import json
import os
import tempfile
import time

import cv2
import numpy as np

from . import geom
from .config import Settings
from .engine import Engine, LANDMARKS
from .projector import SimProjector
from .server import Server
from .sources import SimScene, SimSource


def look_at(eye, target, up=(0, -1, 0)):
    z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_cam_from_obj = np.stack([x, y, z], 1)          # columns = projector axes in camera frame
    return geom.T_inv(geom.T_of(R_cam_from_obj, eye))   # camera -> projector


def run(report_path=None, fast=False):
    out = []
    def log(*a):
        line = " ".join(str(x) for x in a); out.append(line); print(line, flush=True)
    t_start = time.time()
    tmp = tempfile.mkdtemp()
    S = Settings(os.path.join(tmp, "settings.json"))
    S["fov_diag_deg"] = 66.0                       # deliberately a little off; calibration fixes it
    scene = SimScene()
    src = SimSource(scene)
    proj = SimProjector(scene)
    port = 8799
    server = Server(port)
    E = Engine(S, src, proj, server)
    rng = np.random.default_rng(3)
    results = {}

    def run_task(name, gen, per_step=None, limit=120):
        E.start(name, gen); t0 = time.time()
        while E.task is not None and time.time() - t0 < limit:
            if per_step:
                per_step(time.time() - t0)
            E.step(); E.tick()
        return E.status

    # 1. camera calibration -------------------------------------------------------------
    hold = {"n": 0}
    def board_pose(t):
        hold["n"] += 1
        if hold["n"] % 3 != 1:                     # a person holds each angle for a moment
            return
        a = rng.uniform(-35, 35, 2); yaw = rng.uniform(-30, 30)
        R = cv2.Rodrigues(np.radians([a[0], a[1], 0]))[0] @ cv2.Rodrigues(np.array([0, 0, np.radians(yaw)]))[0]
        c = np.array([rng.uniform(-420, 420), rng.uniform(-220, 220), rng.uniform(800, 1300)])
        scene.board_T = geom.T_of(R, c - R @ np.array([75, 105, 0]))
    st = run_task("cal", E.task_camera_calibration(target=20), per_step=board_pose)
    K = E.K; fe = abs(K[0, 0] / scene.K[0, 0] - 1) * 100
    log("camera:", st, "| focal error %.2f%%, centre error %.1f px" % (fe, np.hypot(*(K[:2, 2] - scene.K[:2, 2]))))
    results["camera_focal_err_pct"] = fe
    scene.board_T = None

    # 2. mannequin markers --------------------------------------------------------------
    st = run_task("map", E.task_map_markers(1.0))
    ids = sorted(E.ref_map)
    A = np.array([E.ref_map[i][:3, 3] for i in ids]); B = np.array([scene.tiles[i][:3, 3] for i in ids])
    Tf, _, _ = geom.umeyama(A, B, scale=False)
    err = np.linalg.norm(geom.apply(Tf, A) - B, axis=1)          # shape of the map, after the best rigid fit
    scene.T_cam_ref = np.eye(4)          # the reference frame is the camera frame at mapping time
    log("markers:", st, "| tile position error max %.1f mm" % max(err))
    results["map_err_mm"] = max(err)

    # body placement (true registration): supine on the table, xiphoid at the world origin's x, y -------------------
    s_true = 0.96
    R_wb = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])
    xi = E.body.lm["xiphoid"]
    T_world_body = geom.T_of(s_true * R_wb, [-s_true * xi[0], -s_true * xi[2], s_true * 31.0])
    T_cam_body = scene.T_cam_world @ T_world_body
    T_body_ref_true = np.linalg.inv(T_cam_body) @ scene.T_cam_ref
    def body_to_world(P):
        return geom.apply(T_world_body, np.atleast_2d(P))
    def body_to_cam(P):
        return geom.apply(T_cam_body, np.atleast_2d(P))

    # 3. pivot -------------------------------------------------------------------------
    piv = body_to_world(E.body.lm["xiphoid"])[0] + np.array([40, 30, 0])
    def swing(t):
        scene.place_pen(piv, tilt_deg=(28 * np.sin(t * 2.1), 28 * np.cos(t * 1.7)), roll_deg=40 * np.sin(t * 0.9))
    st = run_task("pivot", E.task_pivot(6.0 if fast else 10.0), per_step=swing)
    tip_err = np.linalg.norm(E.tip - scene.tip_local)
    log("pivot:", st, "| tip error %.1f mm" % tip_err)
    results["tip_err_mm"] = tip_err

    E.use_printed_probe()
    tip_p = np.linalg.norm(E.tip - scene.tip_local)
    log("printed probe: tip %.0f mm, %.1f mm from the model" % (np.linalg.norm(E.tip), tip_p))
    results["printed_tip_err_mm"] = tip_p

    # 4. landmarks (with 2 mm of touch noise) ---------------------------------------------
    for name, label in LANDMARKS:
        p = body_to_world(E.body.lm[name])[0] + rng.normal(0, 2.0, 3)
        tilt = rng.uniform(-15, 15, 2)
        def hold(t, p=p, tilt=tilt):
            scene.place_pen(p, tilt_deg=tuple(tilt), roll_deg=10)
        st = run_task("touch", E.task_touch(name, 0.6), per_step=hold)
    def reg_err(T):
        # error at the cardiac and RUQ windows (mm, body frame)
        pts = np.array([[60, -200, 1230], [-60, -190, 1060], [0, -215, 1160], [-140, -60, 1080.0]])
        ref = geom.apply(np.linalg.inv(T_body_ref_true), pts)
        return float(np.max(np.linalg.norm(geom.apply(T, ref) - pts, axis=1)))
    for name, label in LANDMARKS:
        tr = geom.apply(np.linalg.inv(T_body_ref_true), E.body.lm[name][None])[0]
        log("  touch %-13s error %.1f mm" % (name, np.linalg.norm(np.array(E.S["touches"][name]) - tr)))
    Tchk, _, _ = geom.umeyama(np.array([geom.apply(np.linalg.inv(T_body_ref_true), E.body.lm[n][None])[0] for n, _ in LANDMARKS]),
                              np.array([E.body.lm[n] for n, _ in LANDMARKS]))
    log("  check: exact touches give %.2f mm" % reg_err(Tchk))
    e_lm = reg_err(E.T_body_ref)
    log("landmarks:", E.status, "| error at the scanning windows %.1f mm" % e_lm)
    results["reg_landmarks_mm"] = e_lm

    # 5. surface sweep -----------------------------------------------------------------
    sk = E.body.skin_pts
    sel = sk[(np.abs(sk[:, 0] - 15) < 120) & (sk[:, 2] > 950) & (sk[:, 2] < 1340) & (sk[:, 1] < -120)]
    order = rng.permutation(len(sel))[:600]
    def glide(t):
        k = order[int(t * 40) % len(order)]
        scene.place_pen(body_to_world(sel[k])[0], tilt_deg=(rng.uniform(-12, 12), rng.uniform(-12, 12)), roll_deg=0)
    st = run_task("sweep", E.task_sweep(8.0 if fast else 15.0), per_step=glide)
    e_sw = reg_err(E.T_body_ref)
    log("surface:", st, "| error at the scanning windows %.1f mm" % e_sw)
    results["reg_surface_mm"] = e_sw

    # 6. projector -----------------------------------------------------------------------
    scene.pen_T = None
    Kp = np.array([[2496, 0, 960], [0, 2496, 1010], [0, 0, 1.0]]); dp = np.array([0.03, 0, 0, 0, 0.0])
    from .sources import look_at as cam_look_at
    T_pc = cam_look_at((-120, 40, 1350), (0, -60, 180), up=(0, 1, 0)) @ geom.T_inv(scene.T_cam_world)
    scene.projector = (Kp, dp, T_pc, (1920, 1080))
    proj.open()
    spots = [(0, 0, 0, -60, 240), (25, -10, -190, 120, 200), (-20, 22, 170, 110, 260), (10, 28, -170, -260, 150),
             (-25, -15, 160, -250, 300), (15, -25, 0, 40, 120)]
    for k, (tx, ty, x, y, z) in enumerate(spots):
        R = cv2.Rodrigues(np.radians([tx, ty, 0]))[0] @ np.diag([1, -1, -1.0])
        scene.board_T = scene.T_cam_world @ geom.T_of(R, np.array([x, y, z]) - R @ np.array([75, 105, 0]))
        st = run_task("proj", E.task_projector_pose())
        log("projector pose %d:" % (k + 1), st)
    rms = E.solve_projector()
    if E.proj_cal is None:
        log("projector: FAILED", E.status)
        if report_path:
            open(report_path, "w").write("\n".join(out) + "\nRESULT: FAIL\n")
        return False, results, tmp
    Tp = E.proj_cal[2]
    dpos = np.linalg.norm(geom.T_inv(Tp)[:3, 3] - geom.T_inv(T_pc)[:3, 3]); drot = geom.rot_angle_deg(Tp[:3, :3], T_pc[:3, :3])
    log("projector:", E.status, "| position error %.1f mm, angle %.2f°, focal %.2f%%" % (dpos, drot, abs(E.proj_cal[0][0, 0] / 2496 - 1) * 100))
    results["proj_pos_mm"] = dpos
    scene.board_T = None
    # where do the landmarks land? compare with the truth on the projector image
    for _ in range(3):
        E.step()
    img = E.render_projection()
    pix = []
    for n, _ in LANDMARKS:
        Xc = body_to_cam(E.body.lm[n])
        pr, _ = cv2.projectPoints(geom.apply(T_pc, Xc), np.zeros(3), np.zeros(3), Kp, dp)
        pix.append(pr.reshape(2))
    lit = []
    for p in pix:
        x, y = np.round(p).astype(int)
        win = img[max(0, y - 30):y + 30, max(0, x - 30):x + 30].max(-1)
        ys, xs = np.nonzero(win > 200)
        if len(xs):
            lit.append(np.hypot(xs.mean() - min(30, x), ys.mean() - min(30, y)))
    mm_per_px = 1250 / 2496
    off = float(np.mean(lit)) * mm_per_px if lit else float("nan")
    log("projection: landmark marks drawn %d/4, offset about %.1f mm on the skin" % (len(lit), off))
    results["projection_offset_mm"] = off
    cv2.imwrite(os.path.join(tmp, "projection.png"), img)

    # 7. trainer feed ---------------------------------------------------------------------
    from websockets.sync.client import connect
    target = body_to_world(np.array([60, -205, 1230.0]))[0]
    scene.place_pen(target, tilt_deg=(5, -8), roll_deg=15)
    got = None
    with connect("ws://127.0.0.1:%d" % port, open_timeout=5) as ws:
        t0 = time.time()
        while time.time() - t0 < 5 and got is None:
            E.step()
            try:
                m = json.loads(ws.recv(timeout=0.2))
                if m.get("t") == "pose":
                    got = m
            except TimeoutError:
                pass
    if got:
        e = np.linalg.norm(np.array(got["O"]) - [60, -205, 1230])
        d = np.array(got["d"]); dtrue = (np.linalg.inv(T_cam_body)[:3, :3] @ scene.pen_T[:3, :3] @ [0, -1, 0]); dtrue /= np.linalg.norm(dtrue)
        log("trainer feed: pose received, tip error %.1f mm, beam angle error %.1f°" % (e, np.degrees(np.arccos(np.clip(d @ dtrue, -1, 1)))))
        results["feed_tip_mm"] = e
    else:
        log("trainer feed: NO pose received"); results["feed_tip_mm"] = float("nan")
    server.close()

    # 8. speed and accuracy while the probe moves: sweeping, fanning and a sudden jump
    frames, truth = [], []
    for k in range(90):
        t = k / 30
        x = 90 * np.sin(2.2 * t) + (130 if k >= 60 else 0)
        scene.place_pen([x, -60 + 110 * np.sin(1.3 * t), 215], tilt_deg=(30 * np.sin(3 * t), 20 * np.cos(2 * t)), roll_deg=40 * np.sin(1.5 * t))
        frames.append(scene.render()); truth.append(geom.apply(scene.pen_T, scene.tip_local[None])[0])

    class Replay:
        n = 1000

        def latest(self):
            k = self.n - 1000
            return (frames[k] if k < len(frames) else None), time.time(), self.n
    E.src = Replay(); ms, err, seen = [], [], 0
    for k in range(len(frames)):
        t0 = time.perf_counter(); E.step(); ms.append((time.perf_counter() - t0) * 1e3)
        if E.tip_ref is not None:
            seen += 1; err.append(np.linalg.norm(geom.apply(E.T_cam_ref, E.tip_ref[None])[0] - truth[k]))
        Replay.n += 1
    results["moving_seen"] = seen / len(frames); results["moving_tip_mm"] = float(np.median(err)) if err else 99.0
    log("moving probe: seen in %.0f%% of frames, tip error %.1f mm (90%% under %.1f), %.1f ms a frame (slowest 10%%: %.1f)" % (
        100 * seen / len(frames), results["moving_tip_mm"], np.percentile(err, 90) if err else 99, np.mean(ms), np.percentile(ms, 90)))

    # 9. degraded frames: dim exposure, mild motion blur, noise, JPEG compression
    ker = np.zeros((5, 5), np.float32)
    ker[2, :] = 0.2
    deg_frames, deg_truth = [], []
    deg_rng = np.random.default_rng(7)
    for f, tr in zip(frames[::3], truth[::3]):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) * 0.45
        g = cv2.filter2D(g, -1, ker)
        g = np.clip(g + deg_rng.normal(0, 6.0, g.shape), 0, 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 70])
        deg_frames.append(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR))
        deg_truth.append(tr)

    class DegReplay:
        n = 2000

        def latest(self):
            k = self.n - 2000
            return (deg_frames[k] if k < len(deg_frames) else None), time.time(), self.n

    E._cube_box = None; E._cube_mid = None; E._tiles = {}; E._tiles_dirty = True; E._since_full = 99
    E.src = DegReplay(); dms, derr, dseen = [], [], 0
    for k in range(len(deg_frames)):
        t0 = time.perf_counter(); E.step(); dms.append((time.perf_counter() - t0) * 1e3)
        if E.tip_ref is not None:
            dseen += 1; derr.append(np.linalg.norm(geom.apply(E.T_cam_ref, E.tip_ref[None])[0] - deg_truth[k]))
        DegReplay.n += 1
    results["degraded_seen"] = dseen / len(deg_frames)
    results["degraded_tip_mm"] = float(np.median(derr)) if derr else 99.0
    log("degraded probe: seen in %.0f%% of frames, tip error %.1f mm (90%% under %.1f), %.1f ms a frame (slowest 10%%: %.1f)" % (
        100 * results["degraded_seen"], results["degraded_tip_mm"], np.percentile(derr, 90) if derr else 99, np.mean(dms), np.percentile(dms, 90)))

    ok = (results["camera_focal_err_pct"] < 1.5 and results["map_err_mm"] < 8 and results["tip_err_mm"] < 4
          and results["reg_surface_mm"] < 8 and results["projection_offset_mm"] < 8 and results["feed_tip_mm"] < 10
          and tip_p < 0.5 and results["moving_seen"] > 0.9 and results["moving_tip_mm"] < 5
          and results["degraded_seen"] > 0.85 and results["degraded_tip_mm"] < 5)
    log("RESULT:", "PASS" if ok else "FAIL", "in %.0f s" % (time.time() - t_start))
    if report_path:
        with open(report_path, "w") as f:
            f.write("\n".join(out) + "\n")
    return ok, results, tmp
