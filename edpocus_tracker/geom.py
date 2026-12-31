"""Geometry helpers: rigid transforms, marker layouts, pose solving, fits. All lengths in mm."""
import numpy as np
import cv2

ARUCO = cv2.aruco
DICT = ARUCO.getPredefinedDictionary(ARUCO.DICT_4X4_50)         # ids 0-49 are bit-identical to DICT_4X4_1000, higher Hamming distance
BOARD_DICT = ARUCO.getPredefinedDictionary(ARUCO.DICT_5X5_50)


def enhance_crop(crop):
    """Linear contrast stretch for dim/low-contrast crops; affine scaling preserves subpixel edge positions."""
    if crop.size == 0:
        return crop
    lo, hi = int(crop.min()), int(crop.max())
    span = hi - lo
    if 12 <= span < 110:
        return np.clip((crop.astype(np.float32) - lo) * (255.0 / span), 0, 255).astype(np.uint8)
    return crop


def make_detector():
    p = ARUCO.DetectorParameters()
    p.cornerRefinementMethod = ARUCO.CORNER_REFINE_NONE
    p.adaptiveThreshWinSizeMin = 7
    p.adaptiveThreshWinSizeMax = 37
    p.adaptiveThreshWinSizeStep = 10
    p.minMarkerPerimeterRate = 0.015
    p.maxMarkerPerimeterRate = 1.2
    p.polygonalApproxAccuracyRate = 0.04
    p.minOtsuStdDev = 4.0
    p.errorCorrectionRate = 0.6
    return ARUCO.ArucoDetector(DICT, p)


def make_fine_detector():
    """AprilTag-style corner refinement: several times more accurate on small markers, too slow for a full frame,
    so it runs on small crops around markers the fast detector already found."""
    p = ARUCO.DetectorParameters()
    p.cornerRefinementMethod = ARUCO.CORNER_REFINE_APRILTAG
    p.errorCorrectionRate = 1.0
    p.aprilTagMinWhiteBlackDiff = 4
    p.minOtsuStdDev = 3.5
    return ARUCO.ArucoDetector(DICT, p)


def make_roi_detector():
    """Fast corner-refinement-free locator for small tracking boxes and stationary tile checks."""
    p = ARUCO.DetectorParameters()
    p.cornerRefinementMethod = ARUCO.CORNER_REFINE_NONE
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 25
    p.adaptiveThreshWinSizeStep = 10
    p.minMarkerPerimeterRate = 0.05
    p.polygonalApproxAccuracyRate = 0.05
    p.minOtsuStdDev = 3.5
    p.errorCorrectionRate = 1.0
    return ARUCO.ArucoDetector(DICT, p)


def make_board_detector(board):
    """ChArUco board detector with tuned adaptive-threshold range for faster, steadier calibration."""
    p = ARUCO.DetectorParameters()
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 35
    p.adaptiveThreshWinSizeStep = 10
    p.minOtsuStdDev = 4.0
    return ARUCO.CharucoDetector(board, detectorParams=p)


_SUBPIX_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.02)


def refine_in_crops(gray, obs, groups, fine, margin=0.2, fallback=None):
    """Re-detect the markers of each group (list of ids) in a tight crop around them with the fine detector.
    Markers missed by AprilTag are kept and refined via cornerSubPix rather than dropped, preserving multi-face solves."""
    H, W = gray.shape[:2]
    out = dict(obs)
    for g in groups:
        ids = [i for i in g if i in obs]
        if not ids:
            continue
        pts = np.concatenate([obs[i] for i in ids])
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        m = margin * max(x1 - x0, y1 - y0) + 10
        x0, y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
        x1, y1 = int(min(W, x1 + m)), int(min(H, y1 + m))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        roi = enhance_crop(np.ascontiguousarray(gray[y0:y1, x0:x1]))
        rh, rw = roi.shape[:2]
        matched = {}
        c, i2, _ = fine.detectMarkers(roi)
        if i2 is not None:
            for cc, i in zip(c, i2.ravel()):
                i = int(i)
                if i in ids:
                    new = cc.reshape(4, 2) + np.float32([x0, y0])
                    if np.abs(new - obs[i]).max() < 3.0:      # same marker, same corner order
                        matched[i] = new
        out.update(matched)
        for i in ids:
            if i not in matched:
                loc = (obs[i] - np.float32([x0, y0])).astype(np.float32)
                if (loc[:, 0] >= 1).all() and (loc[:, 0] < rw - 1).all() and (loc[:, 1] >= 1).all() and (loc[:, 1] < rh - 1).all():
                    pts_sp = loc.reshape(-1, 1, 2)
                    cv2.cornerSubPix(roi, pts_sp, (4, 4), (-1, -1), _SUBPIX_CRIT)
                    cand = pts_sp.reshape(4, 2) + np.float32([x0, y0])
                    if np.abs(cand - obs[i]).max() < 4.0:
                        out[i] = cand
    return out


def find_in_window(gray, box, det, fallback=None, enhance=True, allowed_ids=None):
    """Detect markers inside box = (x0, y0, x1, y1) only. Returns id -> corners in the full picture.
    Uses `fallback` only if `det` finds no markers (or none in `allowed_ids`)."""
    H, W = gray.shape[:2]
    x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
    x1, y1 = int(min(W, box[2])), int(min(H, box[3]))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return {}
    roi = np.ascontiguousarray(gray[y0:y1, x0:x1])
    if enhance:
        roi = enhance_crop(roi)
    c, ids, _ = det.detectMarkers(roi)
    res = {} if ids is None else {int(i): cc.reshape(4, 2) + np.float32([x0, y0]) for cc, i in zip(c, ids.ravel())}
    if allowed_ids is not None:
        res = {i: v for i, v in res.items() if i in allowed_ids}
    if not res and fallback is not None:
        c, ids, _ = fallback.detectMarkers(roi)
        if ids is not None:
            res = {int(i): cc.reshape(4, 2) + np.float32([x0, y0]) for cc, i in zip(c, ids.ravel())}
            if allowed_ids is not None:
                res = {i: v for i, v in res.items() if i in allowed_ids}
    return res


def make_board():
    """The camera calibration board printed by sheets.py: ChArUco 5 x 7, 30 mm squares, 22 mm markers."""
    return ARUCO.CharucoBoard((5, 7), 30.0, 22.0, BOARD_DICT)


# ---------- transforms ----------
def T_of(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.ravel(t); return T


def T_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return T_of(R.T, -R.T @ t)


def apply(T, p):
    p = np.asarray(p, float)
    return p @ T[:3, :3].T + T[:3, 3]


def rvec_T(rvec, tvec):
    return T_of(cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0], np.asarray(tvec, float).reshape(3))


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ---------- marker layouts ----------
def marker_local(L):
    """Corner order as detected (top-left, top-right, bottom-right, bottom-left); marker frame x right, y up, z out."""
    h = L / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def corners_in(T, L):
    return apply(T, marker_local(L))


def cube_frames(cube_mm, marker_mm):
    """Marker frames on the probe cube, in the cube frame (origin = cube centre, +y = up the pen, +x = face 11 =
    probe marker side). Matches the printed net: centre 10 (top), right 11, left 12, below 13, above 14; every side
    marker's top edge toward the top face."""
    h = cube_mm / 2
    U = np.array([0, 1, 0.])
    faces = [(10, [0, h, 0], [0, 0, -1], U), (11, [h, 0, 0], U, [1, 0, 0]), (12, [-h, 0, 0], U, [-1, 0, 0]),
             (13, [0, 0, h], U, [0, 0, 1]), (14, [0, 0, -h], U, [0, 0, -1])]
    out = {}
    for i, c, y, z in faces:
        y, z = np.array(y, float), np.array(z, float)
        x = np.cross(y, z)
        R = np.stack([x, y, z], 1)
        out[i] = T_of(R, c)
    return out


def model_from_frames(frames, L):
    return {i: corners_in(T, L) for i, T in frames.items()}


# ---------- pose solving ----------
def reproj_rms(obj, img, rvec, tvec, K, dist):
    pr, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, 1))))


def solve_set(obs, frames, L, K, dist, prev=None):
    """Pose of a rigid marker set in the camera frame.
    obs: id -> (4,2) detected corners. frames: id -> 4x4 marker frame in the set frame. L: marker side (mm).
    prev: last 4x4 (camera <- set) to resolve the two-fold ambiguity of a single flat marker.
    Returns (T_cam_set, rms_px, n_markers, ambiguity_deg) or None. ambiguity_deg: for a single marker whose two
    mirror-image solutions fit about equally well, the angle between them (0 when the image decides)."""
    ids = [i for i in obs if i in frames]
    if not ids:
        return None
    img = np.concatenate([obs[i] for i in ids]).astype(np.float64).reshape(-1, 1, 2)
    obj = np.concatenate([corners_in(frames[i], L) for i in ids])
    if len(ids) == 1:
        i = ids[0]
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(marker_local(L), img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        cands = []
        for r, t in zip(rvecs, tvecs):
            T = rvec_T(r, t) @ T_inv(frames[i])
            e = reproj_rms(marker_local(L), img, r, t, K, dist)
            cands.append((T, e))
        if not cands:
            return None
        amb = 0.0
        if len(cands) == 2:
            e0, e1 = sorted([cands[0][1], cands[1][1]])
            if e1 < 2.0 * e0 + 0.15:
                amb = rot_angle_deg(cands[0][0][:3, :3], cands[1][0][:3, :3])
        if prev is not None and len(cands) == 2:
            a0 = rot_angle_deg(prev[:3, :3], cands[0][0][:3, :3]); a1 = rot_angle_deg(prev[:3, :3], cands[1][0][:3, :3])
            best = cands[0] if a0 <= a1 else cands[1]
            other = cands[1] if best is cands[0] else cands[0]
            if best[1] > 4 * other[1] + 1.0:       # the remembered branch no longer explains the image
                best = other
        else:
            best = min(cands, key=lambda c: c[1])
        return best[0], best[1], 1, amb
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    T = rvec_T(rvec, tvec)
    # markers seen nearly edge-on locate their corners poorly: drop them and solve again with the rest
    keep = []
    for i in ids:
        F = T @ frames[i]
        c = F[:3, 3]
        keep.append(-(F[:3, 2] @ c) / np.linalg.norm(c) > 0.25)
    if 0 < sum(keep) < len(ids):
        kept = [i for i, k in zip(ids, keep) if k]
        if len(kept) == 1:
            r = solve_set({kept[0]: obs[kept[0]]}, frames, L, K, dist, T)
            if r is not None:
                return r[0], r[1], 1, 0.0       # branch chosen by the multi-marker fit: not ambiguous
        else:
            return solve_set({i: obs[i] for i in kept}, frames, L, K, dist, prev)
    return T, reproj_rms(obj, img, rvec, tvec, K, dist), len(ids), 0.0


# ---------- fits ----------
def umeyama(src, dst, scale=True):
    """Similarity T with dst ~ s R src + t. Returns (T 4x4 including scale, s, rms)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()) if scale else 1.0
    t = md - s * R @ ms
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    rms = float(np.sqrt(np.mean(np.sum((apply(T, src) - dst) ** 2, 1))))
    return T, float(s), rms


def split_scale(T):
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    return T[:3, :3] / s, s


def pivot(Ts):
    """Pivot calibration: the tip stays still while the tool turns. Ts: list of 4x4 (fixed <- tool).
    Returns (tip in tool frame, pivot point in fixed frame, rms mm)."""
    A, b = [], []
    for T in Ts:
        A.append(np.hstack([T[:3, :3], -np.eye(3)])); b.append(-T[:3, 3])
    A, b = np.vstack(A), np.concatenate(b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = (A @ x - b).reshape(-1, 3)
    return x[:3], x[3:], float(np.sqrt(np.mean(np.sum(res ** 2, 1))))


def refine_surface(T0, pts, skin_pts, skin_nrm, lm_src=None, lm_dst=None, lm_weight=3.0, iters=12):
    """Point-to-plane ICP with scale: body ~ T(ref). pts: swept tip points in the reference frame."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    tree = cKDTree(skin_pts)
    R0, s0 = split_scale(T0)
    x = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), T0[:3, 3], [np.log(s0)]])

    def mk(x):
        T = np.eye(4); T[:3, :3] = np.exp(x[6]) * cv2.Rodrigues(x[:3])[0]; T[:3, 3] = x[3:6]; return T
    trim = 25.0
    for it in range(iters):
        T = mk(x)
        q = apply(T, pts)
        d, j = tree.query(q)
        keep = d < trim
        if keep.sum() < 20:
            break
        P, Q, N = pts[keep], skin_pts[j[keep]], skin_nrm[j[keep]]

        def res(x):
            T = mk(x)
            r = np.sum((apply(T, P) - Q) * N, 1)
            if lm_src is not None:
                r = np.concatenate([r, lm_weight * (apply(T, lm_src) - lm_dst).ravel() / np.sqrt(3)])
            return r
        x = least_squares(res, x, loss='huber', f_scale=3.0).x
        trim = max(8.0, trim * 0.8)
    T = mk(x)
    d, _ = tree.query(apply(T, pts))
    return T, float(np.sqrt(np.mean(np.minimum(d, 15) ** 2)))


def dlt_projector(X, uv):
    """Camera (3D, camera frame) -> projector pixel: DLT, then K, R, t."""
    X, uv = np.asarray(X, float), np.asarray(uv, float)
    m, sd = X.mean(0), X.std() + 1e-9
    Xn = (X - m) / sd
    um, us = uv.mean(0), uv.std() + 1e-9
    un = (uv - um) / us
    A = []
    for (x, y, z), (u, v) in zip(Xn, un):
        A.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        A.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    _, _, Vt = np.linalg.svd(np.array(A))
    Pn = Vt[-1].reshape(3, 4)
    Tu = np.array([[1 / us, 0, -um[0] / us], [0, 1 / us, -um[1] / us], [0, 0, 1]])
    TX = np.eye(4); TX[:3, :3] /= sd; TX[:3, 3] = -m / sd
    P = np.linalg.inv(Tu) @ Pn @ TX
    if np.linalg.det(P[:, :3]) < 0:
        P = -P                                   # P ~ K [R|t] with det(R) = +1 needs det(KR) > 0
    K, R, c = cv2.decomposeProjectionMatrix(P)[:3]
    D = np.diag(np.sign(np.diag(K)))             # positive focal lengths
    K, R = K @ D, D @ R
    K = K / K[2, 2]
    c = (c[:3] / c[3]).ravel()
    t = -R @ c
    return K, R, t


def fit_projector(X, uv, size, free_centre=False, free_k1=False):
    """Projector intrinsics and pose from 3D points (camera frame) and projector pixels.
    Square pixels; the horizontal principal point at the image centre unless free_centre (projectors shift the image
    vertically); no lens distortion unless free_k1."""
    from scipy.optimize import least_squares
    X = np.asarray(X, float); uv = np.asarray(uv, float)
    w, h = size
    K, R, t = dlt_projector(X, uv)
    f0 = 0.5 * (K[0, 0] + K[1, 1])
    if not (0.3 * w < f0 < 8 * w):
        f0 = 1.4 * w
    x0 = np.array([f0, K[0, 2] if free_centre else w / 2, K[1, 2], 0.0, *cv2.Rodrigues(R)[0].ravel(), *t])

    def unpack(x):
        cx = x[1] if free_centre else w / 2
        Kp = np.array([[x[0], 0, cx], [0, x[0], x[2]], [0, 0, 1]])
        return Kp, np.array([x[3] if free_k1 else 0.0, 0, 0, 0, 0.]), x[4:7], x[7:10]

    def res(x):
        Kp, dp, r, tt = unpack(x)
        pr, _ = cv2.projectPoints(X, r, tt, Kp, dp)
        return (pr.reshape(-1, 2) - uv).ravel()
    best = None
    for f_try in (x0[0], 1.0 * w, 1.4 * w, 2.0 * w):
        x = x0.copy(); x[0] = f_try
        if f_try != x0[0]:                      # re-seat the pose for this focal length
            Kg = np.array([[f_try, 0, w / 2], [0, f_try, x0[2]], [0, 0, 1]])
            ok, rv, tv = cv2.solvePnP(X, uv, Kg, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                continue
            x[4:7], x[7:10] = rv.ravel(), tv.ravel()
        sol = least_squares(res, x, loss='soft_l1', f_scale=2.0)
        if best is None or sol.cost < best.cost:
            best = sol
    Kp, dp, r, tt = unpack(best.x)
    e = res(best.x).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(e ** 2, 1))))
    return Kp, dp, rvec_T(r, tt), rms
