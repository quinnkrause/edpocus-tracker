"""Printable sheets (letter, 300 dpi): mannequin markers, probe cube net, camera calibration board."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import geom

DPI = 300
W_MM, H_MM = 215.9, 279.4


def px(mm):
    return int(round(mm / 25.4 * DPI))


def _font(size_mm):
    try:
        return ImageFont.load_default(size=px(size_mm))
    except TypeError:
        return ImageFont.load_default()


def _page(title, lines=()):
    im = Image.new("L", (px(W_MM), px(H_MM)), 255)
    d = ImageDraw.Draw(im)
    d.text((px(12), px(10)), title, fill=0, font=_font(4.6))
    for k, t in enumerate(lines):
        d.text((px(12), px(17 + 4.6 * k)), t, fill=0, font=_font(3.2))
    # 100 mm check line
    y = px(H_MM - 10)
    d.line([(px(12), y), (px(112), y)], fill=0, width=3)
    d.line([(px(12), y - px(2)), (px(12), y + px(2))], fill=0, width=3)
    d.line([(px(112), y - px(2)), (px(112), y + px(2))], fill=0, width=3)
    d.text((px(115), y - px(2)), "100 mm: print at 100% (Actual size)", fill=0, font=_font(3))
    return im, d


def _marker(dic, i, mm, rot=0):
    m = cv2.aruco.generateImageMarker(dic, i, px(mm))
    if rot:
        m = np.ascontiguousarray(np.rot90(m, k=rot // 90))
    return Image.fromarray(m)


def page_tiles(marker_mm=60.0, ids=range(6)):
    im, d = _page("EDPOCUS tracker: mannequin markers", [
        "Cut on the dashed lines, keep the white border. Mount flat on card or foam board.",
        "Fix 3 to 6 of them on surfaces of the mannequin that face the camera, around (not on) the scanning area."])
    tile = marker_mm + 12
    for k, i in enumerate(ids):
        cx = W_MM / 2 + (-1 if k % 2 == 0 else 1) * (tile / 2 + 5)
        cy = 30 + tile / 2 + (k // 2) * (tile + 6)
        x0, y0 = cx - tile / 2, cy - tile / 2
        for a, b in [((x0, y0), (x0 + tile, y0)), ((x0 + tile, y0), (x0 + tile, y0 + tile)),
                     ((x0 + tile, y0 + tile), (x0, y0 + tile)), ((x0, y0 + tile), (x0, y0))]:
            _dash(d, a, b)
        im.paste(_marker(geom.DICT, i, marker_mm), (px(cx - marker_mm / 2), px(cy - marker_mm / 2)))
        d.text((px(x0 + 2), px(y0 + 1.5)), str(i), fill=110, font=_font(3))
    return im


def _dash(d, a, b, on=2.0, off=1.5, w=2, fill=110):
    (x1, y1), (x2, y2) = a, b
    L = math.hypot(x2 - x1, y2 - y1); n = int(L / (on + off)) + 1
    for k in range(n):
        s, e = k * (on + off), min(L, k * (on + off) + on)
        if s >= L:
            break
        d.line([(px(x1 + (x2 - x1) * s / L), px(y1 + (y2 - y1) * s / L)), (px(x1 + (x2 - x1) * e / L), px(y1 + (y2 - y1) * e / L))], fill=fill, width=w)


def page_cube(cube_mm=40.0, marker_mm=32.0):
    im, d = _page("EDPOCUS tracker: probe cube (tape to a pen or marker)", [
        "Cut the solid lines and the star. Fold every dashed line away from you (markers outside). Glue the tabs inside.",
        "Push the back of the pen through the star until it meets the top (10). Tape it square. Face 11 is the probe marker side."])
    S, M, T = cube_mm, marker_mm, 7.0
    m = (S - M) / 2
    ox, oy = W_MM / 2 - S / 2, 40 + S        # top-left of the top face (10), page coordinates (y down)
    faces = [(10, ox, oy, 0), (11, ox + S, oy, 90), (12, ox - S, oy, 270), (13, ox, oy + S, 0), (14, ox, oy - S, 180)]
    for i, x, y, rot in faces:
        im.paste(_marker(geom.DICT, i, M, rot), (px(x + m), px(y + m)))
        d.text((px(x + 1.2), px(y + 1)), str(i), fill=130, font=_font(2.4))
    sol = lambda a, b: d.line([(px(a[0]), px(a[1])), (px(b[0]), px(b[1]))], fill=0, width=3)
    by = oy + 2 * S                          # bottom face (pen side) below 13
    # cuts
    for a, b in [((ox, oy - S), (ox + S, oy - S)), ((ox, oy - S), (ox, oy)), ((ox + S, oy - S), (ox + S, oy)),
                 ((ox - S, oy), (ox - S, oy + S)), ((ox + 2 * S, oy), (ox + 2 * S, oy + S)),
                 ((ox, oy + S), (ox, oy + 2 * S)), ((ox + S, oy + S), (ox + S, oy + 2 * S))]:
        sol(a, b)
    # folds
    for a, b in [((ox, oy), (ox + S, oy)), ((ox, oy + S), (ox + S, oy + S)), ((ox, oy), (ox, oy + S)),
                 ((ox + S, oy), (ox + S, oy + S)), ((ox, by), (ox + S, by))]:
        _dash(d, a, b)

    def tab(a, b, n):
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
        p = (x1 + ux * 5 + n[0] * T, y1 + uy * 5 + n[1] * T); q = (x2 - ux * 5 + n[0] * T, y2 - uy * 5 + n[1] * T)
        sol(a, p); sol(p, q); sol(q, b); _dash(d, a, b)
    tab((ox - S, oy), (ox, oy), (0, -1)); tab((ox - S, oy + S), (ox, oy + S), (0, 1))
    tab((ox + S, oy), (ox + 2 * S, oy), (0, -1)); tab((ox + S, oy + S), (ox + 2 * S, oy + S), (0, 1))
    # bottom face with its own tabs and the pen star
    sol((ox, by), (ox, by + S)); sol((ox + S, by), (ox + S, by + S))
    tab((ox, by), (ox, by + S), (-1, 0)); tab((ox + S, by), (ox + S, by + S), (1, 0)); tab((ox, by + S), (ox + S, by + S), (0, 1))
    cx, cy = ox + S / 2, by + S / 2
    for k in range(4):
        a = k * math.pi / 4
        sol((cx - 8 * math.cos(a), cy - 8 * math.sin(a)), (cx + 8 * math.cos(a), cy + 8 * math.sin(a)))
    d.text((px(ox + 2), px(by + S - 5)), "pen goes in here", fill=110, font=_font(2.4))
    return im


def page_board():
    im, d = _page("EDPOCUS tracker: calibration board", [
        "Mount flat on stiff board. Do not cut the pattern.",
        "Used to calibrate the camera and the projector."])
    b = geom.make_board()
    img = b.generateImage((px(150), px(210)), marginSize=0)
    im.paste(Image.fromarray(img), (px(W_MM / 2 - 75), px(36)))
    return im


def save_pdf(path, settings):
    # the board comes first: with the 3D printed probe and tiles it is the only page needed
    pages = [page_board(), page_tiles(settings["ref_marker_mm"]), page_cube(settings["cube_mm"], settings["cube_marker_mm"])]
    pages[0].save(path, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    return path
