"""Printed probe -> assets/probe.npz: cross-section hulls every few mm, in the tracker's cube frame.
Usage: python tools/extract_probe.py Probe.stl edpocus_tracker/assets/probe.npz
The STL is the print file: marker cube on the bed (z 0-40), scanning face up at z = 150."""
import sys

import numpy as np


def load(path):
    b = open(path, "rb").read(); n = int(np.frombuffer(b[80:84], "<u4")[0])
    return np.frombuffer(b[84:84 + 50 * n], np.uint8).reshape(n, 50)[:, 12:48].copy().view("<f4").reshape(n, 3, 3).astype(float)


def section(tri, z):
    P = []
    for i in range(3):
        a, b = tri[:, i], tri[:, (i + 1) % 3]
        m = (a[:, 2] - z) * (b[:, 2] - z) < 0
        t = (z - a[m, 2]) / (b[m, 2] - a[m, 2])
        P.append(a[m, :2] + t[:, None] * (b[m, :2] - a[m, :2]))
    return np.vstack(P)


def ring(P, n=28):
    """Support points of the section in n directions (all sections of this probe are close to convex)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.01
    return P[np.argmax(P @ np.array([np.cos(a), np.sin(a)]), 0)]


def main(src, dst):
    tri = load(src)
    zs = np.concatenate([[0.8, 20, 39.5], np.arange(42, 149.5, 4), [147, 149, 149.9]])
    zs = np.unique(np.round(zs, 2))
    rings = []
    for z in zs:
        q = ring(section(tri, z + 1e-3))
        # print file (x, y, z) -> tracker cube frame: +y away from the scanning face, +x = face 11, origin = cube centre
        rings.append(np.stack([SX * q[:, 0], np.full(len(q), 20.0 - z), SZ * q[:, 1]], 1))
    np.savez_compressed(dst, rings=np.array(rings, np.float32), tip=np.array([0, -130.0, 0]))
    print(len(zs), "sections; y", rings[-1][0, 1], "to", rings[0][0, 1])


SX, SZ = -1, -1     # the print file is the design turned half a turn about y (checked against the design mesh)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
