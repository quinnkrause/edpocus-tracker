"""Build edpocus_tracker/assets/body.npz from the trainer's CT trunk (pocus/data/regions/ct_trunk).
Frame: the simulator's body frame, mm, x patient-left +, y anterior -, z cranial +."""
import json, gzip, base64, sys, numpy as np
from scipy import ndimage
SRC = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/meridian-echo/pocus/data/regions/ct_trunk'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'edpocus_tracker/assets/body.npz'
A = json.load(open(f'{SRC}/anatomy.json')); G = A['grids']['torso']
o, s, (nx, ny, nz) = np.array(G['origin']), G['spacing'], G['shape']
lab = np.frombuffer(gzip.decompress(base64.b64decode(open(f"{SRC}/{G['file']}").read())), np.uint8).reshape(nz, ny, nx)  # x fastest
def ijk2xyz(k, j, i): return np.stack([o[0] + i * s, o[1] + j * s, o[2] + k * s], -1)
key = {l['key']: l['id'] for l in A['labels']}
body = lab > 0
# skin mesh
M = json.load(open(f'{SRC}/skin.mesh.json'))
P = np.frombuffer(base64.b64decode(M['p']), np.float32).reshape(-1, 3).astype(np.float64)
I = np.frombuffer(base64.b64decode(M['i']), np.uint32).reshape(-1, 3) if len(M['i']) % 4 == 0 else None
print('mesh pts', P.shape, P.min(0).round(1), P.max(0).round(1), 'grid box', o, o + s * np.array([nx - 1, ny - 1, nz - 1]))
def skin_front(x, z):
    """first body voxel from the anterior side (min y) at (x, z) -> skin point"""
    i, k = int(round((x - o[0]) / s)), int(round((z - o[2]) / s))
    col = body[k, :, i]; j = np.argmax(col)
    return np.array([x, o[1] + j * s, z])
def vox(name):
    k, j, i = np.nonzero(lab == key[name]); return ijk2xyz(k, j, i)
st = vox('sternum'); mid = st[np.abs(st[:, 0]) < 25]
notch = mid[mid[:, 2] > np.percentile(mid[:, 2], 99.5)].mean(0)
xiph = mid[mid[:, 2] < np.percentile(mid[:, 2], 0.5)].mean(0)
pel = vox('pelvic_bone')
def asis(sign):
    q = pel[((pel[:, 0] - notch[0]) * sign > 60) & (pel[:, 2] > 890) & (pel[:, 2] < 975)]   # ilium, above the hip joint
    q = q[q[:, 1] < np.percentile(q[:, 1], 0.5)]          # its most anterior part = ASIS
    return q.mean(0)
L = {'sternal_notch': skin_front(notch[0], notch[2] + 3), 'xiphoid': skin_front(xiph[0], xiph[2]),
     'asis_r': skin_front(*asis(-1)[[0, 2]]), 'asis_l': skin_front(*asis(1)[[0, 2]])}
# umbilicus: deepest point (max y) of the anterior midline profile between xiphoid and pubis
zs = np.arange(xiph[2] - 40, xiph[2] - 260, -s); prof = np.array([skin_front(0, z)[1] for z in zs])
sm = ndimage.uniform_filter1d(prof, 9); dip = prof - sm
k = int(np.argmax(dip)); print('umbilicus dip %.1f mm at z %.0f' % (dip[k], zs[k]))
if dip[k] > 2.5: L['umbilicus'] = skin_front(0, zs[k])
for n, p in L.items(): print('%-14s' % n, p.round(1))
# organ outlines: boundary voxels, subsampled
ORG = [('heart', ['heart_ct'], (70, 70, 240)), ('liver', ['liver'], (40, 110, 190)), ('gallbladder', ['gallbladder'], (70, 200, 70)),
       ('spleen', ['spleen'], (190, 90, 190)), ('kidney', ['kidney'], (210, 200, 60)), ('bladder', ['urine', 'bladder_wall'], (60, 210, 230)),
       ('aorta', ['abd_aorta'], (40, 40, 170)), ('ivc', ['ivc_abd'], (210, 120, 50)), ('lung', ['lung_r', 'lung_l'], (200, 200, 200))]   # BGR
org_pts, org_id, names, cols = [], [], [], []
rng = np.random.default_rng(0)
for n, keys, col in ORG:
    m = np.isin(lab, [key[k] for k in keys]);
    if not m.any(): continue
    m = ndimage.binary_opening(m, iterations=1) if n not in ('aorta', 'ivc', 'gallbladder') else m
    edge = m & ~ndimage.binary_erosion(m)
    k_, j_, i_ = np.nonzero(edge); p = ijk2xyz(k_, j_, i_)
    if len(p) > 6000: p = p[rng.choice(len(p), 6000, replace=False)]
    org_pts.append(p.astype(np.float32)); org_id.append(np.full(len(p), len(names), np.uint8)); names.append(n); cols.append(col)
    print(n, len(p))
# skin points for surface refinement: anterior half, subsampled with normals
Pn = P.copy(); front = Pn[:, 1] < np.percentile(Pn[:, 1], 70)
idx = np.nonzero(front)[0]; idx = idx[rng.choice(len(idx), min(25000, len(idx)), replace=False)]
# normals from the label volume gradient (outward)
d = ndimage.gaussian_filter(body.astype(np.float32), 1.2)
g = np.stack(np.gradient(d), -1)  # d/dk, d/dj, d/di
sp = P[idx]; kk = np.clip(((sp[:, 2] - o[2]) / s).round().astype(int), 0, nz - 1); jj = np.clip(((sp[:, 1] - o[1]) / s).round().astype(int), 0, ny - 1); ii = np.clip(((sp[:, 0] - o[0]) / s).round().astype(int), 0, nx - 1)
gn = -g[kk, jj, ii][:, ::-1]; gn /= np.linalg.norm(gn, axis=1, keepdims=True) + 1e-9
np.savez_compressed(OUT, landmark_names=np.array(list(L)), landmarks=np.array(list(L.values()), np.float32),
    organ_pts=np.concatenate(org_pts), organ_id=np.concatenate(org_id), organ_names=np.array(names), organ_colors=np.array(cols, np.uint8),
    skin_pts=sp.astype(np.float32), skin_nrm=gn.astype(np.float32),
    windows_names=np.array(['gallbladder', 'morison', 'kidney_r', 'porta_hepatis']),
    windows=np.array([A['landmarks'][k] for k in ['gb_center_skin', 'morison_skin', 'kidney_r_skin', 'porta_hepatis_skin']], np.float32),
    attribution=np.array('CT: TotalSegmentator dataset case s1045 (CC BY 4.0)'))
import os; print('wrote', OUT, os.path.getsize(OUT) // 1024, 'KB')
