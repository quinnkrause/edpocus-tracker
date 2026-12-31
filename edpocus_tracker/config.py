"""Settings and calibration results, kept in Documents/EDPOCUS Tracker/settings.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np

DEFAULTS = {
    "camera_index": 0,
    "camera_width": 1920,
    "camera_height": 1080,
    "camera_mode": "auto",       # auto, 1080p 60, 1080p 30, 720p 60, 720p 30, 1080p MSMF, 720p MSMF
    "exposure": None,            # None = automatic; else the driver's exposure value (Windows: about -13 .. -1)
    "focus": None,               # None = autofocus; else manual focus (0 .. 255)
    "gain": None,                # None = automatic/default gain; else manual gain (0 .. 255)
    "fov_diag_deg": 70.0,        # used until the camera is calibrated
    "K": None, "dist": None, "calib_size": None, "calib_rms": None,
    "ref_marker_mm": 60.0,       # mannequin tiles (Phase 1 sheet 1)
    "ref_map": None,             # id -> 4x4 marker frame in the reference frame
    "cube_mm": 40.0, "cube_marker_mm": 32.0,
    "setup": 2,                  # 2 = the 3D printed probe and mannequin tiles
    "probe": "printed",          # "printed", or "pen" after Find tip
    "tip": [0.0, -130.0, 0.0], "tip_rms": None,
    "touches": {},               # landmark name -> point in the reference frame
    "registration": None,        # 4x4 reference -> body (with scale)
    "reg_rms": None, "reg_scale": None,
    "projector_display": None,
    "proj_K": None, "proj_dist": None, "proj_T": None, "proj_size": None, "proj_rms": None,
    "port": 8765,
    "trainer_url": "https://edpocus.com/pocus/?tracker=auto",
    "show": {"organs": True, "lungs": False, "landmarks": True, "probe": True, "grid": False},
}


def data_dir():
    d = Path(os.environ.get("EDPOCUS_TRACKER_DIR", Path.home() / "Documents" / "EDPOCUS Tracker"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def asset(name):
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    p = base / "assets" / name
    if not p.exists():
        p = base / "edpocus_tracker" / "assets" / name
    return p


def _enc(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


class Settings(dict):
    def __init__(self, path=None):
        super().__init__(json.loads(json.dumps(DEFAULTS)))
        self.path = Path(path) if path else data_dir() / "settings.json"
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                for k, v in saved.items():
                    if k == "show" and isinstance(v, dict):
                        self["show"].update(v)
                    else:
                        self[k] = v
                if saved.get("setup", 1) < 2:
                    # first start with the printed parts: the paper cube's tip, tile map and body fit no longer apply;
                    # the camera and projector calibrations do
                    for k in ("probe", "tip", "tip_rms", "cube_mm", "cube_marker_mm", "ref_marker_mm", "ref_map",
                              "touches", "registration", "reg_rms", "reg_scale"):
                        self[k] = json.loads(json.dumps(DEFAULTS[k]))
                    self["setup"] = 2
            except Exception:
                pass

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_enc(dict(self)), indent=1))
        os.replace(tmp, self.path)

    # typed getters
    def arr(self, key):
        v = self.get(key)
        return None if v is None else np.array(v, float)

    def ref_map(self):
        m = self.get("ref_map")
        return None if not m else {int(k): np.array(v, float) for k, v in m.items()}
