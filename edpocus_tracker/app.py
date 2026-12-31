"""EDPOCUS Tracker: window and controls."""
import os
import sys
import tempfile
import time
import tkinter as tk
import webbrowser
from tkinter import ttk

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except Exception:
    Image = None
    ImageTk = None

from . import geom, sheets
from .config import Settings, data_dir
from .engine import Engine, LANDMARKS
from .projector import Projector, SimProjector, list_displays
from .server import Server
from .sources import CAMERA_MODES, CameraSource, SimScene, SimSource, demo_animation

VIEW_W, VIEW_H = 960, 540
BG, PANEL, INK, MUTED, OK, WARN = "#14181c", "#1d2329", "#e8edf0", "#8c9aa3", "#4cc38a", "#e0a43a"


class App:
    def __init__(self, sim=False, screenshot=None, seconds=0):
        self.sim, self.screenshot, self.seconds = sim, screenshot, seconds
        self._syncing = False
        self._save_job = None
        self._photo = None
        self._photo_size = None
        self._label_cache = {}
        self._last_busy = None
        if sim:
            os.environ.setdefault("EDPOCUS_TRACKER_DIR", tempfile.mkdtemp())
        self.S = Settings()
        self.root = tk.Tk()
        self.root.title("EDPOCUS Tracker" + (" (simulated camera)" if sim else ""))
        self.root.configure(bg=BG)
        self.root.minsize(1280, 700)
        self._style()
        self.server = Server(self.S["port"])
        if sim:
            self.scene = SimScene()
            self._prefill_sim()
            src = SimSource(self.scene, demo_animation())
            self.proj = SimProjector(self.scene)
        else:
            src = CameraSource(
                self.S["camera_index"], self.S["camera_width"], self.S["camera_height"],
                self.S["exposure"], focus=self.S["focus"], gain=self.S["gain"], mode=self.S["camera_mode"],
            )
            self.proj = Projector()
        self.E = Engine(self.S, src, self.proj, self.server)
        self.E.run_thread()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        for k, b in (("<space>", "freeze"), ("<Right>", "next"), ("<Left>", "prev")):
            self.root.bind(k, lambda e, b=b: self.E.press(b))
        self.t_start = time.time()
        if sim:
            self.proj.open(None); self.b_open.configure(text="Close")
        self.root.after(16, self.loop)

    # ------------------------------------------------------------------ setup
    def _style(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=PANEL, foreground=INK, fieldbackground=BG, font=("Segoe UI", 9))
        st.configure("TFrame", background=PANEL)
        st.configure("Bg.TFrame", background=BG)
        st.configure("TLabelframe", background=PANEL, bordercolor="#2c353d")
        st.configure("TLabelframe.Label", background=PANEL, foreground=MUTED, font=("Segoe UI", 8, "bold"))
        st.configure("TLabel", background=PANEL, foreground=INK)
        st.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 8))
        st.configure("Status.TLabel", background=BG, foreground=INK, font=("Segoe UI", 9))
        st.configure("TButton", background="#2a333b", foreground=INK, borderwidth=0, padding=(6, 2))
        st.map("TButton", background=[("active", "#36414b"), ("disabled", "#20262c")], foreground=[("disabled", "#5d6870")])
        st.configure("Done.TButton", background="#1f4a37")
        st.map("Done.TButton", background=[("active", "#28603f")])
        st.configure("TCheckbutton", background=PANEL, foreground=INK)
        st.map("TCheckbutton", background=[("active", PANEL)])
        st.configure("TCombobox", fieldbackground=BG, background="#2a333b", foreground=INK, arrowcolor=INK,
                     selectbackground=BG, selectforeground=INK)
        st.map("TCombobox", fieldbackground=[("readonly", BG)], foreground=[("readonly", INK)],
               selectbackground=[("readonly", BG)], selectforeground=[("readonly", INK)])
        self.root.option_add("*TCombobox*Listbox.background", BG)
        self.root.option_add("*TCombobox*Listbox.foreground", INK)
        st.configure("Horizontal.TScale", background=PANEL, troughcolor=BG)
        st.configure("Horizontal.TProgressbar", troughcolor=BG, background=OK, bordercolor=BG, lightcolor=OK, darkcolor=OK)

    def _prefill_sim(self):
        sc = self.scene
        s_true = 0.96
        from .engine import Body
        xi = Body().lm["xiphoid"]
        R_wb = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])
        T_world_body = geom.T_of(s_true * R_wb, [-s_true * xi[0], -s_true * xi[2], s_true * 31.0])
        T_body_ref = np.linalg.inv(sc.T_cam_world @ T_world_body)
        self.S.update(K=sc.K, dist=sc.dist, calib_size=list(sc.size), calib_rms=0.05,
                      ref_map={str(i): T for i, T in sc.tiles.items()}, tip=list(sc.tip_local), tip_rms=0.5,
                      registration=T_body_ref, reg_rms=1.0, reg_scale=1 / s_true, camera_width=sc.size[0], camera_height=sc.size[1])
        from .sources import look_at
        T_pc = look_at((-120, 40, 1350), (0, -60, 180), up=(0, 1, 0)) @ geom.T_inv(sc.T_cam_world)
        self.S.update(proj_K=np.array([[2496, 0, 960], [0, 2496, 1010], [0, 0, 1.0]]), proj_dist=np.zeros(5), proj_T=T_pc,
                      proj_size=[1920, 1080], proj_rms=1.0)

    def _build(self):
        r = self.root
        main = ttk.Frame(r, style="Bg.TFrame"); main.pack(fill="both", expand=True)
        # side panel first so a long status line or a big camera image can never push it off the window
        side = ttk.Frame(main); side.pack(side="right", fill="y", padx=(0, 8), pady=4)
        left = ttk.Frame(main, style="Bg.TFrame"); left.pack(side="left", fill="both", expand=True, padx=(8, 6), pady=4)
        left.pack_propagate(False)
        self.prog = ttk.Progressbar(left, mode="determinate", maximum=1.0); self.prog.pack(side="bottom", fill="x", pady=(4, 0))
        bar = ttk.Frame(left, style="Bg.TFrame"); bar.pack(side="bottom", fill="x", pady=(4, 0))
        self.status = ttk.Label(bar, text="", style="Status.TLabel"); self.status.pack(side="top", anchor="w")
        self.stats = ttk.Label(bar, text="", style="Status.TLabel"); self.stats.pack(side="top", anchor="w")
        box = tk.Frame(left, bg="#000000"); box.pack(side="top", fill="both", expand=True)
        self.view = tk.Label(box, bg="#000000", bd=0)
        self.view.place(x=0, y=0, relwidth=1, relheight=1)   # placed, so the image never resizes its box
        top = ttk.Frame(side); top.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(top, text="Print sheets", command=self.print_sheets).pack(side="left")
        ttk.Button(top, text="Stop", command=self.E.cancel).pack(side="right")

        def section(title):
            f = ttk.LabelFrame(side, text=title); f.pack(fill="x", padx=6, pady=2); return f

        def slider_row(parent, label, auto_var, val_var, from_, to_, on_auto, on_slide):
            row = ttk.Frame(parent); row.pack(fill="x", padx=6, pady=0)
            chk = ttk.Checkbutton(row, text=label, variable=auto_var, width=6, command=on_auto)
            chk.pack(side="left")
            lbl = ttk.Label(row, text="auto" if auto_var.get() else "%.0f" % val_var.get(), style="Muted.TLabel", width=4, anchor="e")
            lbl.pack(side="right", padx=(3, 0))
            sc = ttk.Scale(row, from_=from_, to=to_, variable=val_var, command=on_slide)
            sc.pack(side="left", fill="x", expand=True, padx=(2, 2))
            return chk, sc, lbl

        # camera
        self._syncing = True
        f = section("1  CAMERA")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(1, 1))
        self.cam_var = tk.StringVar(value=str(self.S["camera_index"]))
        cb = ttk.Combobox(row, textvariable=self.cam_var, values=[str(i) for i in range(6)], width=3, state="readonly")
        cb.pack(side="left"); cb.bind("<<ComboboxSelected>>", self.switch_camera)
        cur_mode = self.S["camera_mode"] if self.S["camera_mode"] in CAMERA_MODES else "auto"
        self.mode_var = tk.StringVar(value=cur_mode)
        mb = ttk.Combobox(row, textvariable=self.mode_var, values=CAMERA_MODES, width=11, state="readonly")
        mb.pack(side="left", padx=(4, 4)); mb.bind("<<ComboboxSelected>>", self.switch_camera_mode)
        self.b_driver = ttk.Button(row, text="Driver...", command=self.open_camera_driver)
        self.b_driver.pack(side="right")
        if self.sim or os.name != "nt":
            self.b_driver.state(["disabled"])

        self.auto_exp = tk.BooleanVar(value=self.S["exposure"] is None)
        self.exp = tk.DoubleVar(value=self.S["exposure"] if self.S["exposure"] is not None else -6)
        _, _, self.l_exp = slider_row(f, "Exp", self.auto_exp, self.exp, -13, -1, self._on_exp_auto, self._on_exp_slide)

        self.auto_gain = tk.BooleanVar(value=self.S["gain"] is None)
        self.gain = tk.DoubleVar(value=self.S["gain"] if self.S["gain"] is not None else 128)
        _, _, self.l_gain = slider_row(f, "Gain", self.auto_gain, self.gain, 0, 255, self._on_gain_auto, self._on_gain_slide)

        self.auto_focus = tk.BooleanVar(value=self.S["focus"] is None)
        self.focus = tk.DoubleVar(value=self.S["focus"] if self.S["focus"] is not None else 0)
        _, _, self.l_focus = slider_row(f, "Focus", self.auto_focus, self.focus, 0, 255, self._on_focus_auto, self._on_focus_slide)
        self._syncing = False

        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(2, 2))
        self.b_cal = ttk.Button(row, text="Calibrate camera", command=lambda: self.E.start("cal", self.E.task_camera_calibration()))
        self.b_cal.pack(side="left")
        self.l_cal = ttk.Label(row, text="", style="Muted.TLabel"); self.l_cal.pack(side="right")

        f = section("2  MANNEQUIN")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=2)
        self.b_map = ttk.Button(row, text="Map markers", command=lambda: self.E.start("map", self.E.task_map_markers()))
        self.b_map.pack(side="left")
        self.l_map = ttk.Label(row, text="", style="Muted.TLabel"); self.l_map.pack(side="right")

        f = section("3  PROBE")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(2, 1))
        self.b_prt = ttk.Button(row, text="Printed probe", command=self.E.use_printed_probe)
        self.b_prt.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.b_piv = ttk.Button(row, text="Find tip", command=lambda: self.E.start("pivot", self.E.task_pivot()))
        self.b_piv.pack(side="left", fill="x", expand=True, padx=(2, 0))
        self.l_piv = ttk.Label(f, text="", style="Muted.TLabel"); self.l_piv.pack(anchor="w", padx=6, pady=(0, 2))

        f = section("4  REGISTER")
        g = ttk.Frame(f); g.pack(fill="x", padx=6, pady=(2, 1))
        self.b_lm = {}
        for k, (name, label) in enumerate(LANDMARKS):
            b = ttk.Button(g, text=label, command=lambda n=name: self.E.start("touch", self.E.task_touch(n)))
            b.grid(row=k // 2, column=k % 2, sticky="ew", padx=2, pady=1); self.b_lm[name] = b
        g.columnconfigure(0, weight=1); g.columnconfigure(1, weight=1)
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(1, 2))
        self.b_sweep = ttk.Button(row, text="Surface sweep", command=lambda: self.E.start("sweep", self.E.task_sweep()))
        self.b_sweep.pack(side="left")
        self.l_reg = ttk.Label(row, text="", style="Muted.TLabel"); self.l_reg.pack(side="right")

        f = section("5  PROJECTOR")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(2, 1))
        self.displays = list_displays()
        names = ["%d: %dx%d%s" % (k, d[2], d[3], " (main)" if d[4] else "") for k, d in enumerate(self.displays)]
        default = self.S.get("projector_display")
        if default is None or default >= len(self.displays):
            default = next((k for k, d in enumerate(self.displays) if not d[4]), len(self.displays) - 1)
        self.disp_var = tk.StringVar(value=names[default] if names else "")
        ttk.Combobox(row, textvariable=self.disp_var, values=names, width=16, state="readonly").pack(side="left")
        self.b_open = ttk.Button(row, text="Open", command=self.toggle_projector); self.b_open.pack(side="right")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=1)
        self.b_board = ttk.Button(row, text="Capture board", command=lambda: self.E.start("proj", self.E.task_projector_pose()))
        self.b_board.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.b_solve = ttk.Button(row, text="Solve", command=self.E.solve_projector); self.b_solve.pack(side="left", padx=(2, 0))
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(1, 1))
        self.show = {}
        for k, (key, label) in enumerate([("organs", "Organs"), ("lungs", "Lungs"), ("landmarks", "Landmarks"), ("probe", "Probe"), ("grid", "Grid")]):
            v = tk.BooleanVar(value=self.S["show"].get(key, False)); self.show[key] = v
            ttk.Checkbutton(row, text=label, variable=v, command=self.set_show).grid(row=k // 3, column=k % 3, sticky="w", padx=(0, 4))
        self.l_proj = ttk.Label(f, text="", style="Muted.TLabel"); self.l_proj.pack(anchor="w", padx=6, pady=(0, 2))

        f = section("6  TRAINER")
        row = ttk.Frame(f); row.pack(fill="x", padx=6, pady=(2, 1))
        ttk.Button(row, text="Open trainer", command=lambda: webbrowser.open(self.S["trainer_url"])).pack(side="left", padx=(0, 4))
        for label, b in (("◀", "prev"), ("Freeze", "freeze"), ("▶", "next")):
            ttk.Button(row, text=label, command=lambda b=b: self.E.press(b)).pack(side="left", expand=True, fill="x", padx=1)
        self.l_tr = ttk.Label(f, text="", style="Muted.TLabel"); self.l_tr.pack(anchor="w", padx=6, pady=(0, 2))

    # ------------------------------------------------------------------ actions
    def _save_later(self):
        if self._save_job is not None:
            try:
                self.root.after_cancel(self._save_job)
            except Exception:
                pass
        self._save_job = self.root.after(350, self._flush_save)

    def _flush_save(self):
        self._save_job = None
        try:
            self.S.save()
        except Exception:
            pass

    def _set_label(self, widget, text, foreground=None):
        key = (text, foreground)
        if self._label_cache.get(widget) == key:
            return
        self._label_cache[widget] = key
        if foreground is not None:
            widget.configure(text=text, foreground=foreground)
        else:
            widget.configure(text=text)

    def print_sheets(self):
        p = data_dir() / "EDPOCUS tracker sheets.pdf"
        sheets.save_pdf(str(p), self.S)
        self.E.status = "Saved %s" % p
        try:
            os.startfile(str(p))  # type: ignore[attr-defined]
        except Exception:
            pass

    def switch_camera(self, _=None):
        if self.sim:
            return
        i = int(self.cam_var.get())
        self.S["camera_index"] = i
        self._save_later()
        self.E.src.reconfigure(index=i)

    def switch_camera_mode(self, _=None):
        if self.sim:
            return
        mode = self.mode_var.get()
        self.S["camera_mode"] = mode
        self._save_later()
        self.E.src.reconfigure(mode=mode)

    def open_camera_driver(self):
        if self.sim:
            return
        if not self.E.src.open_settings():
            self.E.status = "Driver settings dialog requires a DirectShow mode (pick auto, 1080p, or 720p)"

    def _on_exp_auto(self):
        if self._syncing:
            return
        self.set_exposure()

    def _on_exp_slide(self, _=None):
        if self._syncing:
            return
        if self.auto_exp.get():
            self.auto_exp.set(False)
        self.set_exposure()

    def set_exposure(self):
        v = None if self.auto_exp.get() else round(float(self.exp.get()), 1)
        self.S["exposure"] = v
        self._save_later()
        self.E.src.set_exposure(v)
        self._set_label(self.l_exp, "auto" if v is None else "%.0f" % round(v))

    def _on_gain_auto(self):
        if self._syncing:
            return
        self.set_gain()

    def _on_gain_slide(self, _=None):
        if self._syncing:
            return
        if self.auto_gain.get():
            self.auto_gain.set(False)
        self.set_gain()

    def set_gain(self):
        v = None if self.auto_gain.get() else round(float(self.gain.get()), 0)
        self.S["gain"] = v
        self._save_later()
        self.E.src.set_gain(v)
        self._set_label(self.l_gain, "auto" if v is None else "%.0f" % v)

    def _on_focus_auto(self):
        if self._syncing:
            return
        if not self.auto_focus.get():
            fv = self.E.src.read_focus()
            if fv is not None and 0 <= fv <= 255:
                self._syncing = True
                self.focus.set(round(fv))
                self._syncing = False
        self.set_focus()

    def _on_focus_slide(self, _=None):
        if self._syncing:
            return
        if self.auto_focus.get():
            self.auto_focus.set(False)
        self.set_focus()

    def set_focus(self):
        v = None if self.auto_focus.get() else round(float(self.focus.get()), 0)
        self.S["focus"] = v
        self._save_later()
        self.E.src.set_focus(v)
        self._set_label(self.l_focus, "auto" if v is None else "%.0f" % v)

    def set_show(self):
        for k, v in self.show.items():
            self.S["show"][k] = bool(v.get())
        self._save_later()

    def toggle_projector(self):
        if self.proj.is_open():
            self.proj.close(); self.b_open.configure(text="Open"); return
        name = self.disp_var.get()
        k = int(name.split(":")[0]) if name else 0
        self.S["projector_display"] = k; self.S.save()
        self.proj.open(self.displays[k] if self.displays else (0, 0, 1920, 1080))
        self.b_open.configure(text="Close")
        ps = self.S.get("proj_size")
        if ps and tuple(ps) != tuple(self.proj.size()):
            self.E.status = "This display's size differs from the calibration: capture the board again"

    def quit(self):
        if self._save_job is not None:
            try:
                self.root.after_cancel(self._save_job)
            except Exception:
                pass
            self._save_job = None
        try:
            self.S.save()
        except Exception:
            pass
        self.E.running = False
        self.proj.close(); self.E.src.close(); self.server.close()
        self.root.destroy()

    # ------------------------------------------------------------------ refresh
    def loop(self):
        t0 = time.perf_counter()
        try:
            self._refresh()
        except Exception as e:
            self.E.status = "Error: %s" % e
        if self.screenshot and time.time() - self.t_start > self.seconds:
            self._shoot(); return
        delay = max(4, int(16 - (time.perf_counter() - t0) * 1000))
        self.root.after(delay, self.loop)

    def _refresh(self):
        E, S = self.E, self.S
        E.tick()
        self.proj.pump()
        with E.lock:
            frame, count = E.frame, E.frame_count
        vw = max(320, self.view.master.winfo_width()); vh = max(180, self.view.master.winfo_height())
        if frame is not None and (count, vw, vh) != getattr(self, "_drawn", None):
            self._drawn = (count, vw, vh)
            h, w = frame.shape[:2]
            img = E.overlay(frame, min(vw / w, vh / h, 1.0))
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if ImageTk is not None and Image is not None:
                sz = (rgb.shape[0], rgb.shape[1])
                if self._photo_size == sz and self._photo is not None:
                    self._photo.paste(Image.fromarray(rgb))
                else:
                    self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                    self._photo_size = sz
                    self.view.configure(image=self._photo)
            else:
                self._photo = tk.PhotoImage(data=b"P6 %d %d 255 " % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes(), format="PPM")
                self._photo_size = None
                self.view.configure(image=self._photo)
        err = getattr(E.src, "error", None)
        self._set_label(self.status, err or E.status, foreground=WARN if err else INK)
        pval = E.progress if E.task is not None else (1.0 if E.progress >= 1 else 0)
        if getattr(self, "_last_prog", None) != pval:
            self._last_prog = pval
            self.prog["value"] = pval
        now = time.time()
        ref = E.T_cam_ref is not None and now - E.ref_seen < 0.5
        probe = now - E.cube_seen < 0.3
        info = getattr(E.src, "info", None)
        cfps = getattr(E.src, "fps", 0)
        codec = getattr(E.src, "codec", "") or ""
        backend = getattr(E.src, "backend", "") or ""
        tag = " ".join(dict.fromkeys(p for p in (codec, backend) if p))
        if info:
            cam = ("%dx%d %s %.0f fps" % (info[1], info[2], tag, cfps)) if tag else ("%dx%d camera %.0f fps" % (info[1], info[2], cfps))
            if codec in ("YUY2", "YUYV", "UYVY") and 0 < cfps < 20:
                cam += " (uncompressed: try 720p or MSMF)"
            elif 0 < cfps < 22 and self.auto_exp.get():
                cam += " (slowed by auto exp: uncheck Exp & raise Gain)"
            elif 0 < E.luma < 35:
                cam += " (too dark: raise Gain or Exp)"
            elif E.luma > 230:
                cam += " (too bright: lower Exp)"
            elif 0 < E.sharpness < 20:
                cam += " (soft image: check Focus)"
        else:
            cam = "camera starting"
        sharp_s = ("sharp %.0f" % E.sharpness) if E.sharpness > 0 else "sharp --"
        fit = ("mannequin %.1f px, %d tiles" % (E.ref_rms, E.ref_n)) if E.ref_rms is not None else "mannequin: no mapped tiles seen"
        self._set_label(
            self.stats,
            "%s  |  track %.0f fps, %.0f ms  |  %s  |  %s  |  cube faces %d   %s %s" % (
                cam, E.fps, E.step_ms, sharp_s, fit, E.cube_n, "●" if ref else "○", "●" if probe else "○"),
            foreground=OK if (ref and probe) else MUTED,
        )
        self._set_label(self.l_cal, ("Calibrated %.2f px" % S["calib_rms"]) if S.get("calib_rms") is not None else "Not calibrated")
        self._set_label(self.l_map, ("%d markers" % len(E.ref_map)) if E.ref_map else "Not mapped")
        self._set_label(self.l_piv, "Printed probe, 130 mm" if S["probe"] == "printed" else ("Tip %.0f mm" % np.linalg.norm(E.tip) + (", spread %.1f mm" % S["tip_rms"] if S["tip_rms"] else "")) if S.get("tip_rms") is not None else "Not found")
        touches = S.get("touches") or {}
        for n, b in self.b_lm.items():
            st_name = "Done.TButton" if n in touches else "TButton"
            if self._label_cache.get(b) != st_name:
                self._label_cache[b] = st_name
                b.configure(style=st_name)
        self._set_label(self.l_reg, ("%.1f mm, scale %.2f" % (S["reg_rms"], S["reg_scale"])) if S.get("registration") is not None and S.get("reg_rms") is not None else "Not registered")
        self._set_label(self.l_proj, ("Calibrated %.1f px" % S["proj_rms"]) if S.get("proj_rms") is not None else ("Boards %d" % len(E.proj_poses) if E.proj_poses else "Not calibrated"))
        n = self.server.n_clients()
        self._set_label(
            self.l_tr,
            self.server.error or ("Trainer connected" if n else "Waiting (port %d)" % S["port"]),
            foreground=WARN if self.server.error else (OK if n else MUTED),
        )
        busy = E.task is not None
        if busy != self._last_busy:
            self._last_busy = busy
            for b in [self.b_cal, self.b_map, self.b_prt, self.b_piv, self.b_sweep, self.b_board, self.b_solve, *self.b_lm.values()]:
                b.state(["disabled"] if busy else ["!disabled"])

    def _shoot(self):
        self.root.update()
        try:
            from PIL import ImageGrab
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            w, h = self.root.winfo_width(), self.root.winfo_height()
            ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(self.screenshot)
        except Exception as e:
            with open(self.screenshot + ".txt", "w") as f:
                f.write("screenshot failed: %s\n" % e)
        with E_lock_free(self.E) as fr:
            if fr is not None:
                cv2.imwrite(os.path.splitext(self.screenshot)[0] + "_camera.jpg", self.E.overlay(fr))
        if self.proj.last is not None:
            cv2.imwrite(os.path.splitext(self.screenshot)[0] + "_projector.jpg", self.proj.last)
        with open(os.path.splitext(self.screenshot)[0] + "_state.txt", "w") as f:
            f.write("fps %.1f\nstep_ms %.1f\nstatus %s\nmsg %s\nclients %d\n" % (self.E.fps, self.E.step_ms, self.E.status, self.E.msg, self.server.n_clients()))
        self.quit()

    def run(self):
        self.root.mainloop()


class E_lock_free:
    def __init__(self, E):
        self.E = E

    def __enter__(self):
        with self.E.lock:
            return self.E.frame

    def __exit__(self, *a):
        return False


def main(argv=None):
    import argparse
    if sys.stdout is None:                      # windowed build: no console
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser(prog="EDPOCUS-Tracker")
    ap.add_argument("--sim", action="store_true", help="use a simulated camera and projector")
    ap.add_argument("--selftest", metavar="REPORT", help="run the end-to-end test on the simulated camera and exit")
    ap.add_argument("--screenshot", metavar="PNG", help="open the window, wait, save a screenshot and exit")
    ap.add_argument("--seconds", type=float, default=6.0)
    a = ap.parse_args(argv)
    if a.selftest:
        from . import selftest
        ok, _, _ = selftest.run(a.selftest)
        sys.exit(0 if ok else 1)
    App(sim=a.sim, screenshot=a.screenshot, seconds=a.seconds).run()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)          # background camera / server threads may sit in native code: do not wait for them
