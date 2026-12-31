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

from . import geom, sheets
from .config import Settings, data_dir
from .engine import Engine, LANDMARKS
from .projector import Projector, SimProjector, list_displays
from .server import Server
from .sources import CameraSource, SimScene, SimSource, demo_animation

VIEW_W, VIEW_H = 960, 540
BG, PANEL, INK, MUTED, OK, WARN = "#14181c", "#1d2329", "#e8edf0", "#8c9aa3", "#4cc38a", "#e0a43a"


class App:
    def __init__(self, sim=False, screenshot=None, seconds=0):
        self.sim, self.screenshot, self.seconds = sim, screenshot, seconds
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
            src = CameraSource(self.S["camera_index"], self.S["camera_width"], self.S["camera_height"], self.S["exposure"])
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
        self.root.after(30, self.loop)

    # ------------------------------------------------------------------ setup
    def _style(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=PANEL, foreground=INK, fieldbackground=BG, font=("Segoe UI", 10))
        st.configure("TFrame", background=PANEL)
        st.configure("Bg.TFrame", background=BG)
        st.configure("TLabelframe", background=PANEL, bordercolor="#2c353d")
        st.configure("TLabelframe.Label", background=PANEL, foreground=MUTED, font=("Segoe UI", 9, "bold"))
        st.configure("TLabel", background=PANEL, foreground=INK)
        st.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 9))
        st.configure("Status.TLabel", background=BG, foreground=INK, font=("Segoe UI", 10))
        st.configure("TButton", background="#2a333b", foreground=INK, borderwidth=0, padding=(8, 4))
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
        side = ttk.Frame(main); side.pack(side="right", fill="y", padx=(0, 10), pady=10)
        left = ttk.Frame(main, style="Bg.TFrame"); left.pack(side="left", fill="both", expand=True, padx=(10, 6), pady=10)
        left.pack_propagate(False)
        self.prog = ttk.Progressbar(left, mode="determinate", maximum=1.0); self.prog.pack(side="bottom", fill="x", pady=(6, 0))
        bar = ttk.Frame(left, style="Bg.TFrame"); bar.pack(side="bottom", fill="x", pady=(8, 0))
        self.status = ttk.Label(bar, text="", style="Status.TLabel"); self.status.pack(side="top", anchor="w")
        self.stats = ttk.Label(bar, text="", style="Status.TLabel"); self.stats.pack(side="top", anchor="w")
        box = tk.Frame(left, bg="#000000"); box.pack(side="top", fill="both", expand=True)
        self.view = tk.Label(box, bg="#000000", bd=0)
        self.view.place(x=0, y=0, relwidth=1, relheight=1)   # placed, so the image never resizes its box
        top = ttk.Frame(side); top.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Button(top, text="Print sheets", command=self.print_sheets).pack(side="left")
        ttk.Button(top, text="Stop", command=self.E.cancel).pack(side="right")

        def section(title):
            f = ttk.LabelFrame(side, text=title); f.pack(fill="x", padx=10, pady=5); return f

        # camera
        f = section("1  CAMERA")
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=4)
        self.cam_var = tk.StringVar(value=str(self.S["camera_index"]))
        cb = ttk.Combobox(row, textvariable=self.cam_var, values=[str(i) for i in range(6)], width=4, state="readonly")
        cb.pack(side="left"); cb.bind("<<ComboboxSelected>>", self.switch_camera)
        self.auto_exp = tk.BooleanVar(value=self.S["exposure"] is None)
        ttk.Checkbutton(row, text="Auto exposure", variable=self.auto_exp, command=self.set_exposure).pack(side="left", padx=8)
        self.exp = tk.DoubleVar(value=self.S["exposure"] if self.S["exposure"] is not None else -6)
        sc = ttk.Scale(f, from_=-11, to=-1, variable=self.exp, command=lambda e: self.set_exposure())
        sc.pack(fill="x", padx=8)
        self.b_cal = ttk.Button(f, text="Calibrate camera", command=lambda: self.E.start("cal", self.E.task_camera_calibration()))
        self.b_cal.pack(fill="x", padx=8, pady=4)
        self.l_cal = ttk.Label(f, text="", style="Muted.TLabel"); self.l_cal.pack(anchor="w", padx=8, pady=(0, 4))

        f = section("2  MANNEQUIN")
        self.b_map = ttk.Button(f, text="Map markers", command=lambda: self.E.start("map", self.E.task_map_markers()))
        self.b_map.pack(fill="x", padx=8, pady=4)
        self.l_map = ttk.Label(f, text="", style="Muted.TLabel"); self.l_map.pack(anchor="w", padx=8, pady=(0, 4))

        f = section("3  PROBE")
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=4)
        self.b_prt = ttk.Button(row, text="Printed probe", command=self.E.use_printed_probe)
        self.b_prt.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.b_piv = ttk.Button(row, text="Find tip", command=lambda: self.E.start("pivot", self.E.task_pivot()))
        self.b_piv.pack(side="left", fill="x", expand=True, padx=(2, 0))
        self.l_piv = ttk.Label(f, text="", style="Muted.TLabel"); self.l_piv.pack(anchor="w", padx=8, pady=(0, 4))

        f = section("4  REGISTER")
        g = ttk.Frame(f); g.pack(fill="x", padx=8, pady=4)
        self.b_lm = {}
        for k, (name, label) in enumerate(LANDMARKS):
            b = ttk.Button(g, text=label, command=lambda n=name: self.E.start("touch", self.E.task_touch(n)))
            b.grid(row=k // 2, column=k % 2, sticky="ew", padx=2, pady=2); self.b_lm[name] = b
        g.columnconfigure(0, weight=1); g.columnconfigure(1, weight=1)
        self.b_sweep = ttk.Button(f, text="Surface sweep", command=lambda: self.E.start("sweep", self.E.task_sweep()))
        self.b_sweep.pack(fill="x", padx=8, pady=4)
        self.l_reg = ttk.Label(f, text="", style="Muted.TLabel"); self.l_reg.pack(anchor="w", padx=8, pady=(0, 4))

        f = section("5  PROJECTOR")
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=4)
        self.displays = list_displays()
        names = ["%d: %dx%d%s" % (k, d[2], d[3], " (main)" if d[4] else "") for k, d in enumerate(self.displays)]
        default = self.S.get("projector_display")
        if default is None or default >= len(self.displays):
            default = next((k for k, d in enumerate(self.displays) if not d[4]), len(self.displays) - 1)
        self.disp_var = tk.StringVar(value=names[default] if names else "")
        ttk.Combobox(row, textvariable=self.disp_var, values=names, width=16, state="readonly").pack(side="left")
        self.b_open = ttk.Button(row, text="Open", command=self.toggle_projector); self.b_open.pack(side="right")
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=2)
        self.b_board = ttk.Button(row, text="Capture board", command=lambda: self.E.start("proj", self.E.task_projector_pose()))
        self.b_board.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.b_solve = ttk.Button(row, text="Solve", command=self.E.solve_projector); self.b_solve.pack(side="left", padx=(2, 0))
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=(4, 2))
        self.show = {}
        for k, (key, label) in enumerate([("organs", "Organs"), ("lungs", "Lungs"), ("landmarks", "Landmarks"), ("probe", "Probe"), ("grid", "Grid")]):
            v = tk.BooleanVar(value=self.S["show"].get(key, False)); self.show[key] = v
            ttk.Checkbutton(row, text=label, variable=v, command=self.set_show).grid(row=k // 3, column=k % 3, sticky="w", padx=(0, 6))
        self.l_proj = ttk.Label(f, text="", style="Muted.TLabel"); self.l_proj.pack(anchor="w", padx=8, pady=(0, 4))

        f = section("6  TRAINER")
        ttk.Button(f, text="Open trainer", command=lambda: webbrowser.open(self.S["trainer_url"])).pack(fill="x", padx=8, pady=4)
        row = ttk.Frame(f); row.pack(fill="x", padx=8, pady=(0, 4))
        for label, b in (("◀", "prev"), ("Freeze", "freeze"), ("▶", "next")):
            ttk.Button(row, text=label, command=lambda b=b: self.E.press(b)).pack(side="left", expand=True, fill="x", padx=1)
        self.l_tr = ttk.Label(f, text="", style="Muted.TLabel"); self.l_tr.pack(anchor="w", padx=8, pady=(0, 6))

    # ------------------------------------------------------------------ actions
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
        self.S["camera_index"] = i; self.S.save()
        old = self.E.src
        self.E.src = CameraSource(i, self.S["camera_width"], self.S["camera_height"], self.S["exposure"])
        old.close()

    def set_exposure(self):
        v = None if self.auto_exp.get() else round(float(self.exp.get()), 1)
        self.S["exposure"] = v; self.S.save()
        self.E.src.set_exposure(v)

    def set_show(self):
        for k, v in self.show.items():
            self.S["show"][k] = bool(v.get())
        self.S.save()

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
        try:
            self.S.save()
        except Exception:
            pass
        self.E.running = False
        self.proj.close(); self.E.src.close(); self.server.close()
        self.root.destroy()

    # ------------------------------------------------------------------ refresh
    def loop(self):
        try:
            self._refresh()
        except Exception as e:
            self.E.status = "Error: %s" % e
        if self.screenshot and time.time() - self.t_start > self.seconds:
            self._shoot(); return
        self.root.after(30, self.loop)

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
            self._photo = tk.PhotoImage(data=b"P6 %d %d 255 " % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes(), format="PPM")
            self.view.configure(image=self._photo)
        err = getattr(E.src, "error", None)
        self.status.configure(text=err or E.status, foreground=WARN if err else INK)
        self.prog["value"] = E.progress if E.task is not None else (1.0 if E.progress >= 1 else 0)
        now = time.time()
        ref = E.T_cam_ref is not None and now - E.ref_seen < 0.5
        probe = now - E.cube_seen < 0.3
        info = getattr(E.src, "info", None)
        cfps = getattr(E.src, "fps", 0)
        cam = ("%dx%d camera %.0f fps" % (info[1], info[2], cfps)) if info else "camera starting"
        if info and 0 < cfps < 22 and self.auto_exp.get():
            cam += " (slowed by auto exposure: turn it off or add light)"
        fit = ("mannequin %.1f px, %d tiles" % (E.ref_rms, E.ref_n)) if E.ref_rms is not None else "mannequin: no mapped tiles seen"
        self.stats.configure(text="%s  |  tracking %.0f fps, %.0f ms  |  %s  |  cube faces %d   %s %s" % (
            cam, E.fps, E.step_ms, fit, E.cube_n, "●" if ref else "○", "●" if probe else "○"), foreground=OK if (ref and probe) else MUTED)
        self.l_cal.configure(text=("Calibrated %.2f px" % S["calib_rms"]) if S.get("calib_rms") is not None else "Not calibrated")
        self.l_map.configure(text=("%d markers" % len(E.ref_map)) if E.ref_map else "Not mapped")
        self.l_piv.configure(text="Printed probe, 130 mm" if S["probe"] == "printed" else ("Tip %.0f mm" % np.linalg.norm(E.tip) + (", spread %.1f mm" % S["tip_rms"] if S["tip_rms"] else "")) if S.get("tip_rms") is not None else "Not found")
        touches = S.get("touches") or {}
        for n, b in self.b_lm.items():
            b.configure(style="Done.TButton" if n in touches else "TButton")
        self.l_reg.configure(text=("%.1f mm, scale %.2f" % (S["reg_rms"], S["reg_scale"])) if S.get("registration") is not None and S.get("reg_rms") is not None else "Not registered")
        self.l_proj.configure(text=("Calibrated %.1f px" % S["proj_rms"]) if S.get("proj_rms") is not None else ("Boards %d" % len(E.proj_poses) if E.proj_poses else "Not calibrated"))
        n = self.server.n_clients()
        self.l_tr.configure(text=self.server.error or ("Trainer connected" if n else "Waiting for the trainer (port %d)" % S["port"]),
                            foreground=WARN if self.server.error else (OK if n else MUTED))
        busy = E.task is not None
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
