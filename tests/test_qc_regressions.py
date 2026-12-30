"""QC regression tests for EDPOCUS Tracker failure modes, safety gates, and thread safety."""
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from edpocus_tracker import geom
from edpocus_tracker.config import Settings
from edpocus_tracker.engine import Engine, _bin_to_gray, _gray_to_bin
from edpocus_tracker.projector import Projector, SimProjector, find_projector_display
from edpocus_tracker.sources import SimScene, SimSource


class FakeSource:
    def __init__(self):
        self.info = None
        self.fps = 0.0
        self.error = None

    def latest(self):
        return None, 0.0, 0

    def set_exposure(self, v):
        pass

    def close(self):
        pass


class TestQCRegressions(unittest.TestCase):
    def _make_engine(self):
        tmp = tempfile.mkdtemp()
        S = Settings(os.path.join(tmp, "settings.json"))
        E = Engine(S, FakeSource())
        return tmp, S, E

    def test_default_exposure_starts_with_auto_exposure_off(self):
        tmp = tempfile.mkdtemp()
        S = Settings(os.path.join(tmp, "settings.json"))
        self.assertIsNotNone(S["exposure"])
        self.assertEqual(S["exposure"], -6.0)

    def test_gray_code_roundtrip(self):
        for n in range(1, 512):
            g = _bin_to_gray(n)
            self.assertEqual(_gray_to_bin(g), n)
        # Adjacent codes differ by exactly 1 bit
        for n in range(1, 511):
            diff = _bin_to_gray(n) ^ _bin_to_gray(n + 1)
            self.assertEqual(bin(diff).count("1"), 1)

    def test_bad_camera_calibration_does_not_overwrite_good(self):
        _, S, E = self._make_engine()
        good_K = np.array([[1500.0, 0.0, 960.0], [0.0, 1500.0, 540.0], [0.0, 0.0, 1.0]])
        good_dist = np.zeros(5)
        S.update(K=good_K, dist=good_dist, calib_size=[1920, 1080], calib_rms=0.25)
        S.save()
        E._load_camera()

        # Inject a fake calibration view and force calibrateCamera to return high RMS (1.42 px)
        fake_gray = np.zeros((1080, 1920), np.uint8)
        obj = np.zeros((12, 3), np.float32)
        img = np.zeros((12, 2), np.float32)
        bad_K = np.array([[999.0, 0.0, 100.0], [0.0, 999.0, 100.0], [0.0, 0.0, 1.0]])

        with patch("cv2.calibrateCamera", return_value=(1.42, bad_K, np.ones(5), [], [])):
            gen = E.task_camera_calibration(target=1)
            cc = np.arange(24, dtype=np.float32).reshape(12, 1, 2)
            ci = np.arange(12, dtype=np.int32).reshape(12, 1)
            E.board_det = type("Det", (), {"detectBoard": staticmethod(lambda g: (cc, ci, None, None))})()
            E.board = type("Brd", (), {"matchImagePoints": staticmethod(lambda c, i: (obj, img))})()
            E._task_frames = [(time.time() + 0.05, fake_gray, {}, None, None, None, None)]
            next(gen)
            E._task_frames = [(time.time() + 0.15, fake_gray, {}, None, None, None, None)]
            for _ in gen:
                pass

        self.assertIn("rejected", E.status.lower())
        np.testing.assert_allclose(S.arr("K"), good_K)
        self.assertAlmostEqual(S["calib_rms"], 0.25)

    def test_good_camera_calibration_marks_downstream_stale(self):
        _, S, E = self._make_engine()
        S.update(ref_map={"0": np.eye(4).tolist()}, registration=np.eye(4).tolist(),
                 proj_T=np.eye(4).tolist(), map_stale=False, reg_stale=False, proj_stale=False)
        S.save()
        fake_gray = np.zeros((1080, 1920), np.uint8)
        obj = np.zeros((12, 3), np.float32)
        img = np.zeros((12, 2), np.float32)
        new_K = np.array([[1600.0, 0.0, 960.0], [0.0, 1600.0, 540.0], [0.0, 0.0, 1.0]])
        cc = np.arange(24, dtype=np.float32).reshape(12, 1, 2)
        ci = np.arange(12, dtype=np.int32).reshape(12, 1)

        with patch("cv2.calibrateCamera", return_value=(0.35, new_K, np.zeros(5), [], [])):
            E.board_det = type("Det", (), {"detectBoard": staticmethod(lambda g: (cc, ci, None, None))})()
            E.board = type("Brd", (), {"matchImagePoints": staticmethod(lambda c, i: (obj, img))})()
            gen = E.task_camera_calibration(target=1)
            E._task_frames = [(time.time() + 0.05, fake_gray, {}, None, None, None, None)]
            next(gen)
            E._task_frames = [(time.time() + 0.15, fake_gray, {}, None, None, None, None)]
            for _ in gen:
                pass

        self.assertTrue(S["map_stale"])
        self.assertTrue(S["reg_stale"])
        self.assertTrue(S["proj_stale"])
        self.assertAlmostEqual(S["calib_rms"], 0.35)

    def test_pivot_clears_stale_registration(self):
        _, S, E = self._make_engine()
        S.update(touches={"xiphoid": [1.0, 2.0, 3.0]}, registration=np.eye(4).tolist(),
                 reg_rms=2.0, reg_scale=1.0)
        S.save()
        E._load_camera()

        # Build 25 synthetic rigid poses pivoting cleanly around [100, 200, 300] with tip [0, -120, 0]
        tip_true = np.array([0.0, -120.0, 0.0])
        piv_true = np.array([100.0, 200.0, 300.0])
        rng = np.random.default_rng(7)
        frames = []
        t0 = time.time()
        for k in range(25):
            a1 = np.radians(25.0 * np.sin(k * 0.4))
            a2 = np.radians(25.0 * np.cos(k * 0.35))
            Rx = np.array([[1, 0, 0], [0, np.cos(a1), -np.sin(a1)], [0, np.sin(a1), np.cos(a1)]])
            Rz = np.array([[np.cos(a2), -np.sin(a2), 0], [np.sin(a2), np.cos(a2), 0], [0, 0, 1.0]])
            R = Rx @ Rz
            t = piv_true - R @ tip_true
            T = geom.T_of(R, t)
            frames.append((t0 + 0.05 + k * 0.001, None, {}, None, None, T, np.eye(4)))
        E._task_frames = frames
        gen = E.task_pivot(seconds=0.01)
        try:
            while True:
                next(gen)
                time.sleep(0.015)
        except StopIteration:
            pass

        self.assertIsNone(S["registration"])
        self.assertEqual(S["touches"], {})
        self.assertIsNone(S["reg_rms"])
        self.assertAlmostEqual(np.linalg.norm(E.tip - tip_true), 0.0, places=1)

    def test_bad_projector_solve_does_not_overwrite_good(self):
        _, S, E = self._make_engine()
        scene = SimScene()
        E.proj = SimProjector(scene)
        E.proj.open()
        good_T = np.eye(4)
        S.update(proj_K=np.eye(3).tolist(), proj_dist=np.zeros(5).tolist(),
                 proj_T=good_T.tolist(), proj_rms=1.2)
        S.save()
        E._load_camera()

        # Inject 4 tilted dummy poses and force fit_projector to return terrible 45 px RMS
        normals = [[0, 0, 1], [0.3, 0, 0.95], [-0.3, 0, 0.95], [0, 0.35, 0.93]]
        E.proj_poses = [(np.zeros((10, 3)), np.zeros((10, 2)), np.array(n, float)) for n in normals]
        with patch("edpocus_tracker.geom.fit_projector", return_value=(np.diag([2000.0, 2000.0, 1.0]), np.zeros(5), np.eye(4) * 2, 45.0)):
            res = E.solve_projector()

        self.assertIsNone(res)
        self.assertIn("rejected", E.status.lower())
        self.assertAlmostEqual(S["proj_rms"], 1.2)

    def test_find_projector_display_never_picks_primary_or_app_monitor(self):
        single = [(0, 0, 1920, 1080, True, "DISPLAY1")]
        self.assertIsNone(find_projector_display(single, app_center=(500, 500)))

        dual_app_on_main = [
            (0, 0, 1920, 1080, True, "DISPLAY1"),
            (1920, 0, 1920, 1080, False, "DISPLAY2"),
        ]
        self.assertEqual(find_projector_display(dual_app_on_main, app_center=(500, 500)), 1)
        # If the user moved the app window onto the secondary monitor, refuse to black it out too
        self.assertIsNone(find_projector_display(dual_app_on_main, app_center=(2200, 400)))

    def test_escape_closes_projector_window(self):
        p = Projector()
        p._open = True
        with patch("cv2.waitKey", return_value=27), patch("cv2.destroyWindow") as destroy:
            p.pump()
            self.assertFalse(p._open)
            destroy.assert_called_once()

    def test_thread_safety_step_and_load_camera(self):
        scene = SimScene(width=640, height=360)
        src = SimSource(scene)
        tmp = tempfile.mkdtemp()
        S = Settings(os.path.join(tmp, "settings.json"))
        E = Engine(S, src)
        errors = []

        def worker():
            try:
                for _ in range(15):
                    E.step()
            except Exception as e:
                errors.append(e)

        def ui():
            try:
                for _ in range(30):
                    E._load_camera()
                    _ = E.frames_since(0.0)
                    time.sleep(0.005)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=ui)
        t1.start(); t2.start()
        t1.join(); t2.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
