"""Full-screen output on the projector's display."""
import cv2
import numpy as np

WIN = "EDPOCUS projector"


def list_displays():
    try:
        from screeninfo import get_monitors
        return [(m.x, m.y, m.width, m.height, bool(getattr(m, "is_primary", False)), m.name or "") for m in get_monitors()]
    except Exception:
        return [(0, 0, 1920, 1080, True, "")]


class Projector:
    def __init__(self):
        self._open = False; self.geom = None; self.overlay = None; self.last = None; self._pumped = False

    def open(self, display):
        x, y, w, h = display[:4]
        self.geom = (x, y, w, h)
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WIN, x, y)
        cv2.resizeWindow(WIN, w, h)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self._open = True
        self.show(np.zeros((h, w, 3), np.uint8))

    def is_open(self):
        if self._open:
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    self._open = False
            except Exception:
                self._open = False
        return self._open

    def size(self):
        return (self.geom[2], self.geom[3]) if self.geom else (1920, 1080)

    def show(self, img):
        if not self._open:
            return
        self.last = img
        cv2.imshow(WIN, img)
        cv2.waitKey(1)
        self._pumped = True

    def pump(self):
        if self._pumped:
            self._pumped = False
            return
        if self._open:
            cv2.waitKey(1)

    def close(self):
        if self._open:
            try:
                cv2.destroyWindow(WIN)
            except Exception:
                pass
        self._open = False


class SimProjector(Projector):
    """Sends what would be projected into the synthetic scene."""
    def __init__(self, scene, size=(1920, 1080)):
        super().__init__(); self.scene = scene; self._size = size

    def open(self, display=None):
        self.geom = (0, 0) + tuple(self._size); self._open = True

    def is_open(self):
        return self._open

    def show(self, img):
        self.last = img
        self.scene.proj_image = img

    def pump(self):
        pass

    def close(self):
        self._open = False
