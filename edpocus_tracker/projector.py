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


def display_contains(display, x, y):
    dx, dy, dw, dh = display[:4]
    return dx <= x < dx + dw and dy <= y < dy + dh


def find_projector_display(displays, app_center=None):
    """Return the index of a display that is neither primary nor holding the app window, or None."""
    for k, d in enumerate(displays):
        if d[4]:
            continue
        if app_center is not None and display_contains(d, app_center[0], app_center[1]):
            continue
        return k
    return None


class Projector:
    def __init__(self):
        self._open = False; self.geom = None; self.overlay = None; self.last = None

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
        if (cv2.waitKey(1) & 0xFF) == 27:
            self.close()

    def pump(self):
        if self._open:
            if (cv2.waitKey(1) & 0xFF) == 27:
                self.close()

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
