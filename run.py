"""Entry point for PyInstaller."""
import multiprocessing
import os

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

from edpocus_tracker.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
