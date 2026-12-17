"""Entry point for PyInstaller."""
import multiprocessing

from edpocus_tracker.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
