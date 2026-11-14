"""Python 3 / OpenCV 4 entry point for the supplied LBP profile example.

Run: python "LBP mat ngang/FaceDet.py" [--source 0 | --source video.mp4]
Uses the main application's frontal + mirrored-profile detector and cleanup.
The old OpenCV 2.4 paths/API and automatic face blurring are not needed here.
"""
from pathlib import Path
import sys


def main(argv=None):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0,root)
    from main import main as run_main
    arguments = sys.argv[1:] if argv is None else argv
    return run_main(["--method","lbp","--source","0",*arguments])


if __name__ == "__main__":
    raise SystemExit(main())
