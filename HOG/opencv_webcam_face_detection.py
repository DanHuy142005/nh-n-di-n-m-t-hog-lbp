#!/usr/bin/python
# Original Dlib webcam example is in the public domain.
# The supplied HOG + linear SVM / image-pyramid approach is integrated in main.
"""Run the example's HOG face detector through the project's webcam pipeline.

Usage: python HOG/opencv_webcam_face_detection.py [--source 0] [other main flags]
Importing this module does not open a camera or create windows.
"""
from pathlib import Path
import sys


def main(argv=None):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0,root)
    from main import main as run_main
    arguments = sys.argv[1:] if argv is None else argv
    return run_main(["--method","hog","--source","0",*arguments])


if __name__ == "__main__":
    raise SystemExit(main())
