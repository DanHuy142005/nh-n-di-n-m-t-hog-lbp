"""LBP and lazily loaded Dlib HOG adapters."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from helper import load_cascade

@dataclass(frozen=True)
class DetectorConfig:
    scale_factor: float = 1.1
    min_neighbors: int = 3
    min_size: tuple[int, int] = (24, 24)
    upsample: int = 1

def load_detector(method: str, cascade_path: Path) -> object:
    if method == "hog":
        try:
            import dlib
        except ImportError as exc:
            raise RuntimeError("HOG requires Dlib. Install it with: python -m pip install dlib") from exc
        return dlib.get_frontal_face_detector()
    if method != "lbp":
        raise ValueError(f"Unknown method: {method}")
    return load_cascade(cascade_path, "LBP")

def detect_faces(gray: np.ndarray, detector: object, method: str,
                 config: DetectorConfig) -> list[tuple[int, int, int, int]]:
    height, width = gray.shape[:2]
    if method == "lbp":
        raw = detector.detectMultiScale(gray, scaleFactor=config.scale_factor,
            minNeighbors=config.min_neighbors, minSize=config.min_size)
        boxes = [(int(x), int(y), int(x)+int(w), int(y)+int(h)) for x,y,w,h in raw]
    elif method == "hog":
        boxes = [(int(r.left()), int(r.top()), int(r.right())+1, int(r.bottom())+1)
                 for r in detector(gray, config.upsample)]
    else:
        raise ValueError(f"Unknown method: {method}")
    clipped = [(max(0,min(width,x1)), max(0,min(height,y1)),
                max(0,min(width,x2)), max(0,min(height,y2))) for x1,y1,x2,y2 in boxes]
    return [b for b in clipped if b[2] > b[0] and b[3] > b[1]]
