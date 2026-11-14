"""Frame preprocessing, overlays and session timing."""
import time
import cv2


def preprocess(frame, width, method):
    if width and frame.shape[1] != width:
        height = max(1, round(frame.shape[0] * width / frame.shape[1]))
        interpolation = cv2.INTER_AREA if width < frame.shape[1] else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (width, height), interpolation=interpolation)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if method == "lbp":
        gray = cv2.equalizeHist(gray)
    return frame, gray


def draw_overlay(frame, boxes, method, fps, results=None):
    """Draw detection rectangles only; keep the camera image free of text."""
    for index, (x1,y1,x2,y2) in enumerate(boxes):
        result = results[index] if results is not None else None
        color = ((0,200,0) if result.mask == "Mask" else (0,100,255)
                 if result.mask == "No mask" else (0,210,255)) if result else (0,255,0)
        cv2.rectangle(frame, (x1,y1), (x2-1,y2-1), color, 2)
        if result:
            for a,b,c,d in result.eyes:
                # Ignore eyes outside the verified upper-face ROI, rather than
                # clipping an unrelated object into a plausible eye rectangle.
                if x1 <= a < c <= x2 and y1 <= b < d <= y1+round((y2-y1)*.65):
                    cv2.rectangle(frame, (a,b), (c-1,d-1), (255,200,0), 1)
    return frame


class FPSMeter:
    def __init__(self, window=30, clock=None):
        self.clock = clock or time.perf_counter
        self.window = window
        self.start = self.clock()
        self.end = self.start
        self.window_start = self.start
        self.frames = 0
        self.fps = None

    def update(self):
        self.end = self.clock()
        self.frames += 1
        if self.frames % self.window == 0:
            elapsed = self.end - self.window_start
            self.fps = self.window / elapsed if elapsed > 0 else None
            self.window_start = self.end

    @property
    def average(self):
        elapsed = self.end - self.start
        return self.frames / elapsed if self.frames and elapsed > 0 else None
