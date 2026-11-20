"""Frame preprocessing, overlays and session timing."""
import time
import math
import cv2


def preprocess(frame, width, method, fast=False, make_gray=True):
    if width and frame.shape[1] != width:
        height = max(1, round(frame.shape[0] * width / frame.shape[1]))
        interpolation = cv2.INTER_AREA if width < frame.shape[1] and not fast else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (width, height), interpolation=interpolation)
    if not make_gray:
        return frame,None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if method == "lbp":
        gray = cv2.equalizeHist(gray)
    return frame, gray


def draw_overlay(frame, boxes, method, fps, results=None):
    """Draw face/eye rectangles without per-face text labels."""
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


def draw_webcam_stats(frame, method, fps, faces, analysis_ms=None,
                      startup_seconds=None, loading=False, *, video_seconds=None,
                      total_seconds=None, source_fps=None):
    """Shared compact camera/video panel; never add labels on face boxes."""
    h,w = frame.shape[:2]
    value = f'{fps:.1f}' if fps is not None else '--'
    analysis = ('loading...' if loading else
                f'{analysis_ms:.1f} ms' if analysis_ms is not None else '-- ms')
    details = f' | Start: {startup_seconds:.2f}s' if startup_seconds is not None else ''
    if video_seconds is not None:
        total = f'{total_seconds:.1f}' if total_seconds is not None else '--'
        details = f' | Video: {video_seconds:.1f}/{total}s'
    source = f' (src {source_fps:.1f})' if source_fps is not None else ''
    lines = (f'{method.upper()} | FPS: {value}{source}',
             f'Analysis: {analysis} | Faces: {faces}',
             f'{w}x{h}{details}')
    font,scale,thickness = cv2.FONT_HERSHEY_SIMPLEX,.45,1
    margin,line_height = 8,19
    sizes = [cv2.getTextSize(line,font,scale,thickness)[0][0] for line in lines]
    panel_width = min(w,max(sizes)+margin*2)
    panel_height = min(h,line_height*len(lines)+margin*2)
    # Blend just this small ROI to avoid a full-frame copy per refresh.
    roi = frame[:panel_height,:panel_width]
    cv2.addWeighted(roi,.25,roi*0,.75,0,dst=roi)
    for i,line in enumerate(lines):
        y = margin+13+i*line_height
        if y < h:
            cv2.putText(frame,line,(margin,y),font,scale,(240,240,240),thickness,cv2.LINE_AA)
    return frame


class VideoPlayback:
    """Pace file preview at source FPS, dropping only late preview frames.

    Recording/headless callers can keep every source frame. Use grab() for
    dropped frames so seeking does not rewind to earlier compressed keyframes.
    """

    def __init__(self, fps, frame_count=0, *, realtime=True, allow_drop=True,
                 clock=time.perf_counter):
        self.fps = float(fps) if math.isfinite(fps) and fps > 0 else 25.0
        self.total_seconds = frame_count/self.fps if math.isfinite(frame_count) and frame_count > 0 else None
        self.realtime,self.allow_drop,self.clock = realtime,allow_drop,clock
        self.started = None
        self.next_index = 0
        self.frame_index = 0
        self.skipped = 0

    @property
    def position_seconds(self):
        return self.frame_index/self.fps

    def read(self, capture):
        if self.started is not None and self.realtime and self.allow_drop:
            target = max(0,int((self.clock()-self.started)*self.fps))
            while self.next_index < target:
                if not capture.grab():
                    return False,None
                self.next_index += 1
                self.skipped += 1
        ok,frame = capture.read()
        if ok and frame is not None and frame.size:
            if self.started is None:
                self.started = self.clock()
            self.frame_index = self.next_index
            self.next_index += 1
        return ok,frame

    def delay_ms(self):
        if not self.realtime or self.started is None:
            return 1
        deadline = self.started+self.next_index/self.fps
        return max(1,math.ceil((deadline-self.clock())*1000))

    def wait_key(self, api=cv2, sleep=time.sleep):
        """Pump UI without adding waitKey's platform timer delay when late."""
        poll = getattr(api,'pollKey',None) or (lambda:api.waitKey(1))
        key = poll() & 0xFF
        while self.realtime and self.started is not None and key not in (ord('q'),27):
            remaining = self.started+self.next_index/self.fps-self.clock()
            if remaining <= 0:
                break
            sleep(min(.01,remaining))
            key = poll() & 0xFF
        return key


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
