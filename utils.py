"""Frame preprocessing, overlays and session timing."""
import time
import math
import cv2
import numpy as np


class PreviewWindow:
    """Resizable HighGUI preview with aspect ratio preserved on Windows."""

    def __init__(self, title, frame):
        self.title = title
        self.win32 = cv2.currentUIFramework() == "WIN32"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(title, frame.shape[1], frame.shape[0])

    def show(self, frame):
        try:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) == 0:
                return False
            if self.win32:
                _, _, width, height = cv2.getWindowImageRect(self.title)
                if width > 0 and height > 0:
                    frame = self._fit(frame, width, height)
        except cv2.error:
            # HighGUI raises when Windows closes the window between frames.
            if self.win32:
                return False
        cv2.imshow(self.title, frame)
        return True

    @staticmethod
    def _fit(frame, width, height):
        # Win32 stretches to the client rectangle. Pad to its aspect ratio
        # at source resolution and let Win32 handle any enlargement.
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        enlargement = max(1, scale)
        canvas_w = max(1, round(width / enlargement))
        canvas_h = max(1, round(height / enlargement))
        if scale < 1:
            w, h = max(1, round(w * scale)), max(1, round(h * scale))
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        left, top = (canvas_w - w) // 2, (canvas_h - h) // 2
        if canvas_w == w and canvas_h == h:
            return frame
        return cv2.copyMakeBorder(frame, top, canvas_h - h - top,
                                  left, canvas_w - w - left, cv2.BORDER_CONSTANT)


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


def upright_face_box(box, method, quad=()):
    """Upright head dimensions independent of roll; LBP displays a square."""
    if method != 'lbp' and not quad:
        return box
    a,b,c,d = box
    center = np.array([(a+c)/2,(b+d)/2])
    size = np.array([c-a,d-b],dtype=float)
    points = np.asarray(quad,dtype=np.float32)
    if (points.shape == (4,2) and np.isfinite(points).all() and
            cv2.isContourConvex(points) and abs(cv2.contourArea(points)) >= 16):
        center = points.mean(axis=0)
        size = np.array([np.linalg.norm(points[1]-points[0]),np.linalg.norm(points[3]-points[0])])
    if method == 'lbp':
        size[:] = max(size)
    w,h = (max(1,round(float(v))) for v in size)
    x,y = (round(float(v)-s/2) for v,s in zip(center,(w,h)))
    return x,y,x+w,y+h


def draw_overlay(frame, boxes, method, fps, results=None):
    """Draw only orange face rectangles."""
    for index, (x1,y1,x2,y2) in enumerate(boxes):
        result = results[index] if results is not None else None
        x1,y1,x2,y2 = upright_face_box((x1,y1,x2,y2),method,result.quad if result else ())
        cv2.rectangle(frame,(x1,y1),(x2-1,y2-1),(0,100,255),2,
                      lineType=cv2.LINE_AA if method == 'lbp' else cv2.LINE_8)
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
