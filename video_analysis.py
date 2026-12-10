"""Offline analysis of every video frame, with independent detector state."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
import csv
import math
import sqlite3
import time

import cv2
from scenedetect.detectors import ContentDetector
from scenedetect.scene_detector import FlashFilter

from detectors import DetectorConfig
from face_classification import DISPLAY_NAMES, VideoFaceLabels, load_face_classifier
from helper import VideoPaths, write_image
from maskdetection import MaskDetector
from realtime import VideoDetector, clip_box, deduplicate_faces
from utils import ProcessingFPS, draw_overlay, preprocess, upright_face_box


@dataclass(frozen=True)
class ExportedVideo:
    method: str
    path: Path
    fps: float
    analysis_fps: float
    face_counts: tuple[int, ...]


@dataclass(frozen=True)
class VideoExport:
    source: Path
    folder: Path
    videos: tuple[ExportedVideo, ...]
    complete: bool


class TrackIds:
    """Expose session IDs from FlowTracker, with the reference tracker's IoU fallback."""

    def __init__(self):
        self.total = 0
        self.reset_scene()

    def reset_scene(self):
        self.native_ids = {}
        self.recent = {}

    @staticmethod
    def _iou(a, b):
        intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
        return intersection / max(1, union)

    def update(self, faces, seconds):
        faces = deduplicate_faces(faces)
        self.recent = {key: value for key, value in self.recent.items() if seconds - value[1] <= .6}
        reserved = {self.native_ids[f.track_id] for f in faces if f.track_id in self.native_ids}
        tagged = []
        for face in faces:
            native = face.track_id
            tag = self.native_ids.get(native)
            if tag is None:
                matches = []
                for key, (box, last_seen, previous) in self.recent.items():
                    if key in reserved:
                        continue
                    # A newly issued detector ID can be an immediate repair
                    # of the same head. Require stronger overlap in that case.
                    changing_id = native is not None and previous is not None
                    if changing_id and seconds - last_seen > .20:
                        continue
                    score = self._iou(face.box, box)
                    if score >= (.55 if changing_id else .35):
                        matches.append((score,key))
                _, candidate = max(matches, default=(0., None))
                if candidate is not None:
                    tag = candidate
                else:
                    self.total += 1
                    tag = self.total
                if native is not None:
                    self.native_ids[native] = tag
            previous = self.recent.get(tag)
            self.recent[tag] = (face.box, seconds, native if native is not None else (
                previous[2] if previous else None))
            reserved.add(tag)
            tagged.append(replace(face, track_id=tag))
        return deduplicate_faces(tagged)


def attributes(label):
    if label is None:
        return None, None
    index = DISPLAY_NAMES.index(label)
    return ("Mask" if index & 2 else "No Mask", "Glasses" if index & 1 else "No Glasses")


def render_analysis(frame, faces, method, blur, *, show_face_details=True, face_labels=None):
    """Annotate the result. Blur only the tracked face regions when requested."""
    image = frame.copy()
    if blur:
        for face in faces:
            a,b,c,d = face.box
            margin = .12 * max(c-a, d-b)
            x,y,r,bottom = clip_box((a-margin,b-margin,c+margin,d+margin), image.shape)
            roi = image[y:bottom,x:r]
            if roi.size:
                # Heavy pixelation followed by blur removes fine details and
                # keeps cost bounded even for a large close-up.
                reduced = cv2.resize(roi, (6,6), interpolation=cv2.INTER_AREA)
                soft = cv2.resize(cv2.GaussianBlur(reduced,(5,5),0), (r-x,bottom-y))
                roi[:] = soft
    draw_overlay(image, [face.box for face in faces], method, None, faces,
                 show_labels=show_face_details, face_labels=face_labels)
    if not show_face_details:
        return image
    for face in faces:
        x,y,_,_ = upright_face_box(face.box,method,face.quad)
        text = f"#{face.track_id}"
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0] + 8
        x = max(0, min(x, image.shape[1]-width))
        y = max(18, min(y, image.shape[0]))
        cv2.rectangle(image,(x,y-18),(x+width-1,y-1),(0,100,255),-1)
        cv2.putText(image,text,(x+4,y-4),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    return image


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE runs (
 id INTEGER PRIMARY KEY, method TEXT NOT NULL UNIQUE, source TEXT NOT NULL,
 started_at TEXT NOT NULL, fps REAL NOT NULL, video TEXT NOT NULL, blurred INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'running', frames INTEGER NOT NULL DEFAULT 0,
 current_faces INTEGER NOT NULL DEFAULT 0, max_faces INTEGER NOT NULL DEFAULT 0,
 total_tracks INTEGER NOT NULL DEFAULT 0, analysis_fps REAL, mean_scan_ms REAL
);
CREATE TABLE scenes (
 run_id INTEGER REFERENCES runs(id), scene INTEGER, first_frame INTEGER, start_seconds REAL,
 PRIMARY KEY(run_id,scene)
);
CREATE TABLE frames (
 run_id INTEGER, frame INTEGER, scene INTEGER, seconds REAL, face_count INTEGER,
 PRIMARY KEY(run_id,frame), FOREIGN KEY(run_id,scene) REFERENCES scenes(run_id,scene)
);
CREATE TABLE tracks (
 run_id INTEGER REFERENCES runs(id), track_id INTEGER, image TEXT, PRIMARY KEY(run_id,track_id)
);
CREATE TABLE observations (
 run_id INTEGER, frame INTEGER, track_id INTEGER, x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
 mask TEXT, glasses TEXT, detector TEXT, score REAL, score_detector TEXT,
 PRIMARY KEY(run_id,frame,track_id), FOREIGN KEY(run_id,frame) REFERENCES frames(run_id,frame),
 FOREIGN KEY(run_id,track_id) REFERENCES tracks(run_id,track_id)
);
CREATE INDEX observation_tracks ON observations(run_id, track_id, frame);
CREATE VIEW timeline AS
 WITH numbered AS (
   SELECT o.run_id, scene, track_id, frame, seconds,
          frame - ROW_NUMBER() OVER(PARTITION BY o.run_id, scene, track_id ORDER BY frame) AS segment
   FROM observations o JOIN frames USING(run_id,frame)
 )
 SELECT run_id,scene,track_id,MIN(frame) AS first_frame,MAX(frame) AS last_frame,
        MIN(seconds) AS start_seconds,MAX(seconds) AS last_seconds,COUNT(*) AS visible_frames,
        image
 FROM numbered JOIN tracks USING(run_id,track_id)
 GROUP BY run_id,scene,track_id,segment;
"""


def open_history(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def _csv(db, path, query, args=()):
    cursor = db.execute(query, args)
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([column[0] for column in cursor.description])
        writer.writerows(cursor)


def _record(db, folder, run_id, method, index, seconds, scene, faces, labels, frame, raw, saved, crops):
    db.execute("INSERT INTO frames VALUES (?,?,?,?,?)", (run_id,index,scene,seconds,len(faces)))
    sx, sy = raw.shape[1]/frame.shape[1], raw.shape[0]/frame.shape[0]
    for face, label in zip(faces, labels, strict=True):
        if face.track_id not in saved:
            relative = None
            if crops:
                crop_box = tuple(round(v*s) for v,s in zip(face.box,(sx,sy,sx,sy)))
                x,y,r,bottom = clip_box(crop_box, raw.shape)
                crop = raw[y:bottom,x:r]
                if crop.size:
                    relative = f"{method}-faces/track-{face.track_id:04d}.jpg"
                    write_image(folder/relative, crop)
            db.execute("INSERT INTO tracks VALUES (?,?,?)", (run_id,face.track_id,relative))
            saved.add(face.track_id)
        db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (run_id,index,face.track_id,*face.box,*attributes(label),face.source,
                    face.score,face.score_source))


class _MethodRun:
    def __init__(self, db, paths, folder, source, method, config, fps, crops, blur, scan_interval,
                 *, show_face_details, measure_fps, knn_debug_sink, classifier_family):
        self.folder, self.method, self.fps = folder, method, fps
        self.crops, self.blur = crops, blur
        self.ids = TrackIds()
        self.detector = VideoDetector(lambda: MaskDetector(method,config), method, interval=scan_interval)
        self.labeler = VideoFaceLabels(load_face_classifier(method, classifier_family), debug_sink=knn_debug_sink)
        self.writer = None
        self.saved = set()
        self.frames = self.count = self.peak = 0
        self.processing_seconds = 0.
        self.show_face_details = show_face_details
        self.fps_meter = ProcessingFPS() if measure_fps else None
        self.video = folder/f"{method}.mp4"
        self.output = paths.output(self.video)
        self.face_counts = [] if db is None else None
        if db is None:
            return
        if crops:
            (folder/f"{method}-faces").mkdir()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.id = db.execute(
            "INSERT INTO runs(method,source,started_at,fps,video,blurred) VALUES (?,?,?,?,?,?)",
            (method,str(source),now,fps,self.video.name,int(blur))).lastrowid

    def process(self, frame, raw, detail, seconds, new_scene):
        start = time.perf_counter()
        if new_scene:
            self.ids.reset_scene()
            self.detector.reset_scene()
            self.labeler.reset()
        faces = self.ids.update(self.detector.process(frame,seconds,detail),seconds)
        labels = self.labeler.labels(frame, faces, seconds, source_frame=raw)
        image = render_analysis(frame, faces, self.method, self.blur,
                                show_face_details=self.show_face_details, face_labels=labels)
        h,w = image.shape[:2]
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.output),cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps,(w+w%2,h+h%2))
            if not self.writer.isOpened():
                raise RuntimeError(f"Không mở được bộ ghi MP4 cho {self.method.upper()}.")
        if w % 2 or h % 2:
            image = cv2.copyMakeBorder(image,0,h%2,0,w%2,cv2.BORDER_REPLICATE)
        self.writer.write(image)
        duration = time.perf_counter()-start
        self.processing_seconds += duration
        if self.fps_meter is not None:
            self.fps_meter.update(duration)
        return image, faces, labels

    def record(self, db, index, seconds, scene, faces, labels, frame, raw):
        if db is not None:
            _record(db,self.folder,self.id,self.method,index,seconds,scene,
                    faces,labels,frame,raw,self.saved,self.crops)
        else:
            self.face_counts.append(len(faces))
        self.frames += 1
        self.count = len(faces)
        self.peak = max(self.peak,self.count)

    def close(self):
        if self.writer is not None:
            self.writer.release()

    @property
    def analysis_fps(self):
        return self.frames/max(.001,self.processing_seconds)

    def finish(self, db, status):
        scans = self.detector.analyses
        scan_ms = 1000*self.detector.analysis_seconds/scans if scans else None
        db.execute("""UPDATE runs SET status=?, frames=?,current_faces=?,max_faces=?, total_tracks=?,
                      analysis_fps=?, mean_scan_ms=? WHERE id=?""",
                   (status,self.frames,self.count,self.peak,self.ids.total,
                    self.analysis_fps,scan_ms,self.id))


def _read_analysis_frame(capture, width):
    ok, raw = capture.read()
    if not ok or raw is None or not raw.size:
        return None
    frame, _ = preprocess(raw,width,None,fast=True,make_gray=False)
    scene_frame, _ = preprocess(frame,min(320,frame.shape[1]),None,make_gray=False)
    return raw, frame, scene_frame


def _analyze_runs(db, folder, source, methods, config, width, crops, blur, cancel, progress,
                  max_frames, scan_interval, fps_sink, show_face_details, knn_debug_sink, classifier_family):
    runs = []
    status = "failed"
    try:
        with ExitStack() as resources:
            paths = VideoPaths()
            resources.callback(paths.close)
            capture = cv2.VideoCapture(paths.source(str(source)))
            resources.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f"Không mở được video: {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 25.
            metadata = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            frame_total = int(metadata) if math.isfinite(metadata) and metadata > 0 else 0
            scenes = ContentDetector(min_scene_len=max(1,round(.6*fps)), filter_mode=FlashFilter.Mode.SUPPRESS)
            for method in methods:
                run = _MethodRun(db,paths,folder,source,method,config,fps,crops,blur,scan_interval,
                                 show_face_details=show_face_details,measure_fps=fps_sink is not None,
                                 knn_debug_sink=knn_debug_sink,classifier_family=classifier_family)
                runs.append(run)
                resources.callback(run.close)
            if db is not None:
                db.commit()
            parallel = len(runs) > 1
            workers = resources.enter_context(ThreadPoolExecutor(max_workers=len(runs)+1 if parallel else 1))
            detail_lock = Lock()
            index = scene = 0
            pending = (workers.submit(_read_analysis_frame,capture,width)
                       if max_frames is None or max_frames > 0 else None)
            while pending is not None and not cancel.is_set():
                captured = pending.result()
                if captured is None or cancel.is_set():
                    break
                raw, frame, small = captured
                # Keep one decoded frame ready while detection and encoding
                # work on the current frame, without queueing a whole clip.
                pending = (workers.submit(_read_analysis_frame,capture,width)
                           if max_frames is None or index+1 < max_frames else None)
                seconds = index / fps
                cut = scenes.process_frame(index,small)
                new_scene = index == 0 or bool(cut)
                if new_scene:
                    scene += 1
                    if db is not None:
                        db.executemany("INSERT INTO scenes VALUES (?,?,?,?)",
                                       ((run.id,scene,index,seconds) for run in runs))
                detail_width = min(raw.shape[1],config.video_detect_width)
                detail_frame = None

                def detail():
                    nonlocal detail_frame
                    with detail_lock:
                        if detail_frame is None:
                            detail_frame = (frame if detail_width == frame.shape[1] else
                                            preprocess(raw,detail_width,None,fast=True,make_gray=False)[0])
                        return detail_frame

                if parallel:
                    # Share the decode and scene boundary. Advance only after both
                    # detectors have produced their result for this source frame.
                    futures = [workers.submit(run.process,frame,raw,detail,seconds,new_scene) for run in runs]
                    results = [future.result() for future in futures]
                else:
                    results = [runs[0].process(frame,raw,detail,seconds,new_scene)]
                for run, (_,faces,labels) in zip(runs,results):
                    run.record(db,index,seconds,scene,faces,labels,frame,raw)
                index += 1
                if db is not None and index % 120 == 0:
                    db.commit()
                # Studio keeps just the newest completed frame pair. Publishing
                # here also exposes quick tracking frames between slower scans.
                if progress or fps_sink:
                    for run, (image,faces,_) in zip(runs,results):
                        if fps_sink:
                            fps_sink(run.method,fps,run.fps_meter.value)
                        if progress:
                            progress(run.method,image,index,frame_total,scene,run.count,run.peak,run.ids.total,faces)
            if not index and not cancel.is_set():
                raise RuntimeError(f"Video không có khung hình đọc được: {source}")
        status = "stopped" if cancel.is_set() else "complete"
    finally:
        if db is not None:
            for run in runs:
                run.finish(db,status)
            db.commit()
    return runs


def analyze_video(source, destination, methods=("hog",), *, config=None, width=640,
                  crops=False, blur=False, cancel=None, progress=None, max_frames=None,
                  scan_interval=.15, fps_sink=None, show_face_details=True, reports=True,
                  knn_debug_sink=None, classifier_family="svm"):
    """Return a history path, or in-memory playback metadata when reports is false."""
    from helper import IMAGE_EXTENSIONS
    if classifier_family not in ("svm", "knn"):
        raise ValueError("classifier_family must be svm or knn")
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() in IMAGE_EXTENSIONS:
        raise ValueError("Chọn một file video hợp lệ để phân tích.")
    if not methods or len(set(methods)) != len(methods) or any(m not in ("hog","lbp") for m in methods):
        raise ValueError("Phương pháp phải là HOG hoặc LBP.")
    if crops and not reports:
        raise ValueError("Trích ảnh mặt cần thư mục báo cáo.")
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True,exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Thư mục kết quả phải trống.")
    history = destination/"history.sqlite3"
    cancel = cancel if cancel is not None else Event()
    config = replace(config or DetectorConfig(),video_mode=True,report_scores=True)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(min(4,max(1,threads)))
    try:
        with ExitStack() as resources:
            db = None
            if reports:
                history.touch(exist_ok=False)
                db = resources.enter_context(closing(sqlite3.connect(history)))
                db.executescript(SCHEMA)
            runs = (_analyze_runs(db,destination,source,methods,config,width,crops,blur,cancel,
                                  progress,max_frames,scan_interval,fps_sink,show_face_details,knn_debug_sink,
                                  classifier_family)
                    if not cancel.is_set() else [])
            if db is None:
                videos = tuple(ExportedVideo(run.method, run.video, run.fps, run.analysis_fps, tuple(run.face_counts))
                               for run in runs if run.frames)
                return VideoExport(source, destination, videos, not cancel.is_set())
            for run in runs:
                method, run_id = run.method, run.id
                _csv(db,destination/f"{method}-detections.csv",
                     """SELECT frame,seconds,scene,track_id,x1,y1,x2,y2,mask,glasses,detector,score,score_detector
                        FROM observations JOIN frames USING(run_id,frame) WHERE run_id=? ORDER BY frame,track_id""",(run_id,))
                _csv(db,destination/f"{method}-timeline.csv",
                     "SELECT * FROM timeline WHERE run_id=? ORDER BY first_frame,track_id",(run_id,))
                _csv(db,destination/f"{method}-scenes.csv",
                     "SELECT * FROM scenes WHERE run_id=? ORDER BY scene",(run_id,))
            _csv(db,destination/"summary.csv", """SELECT method,status,frames,fps,current_faces,max_faces,total_tracks,
                 (SELECT COUNT(*) FROM scenes WHERE run_id=runs.id) AS scenes,
                 ROUND(analysis_fps,2) AS analysis_fps, ROUND(mean_scan_ms,2) AS mean_scan_ms
                 FROM runs ORDER BY id""")
    finally:
        cv2.setNumThreads(threads)
    return history
