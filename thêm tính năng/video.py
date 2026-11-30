"""Real-time video pipeline: webcam or video-file detection.

Composes the optional stages around the core detector: tracking
(stable IDs), recognition (names), anonymization (blur/pixelate),
save-on-detect snapshots, and CSV event logging — all rendered with a
rolling-FPS HUD.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from face_detection.detector import Detection
from face_detection.events import EventLogger
from face_detection.visualization import draw_hud, render_frame

logger = logging.getLogger(__name__)


class FpsCounter:
    """Rolling-average FPS over the last ``window`` frames."""

    def __init__(self, window: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        """Record a frame and return the current rolling FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def _save_snapshot(snapshot_dir: Path, annotated: np.ndarray,
                   face_count: int) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = snapshot_dir / f"snapshot_{stamp}_faces{face_count}.jpg"
    cv2.imwrite(str(path), annotated)
    logger.info("Snapshot saved: %s", path)
    return path


def run_video(
    source: int | str = 0,
    detector=None,
    detect_every: int = 1,
    output_path: str | Path | None = None,
    display: bool = True,
    window_name: str = "Face Detection (q to quit)",
    tracker=None,
    recognizer=None,
    anonymize_method: str | None = None,
    snapshot_dir: str | Path | None = None,
    event_log: str | Path | None = None,
    max_frames: int | None = None,
) -> dict:
    """Run detection on a webcam index or video file.

    ``detect_every`` runs the (comparatively expensive) detector only on
    every Nth frame, reusing the last boxes in between — a standard
    trick to keep rendering at full frame rate on CPU. ``max_frames``
    stops after N frames (useful for benchmarks and tests).

    Returns summary stats: frames processed, average FPS, max faces
    seen, and snapshots saved.
    """
    if detector is None:
        from face_detection.detector import FaceDetector
        detector = FaceDetector()
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")

    writer = None
    if output_path is not None:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps, (width, height))

    events = EventLogger(event_log) if event_log else None
    snapshot_dir = Path(snapshot_dir) if snapshot_dir else None

    fps_counter = FpsCounter()
    detections: list[Detection] = []
    frame_index = 0
    max_faces = 0
    snapshots = 0
    fps_samples: list[float] = []
    prev_count = 0
    known_track_ids: set[int] = set()

    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % max(1, detect_every) == 0:
                detections = detector.detect(frame)
                if tracker is not None:
                    detections = tracker.update(detections)
                if recognizer is not None:
                    detections = recognizer.annotate(frame, detections)

                count = len(detections)
                new_ids = ({d.track_id for d in detections
                            if d.track_id is not None} - known_track_ids)
                known_track_ids |= new_ids
                appeared = bool(new_ids) if tracker is not None \
                    else count > prev_count

                if events is not None:
                    if new_ids:
                        events.log("new_face_tracked", count, sorted(new_ids))
                    elif count > prev_count:
                        events.log("faces_appeared", count)
                    elif count < prev_count:
                        events.log("faces_left", count)

                max_faces = max(max_faces, count)
                prev_count = count
            else:
                appeared = False

            annotated = render_frame(frame, detections, anonymize_method)
            fps = fps_counter.tick()
            if fps > 0:
                fps_samples.append(fps)
            draw_hud(annotated, fps, len(detections))

            if appeared and snapshot_dir is not None:
                _save_snapshot(snapshot_dir, annotated, len(detections))
                snapshots += 1

            if writer is not None:
                writer.write(annotated)
            if display:
                cv2.imshow(window_name, annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if events is not None:
            events.close()
        if display:
            cv2.destroyAllWindows()

    stats = {
        "frames": frame_index,
        "avg_fps": round(sum(fps_samples) / len(fps_samples), 1) if fps_samples else 0.0,
        "max_faces": max_faces,
        "snapshots": snapshots,
    }
    logger.info("Video session finished: %s", stats)
    return stats
