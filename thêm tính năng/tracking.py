"""Multi-face tracking: assign stable IDs to detections across frames.

A lightweight tracker that matches each frame's detections to known
tracks by IoU (with a centroid-distance fallback for fast motion).
Tracks survive brief disappearances — occlusion or a missed detection —
so the same person keeps the same ID, and bounding-box labels don't
flicker between identities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from face_detection.detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class _Track:
    track_id: int
    detection: Detection
    missed: int = 0
    age: int = field(default=0)

    @property
    def centroid(self) -> tuple[float, float]:
        det = self.detection
        return (det.x + det.w / 2, det.y + det.h / 2)


class FaceTracker:
    """Greedy IoU tracker with centroid-distance fallback.

    Parameters
    ----------
    iou_threshold:
        Minimum IoU between a track's last box and a detection to
        consider them the same face.
    distance_ratio:
        Fallback: a detection whose centroid lies within this fraction
        of the track's box width also matches (handles fast motion
        where consecutive boxes no longer overlap).
    max_missed:
        Frames a track survives without a matching detection before it
        is dropped and its ID retired.
    """

    def __init__(self, iou_threshold: float = 0.3,
                 distance_ratio: float = 0.75,
                 max_missed: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.distance_ratio = distance_ratio
        self.max_missed = max_missed
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    @property
    def active_ids(self) -> set[int]:
        """IDs of tracks matched in the most recent update."""
        return {t.track_id for t in self._tracks.values() if t.missed == 0}

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Match detections to tracks; return them with ``track_id`` set."""
        # Score all track/detection pairs, best matches first.
        candidates: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks.values()):
            for d_idx, det in enumerate(detections):
                score = track.detection.iou(det)
                if score < self.iou_threshold and not self._close(track, det):
                    continue
                candidates.append((score, t_idx, d_idx))
        candidates.sort(reverse=True)

        track_list = list(self._tracks.values())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        assignments: dict[int, _Track] = {}
        for score, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            assignments[d_idx] = track_list[t_idx]

        results: list[Detection] = []
        updated_ids: set[int] = set()
        for d_idx, det in enumerate(detections):
            track = assignments.get(d_idx)
            if track is None:
                track = _Track(self._next_id, det)
                self._tracks[self._next_id] = track
                logger.debug("New track %d", self._next_id)
                self._next_id += 1
            tagged = replace(det, track_id=track.track_id)
            track.detection = tagged
            track.missed = 0
            track.age += 1
            updated_ids.add(track.track_id)
            results.append(tagged)

        # Age out tracks that found no detection this frame.
        for track in list(self._tracks.values()):
            if track.track_id not in updated_ids:
                track.missed += 1
                if track.missed > self.max_missed:
                    logger.debug("Dropping track %d", track.track_id)
                    del self._tracks[track.track_id]

        return results

    def _close(self, track: _Track, det: Detection) -> bool:
        cx, cy = track.centroid
        dx = (det.x + det.w / 2) - cx
        dy = (det.y + det.h / 2) - cy
        limit = max(track.detection.w, det.w) * self.distance_ratio
        return (dx * dx + dy * dy) ** 0.5 <= limit
