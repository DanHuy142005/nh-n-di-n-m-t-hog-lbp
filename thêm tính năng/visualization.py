"""Drawing helpers: boxes, labels, landmarks, anonymization, FPS HUD."""

from __future__ import annotations

import cv2
import numpy as np

from face_detection.detector import Detection

BOX_COLOR = (0, 200, 0)        # green (BGR)
PROFILE_COLOR = (0, 165, 255)  # orange for profile detections
LANDMARK_COLOR = (255, 80, 80)
TEXT_COLOR = (255, 255, 255)
OVERLAY_COLOR = (0, 0, 0)


def _label_text(det: Detection, index: int) -> str:
    parts = []
    if det.track_id is not None:
        parts.append(f"ID {det.track_id}")
    parts.append(det.name if det.name else det.label if det.track_id is None
                 else "")
    if det.confidence < 1.0:
        parts.append(f"{det.confidence:.2f}")
    text = " ".join(p for p in parts if p)
    return text or f"{det.label} {index}"


def draw_detections(frame: np.ndarray, detections: list[Detection],
                    show_labels: bool = True,
                    show_landmarks: bool = True) -> np.ndarray:
    """Draw bounding boxes, labels, and landmarks on a copy of ``frame``."""
    out = frame.copy()
    for i, det in enumerate(detections, start=1):
        color = PROFILE_COLOR if det.label == "face-profile" else BOX_COLOR
        cv2.rectangle(out, (det.x, det.y), (det.x + det.w, det.y + det.h),
                      color, 2)
        if show_landmarks and det.landmarks:
            for (lx, ly) in det.landmarks:
                cv2.circle(out, (lx, ly), max(2, det.w // 60),
                           LANDMARK_COLOR, -1, cv2.LINE_AA)
        if show_labels:
            text = _label_text(det, i)
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = det.y - 6 if det.y - th - 8 >= 0 else det.y + det.h + th + 6
            cv2.rectangle(out, (det.x, ty - th - baseline),
                          (det.x + tw + 4, ty + baseline), color, -1)
            cv2.putText(out, text, (det.x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, TEXT_COLOR, 1, cv2.LINE_AA)
    return out


def anonymize(frame: np.ndarray, detections: list[Detection],
              method: str = "pixelate", strength: int = 12) -> np.ndarray:
    """Return a copy of ``frame`` with each detected face obscured.

    ``pixelate`` shrinks the face region to roughly ``strength`` blocks
    across and scales it back up; ``blur`` applies a Gaussian blur whose
    kernel scales with the face size. Regions are clamped to the frame,
    so partially out-of-frame boxes are handled safely.
    """
    if method not in ("pixelate", "blur"):
        raise ValueError(f"Unknown anonymize method {method!r}")
    out = frame.copy()
    fh, fw = out.shape[:2]
    for det in detections:
        x1, y1 = max(0, det.x), max(0, det.y)
        x2, y2 = min(fw, det.x + det.w), min(fh, det.y + det.h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        if method == "pixelate":
            blocks_w = max(2, min(strength, x2 - x1))
            blocks_h = max(2, min(strength, y2 - y1))
            small = cv2.resize(roi, (blocks_w, blocks_h),
                               interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(
                small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        else:
            kernel = max(3, ((x2 - x1) // 3) | 1)  # odd, scales with face
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    return out


def render_frame(frame: np.ndarray, detections: list[Detection],
                 anonymize_method: str | None = None) -> np.ndarray:
    """Standard annotation pass: anonymize or draw boxes/labels/landmarks.

    In anonymize mode the obscured regions get plain outlines only — no
    labels or landmarks that would undercut the anonymization.
    """
    if anonymize_method:
        out = anonymize(frame, detections, method=anonymize_method)
        plain = [Detection(d.x, d.y, d.w, d.h) for d in detections]
        return draw_detections(out, plain, show_labels=False,
                               show_landmarks=False)
    return draw_detections(frame, detections)


def draw_hud(frame: np.ndarray, fps: float, face_count: int) -> np.ndarray:
    """Overlay FPS and face count in the top-left corner (in place)."""
    text = f"FPS: {fps:5.1f} | Faces: {face_count}"
    cv2.rectangle(frame, (8, 8), (250, 36), OVERLAY_COLOR, -1)
    cv2.putText(frame, text, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                TEXT_COLOR, 1, cv2.LINE_AA)
    return frame
