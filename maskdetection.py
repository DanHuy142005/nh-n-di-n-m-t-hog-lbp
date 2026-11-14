"""Reconstructed Python maskdetection.h pipeline using OpenCV, without training.

The supplied C++ references missing preprocessing/facedetection/postprocessing
headers. Their stages are implemented here. Mask and glasses decisions are
heuristics, not probabilities from trained mask/eyewear classifiers.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from detectors import (DetectorConfig, detect_faces, load_detector,
                       valid_face_box, suppress_boxes, face_texture, aligned_face)
from helper import ROOT, load_cascade


@dataclass(frozen=True)
class FaceResult:
    box: tuple[int, int, int, int]
    eyes: tuple[tuple[int, int, int, int], ...]
    mask: str
    glasses: str
    source: str
    skin_ratio: float | None = None
    angle: float = 0.0
    quad: tuple = ()


def overlap(a, b):
    """Intersection over smaller box, to merge full-face and eye-based proposals."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return intersection / area if area > 0 else 0.0


def eye_pairs(eyes):
    """Require two similar eyes on the same horizontal line, with a plausible gap."""
    pairs = []
    for first, second in combinations(eyes, 2):
        left, right = sorted((first, second), key=lambda b: b[0])
        lw, lh = left[2]-left[0], left[3]-left[1]
        rw, rh = right[2]-right[0], right[3]-right[1]
        lx, ly = (left[0]+left[2])/2, (left[1]+left[3])/2
        rx, ry = (right[0]+right[2])/2, (right[1]+right[3])/2
        size = (lw + rw) / 2
        if (min(lw, rw) < .6*max(lw, rw) or
                not 1.0*size < rx-lx < 3.5*size or
                abs(ry-ly) > .45*max(lh, rh)):
            continue
        pairs.append((left, right))
    return sorted(pairs, key=lambda pair: abs(
        (pair[0][1]+pair[0][3]) - (pair[1][1]+pair[1][3])))


def skin_color_segmentation(face):
    """Otsu Cr segmentation plus a skin reference adapted to the current face."""
    face = cv2.resize(face, (160, 180), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(face, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    _, otsu = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Forehead and nose bridge are above a correctly worn mask.
    reference = np.concatenate((ycrcb[14:38, 48:112].reshape(-1, 3),
                                ycrcb[55:77, 70:90].reshape(-1, 3)))
    median = np.median(reference, axis=0)
    chroma = ycrcb[:, :, 1:].astype(np.float32)
    spread = np.median(np.abs(reference[:, 1:] - median[1:]), axis=0)
    tolerance = np.clip(2.5*spread, 10, 22)
    skin = np.all(np.abs(chroma - median[1:]) < tolerance, axis=2)
    # Strong shadows/black fabric must not count as skin with neutral chroma.
    skin &= ycrcb[:, :, 0] > max(18, median[0]*.40)
    skin &= ycrcb[:, :, 0] < min(256, median[0]*1.9+15)
    return skin, otsu, ycrcb, median


def oronasal_eye_region_comparison(face):
    """Compare visible upper-face skin with the nose/mouth area, as in the C++."""
    if min(face.shape[:2]) < 40:
        return "Unknown", None
    skin, otsu, ycrcb, reference = skin_color_segmentation(face)
    # A monochrome image has no useful skin chroma information.
    if float(np.std(ycrcb[:, :, 1:].astype(np.float32))) < 2.0:
        return "Unknown", None
    upper = float(skin[20:78, 40:120].mean())
    lower = float(skin[100:155, 35:125].mean())
    if upper < .25 or reference[0] < 35:
        return "Unknown", None
    ratio = lower / max(upper, .1)
    # Otsu is retained for parity with the supplied pipeline; require agreement
    # or a substantial chroma change before identifying an occluded lower face.
    cr_change = abs(float(ycrcb[100:155, 35:125, 1].mean()) - reference[1])
    otsu_lower = float(otsu[100:155, 35:125].mean()) / 255
    otsu_upper = float(otsu[20:78, 40:120].mean()) / 255
    if ratio < .55 and (cr_change > 7 or otsu_lower < .7*otsu_upper or lower < .15):
        return "Mask", ratio
    if ratio > .70:
        return "No mask", ratio
    return "Unknown", ratio


def glasses_detection(face, eyes):
    """Estimate frame evidence around eyes; eye detections alone do not mean glasses.

    Return question-mark labels because there is no labelled eyewear classifier
    in the supplied files. Small faces or missing eye pairs remain Unknown.
    """
    if min(face.shape[:2]) < 60:
        return "Unknown"
    height, width = face.shape[:2]
    scale_x, scale_y = 240/width, 240/height
    gray = cv2.cvtColor(cv2.resize(face, (240, 240)), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 40, 100)
    if len(eyes) == 2:
        centers = sorted(((a+c)*scale_x/2, (b+d)*scale_y/2) for a,b,c,d in eyes)
    else:
        # A face cascade can still locate a face when thick frames hide the eyes.
        centers = [(65, 88), (175, 88)]
    (lx, ly), (rx, ry) = centers
    distance = rx-lx
    cy = (ly+ry)/2
    xa, xb = max(0, round(lx+distance*.30)), min(240, round(rx-distance*.30))
    ya, yb = max(0, round(cy-distance*.18)), min(240, round(cy+distance*.22))
    bridge = edges[ya:yb, xa:xb]
    lines = cv2.HoughLinesP(bridge, 1, np.pi/180, threshold=7,
                           minLineLength=max(7, round(distance*.12)), maxLineGap=3)
    bridge_line = lines is not None and any(
        abs(int(y2)-int(y1)) < .5*abs(int(x2)-int(x1))
        for x1,y1,x2,y2 in lines[:, 0])
    # Look below the pupils for both lens rims; eyebrows lie above this band.
    evidence = []
    for cx, ey in centers:
        xa, xb = max(0, round(cx-distance*.48)), min(240, round(cx+distance*.48))
        ya, yb = max(0, round(ey+distance*.18)), min(240, round(ey+distance*.65))
        region = edges[ya:yb, xa:xb]
        evidence.append(float(np.mean(region > 0)) if region.size else 0)
    if bridge_line and min(evidence) > .018:
        return "Glasses?"
    if len(eyes) == 2 and not bridge_line and max(evidence) < .025:
        return "No glasses?"
    return "Unknown"


class MaskDetector:
    """LBP/HOG faces, Haar support and eye-pair recovery for occluded faces."""

    def __init__(self, method="lbp", config=None, root=ROOT):
        self.method = method
        self.config = config or DetectorConfig()
        root = Path(root)
        self.face = load_detector(method, root / "models" / "lbpcascade_frontalface.xml")
        haar_dir = Path(cv2.data.haarcascades)
        self.haar = load_cascade(haar_dir / "haarcascade_frontalface_default.xml", "Haar face")
        self.eye = load_cascade(root / "haarcascade_eye_tree_eyeglasses.xml", "eye/eyeglasses")
        self.plain_eye = load_cascade(haar_dir / "haarcascade_eye.xml", "eye")
        self.left_eye = load_cascade(haar_dir / "haarcascade_lefteye_2splits.xml", "left eye")
        self.right_eye = load_cascade(haar_dir / "haarcascade_righteye_2splits.xml", "right eye")

    def face_regions(self, frame, gray):
        """Cheap head-shaped skin components for masked-face acquisition.

        These are bounded, textured candidate head ROIs, not detections. Eyes
        must subsequently verify them. No eye cascade scans the whole scene.
        Frontal-face detections provide the colour-independent alternative.
        """
        h,w = frame.shape[:2]
        scale = min(1.0,320/w,480/h)
        small = cv2.resize(frame,(round(w*scale),round(h*scale))) if scale < 1 else frame
        ycc = cv2.cvtColor(small,cv2.COLOR_BGR2YCrCb).astype(np.int16)
        skin = ((ycc[:,:,0] > 25) & (ycc[:,:,1] > 128) & (ycc[:,:,1] < 185) &
                (ycc[:,:,2] > 65) & (ycc[:,:,2] < 145) &
                (ycc[:,:,1]-ycc[:,:,2] > 8)).astype(np.uint8)*255
        # Exclude yellow/green background surfaces that overlap broad YCrCb
        # skin thresholds. This is only a proposal cue, not a face rejection
        # criterion for the colour-independent HOG/LBP/Haar path.
        bgr = small.astype(np.int16)
        skin[(bgr[:,:,2] <= bgr[:,:,1]+4) | (bgr[:,:,2] <= bgr[:,:,0]+8)] = 0
        skin = cv2.medianBlur(skin,5)
        skin = cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        _,_,stats,_ = cv2.connectedComponentsWithStats(skin)
        regions = []
        for x,y,bw,bh,area in sorted(stats[1:],key=lambda row:int(row[4]),reverse=True):
            if area < 180 or area > skin.size*.70 or not .48 < bw/max(1,bh) < 4.0:
                continue
            cx = (x+bw/2)/scale
            top = (y-bw*.15)/scale
            fw,fh = bw*1.25/scale,max(bh*1.15,bw*1.85)/scale
            box = (max(0,round(cx-fw/2)),max(0,round(top)),
                   min(w,round(cx+fw/2)),min(h,round(top+fh)))
            if valid_face_box(box,gray.shape,(40,40)) and face_texture(gray,box):
                if not any(overlap(box,old) > .70 for old in regions):
                    regions.append(box)
            if len(regions) >= 8:
                break
        return regions

    def _eyes(self, gray, box):
        if not valid_face_box(box,gray.shape) or not face_texture(gray,box):
            return ()
        x1, y1, x2, y2 = box
        height, width = y2-y1, x2-x1
        top, bottom = y1+round(height*.10), y1+round(height*.60)
        roi = gray[top:bottom, x1:x2]
        minimum = max(8, round(width*.10))
        raw = self.eye.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=3,
                                       minSize=(minimum, minimum))
        eyes = [(x1+int(x), top+int(y), x1+int(x+w), top+int(y+h)) for x,y,w,h in raw]
        pairs = eye_pairs(eyes)
        if not pairs:
            raw = self.plain_eye.detectMultiScale(roi, scaleFactor=1.07, minNeighbors=3,
                                                  minSize=(minimum, minimum))
            for x,y,w,h in raw:
                box = (x1+int(x), top+int(y), x1+int(x+w), top+int(y+h))
                if not any(overlap(box, eye) > .4 for eye in eyes):
                    eyes.append(box)
            pairs = eye_pairs(eyes)
        if not pairs:
            # Independent side cascades recover eyes that the glasses tree misses.
            for start, end, cascade in ((x1, x1+width//2, self.left_eye),
                                         (x1+width//2, x2, self.right_eye)):
                raw = cascade.detectMultiScale(gray[top:bottom, start:end],
                    scaleFactor=1.1, minNeighbors=3, minSize=(minimum, minimum))
                eyes.extend((start+int(x), top+int(y), start+int(x+w), top+int(y+h))
                            for x,y,w,h in raw)
            pairs = eye_pairs(eyes)
        if pairs:
            return tuple(pairs[0])
        return tuple(sorted(eyes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:1])

    def profile_faces(self, frame, gray, region=None, occupied=(), occupied_eyes=(),
                      angles=None, head_regions=None):
        if self.method != "lbp" or not self.config.enable_profile:
            return []
        if head_regions is None:
            head_regions = self.face_regions(frame,gray) if region is None else ()
        found = self.face.pose_candidates(gray,self.config,region,angles=angles,
            recovery_regions=head_regions,rotation_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
        results = []
        for result in found:
            if any(overlap(result.box,box) > .55 for box in occupied):
                continue
            # A partial profile proposal can cover the same visible eye as an
            # already accepted frontal face, even with little box overlap.
            if any(overlap(eye,known) > .4 for eye in result.eyes for known in occupied_eyes):
                continue
            # Frontal skin/eyeglass heuristics are not calibrated for a side
            # view. Keep a real face box without inventing attribute labels.
            mask,glasses,ratio = 'Unknown','Unknown',None
            if result.source.startswith('LBP Rotated') and result.quad:
                face,local_eyes = aligned_face(frame,result.quad,result.eyes)
                mask,ratio = oronasal_eye_region_comparison(face)
                glasses = glasses_detection(face,local_eyes)
            results.append(FaceResult(result.box,result.eyes,mask,glasses,result.source,
                                      ratio,result.angle,result.quad))
        return results

    def detect(self, frame, gray=None, pose_angles=None):
        if gray is None:
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        height, width = gray.shape[:2]
        candidates = [(box, self.method.upper()) for box in
                      detect_faces(gray, self.face, self.method, self.config, frame=frame,include_profiles=False)]
        raw, _, weights = self.haar.detectMultiScale3(gray, scaleFactor=self.config.scale_factor,
            minNeighbors=max(4, self.config.min_neighbors), minSize=self.config.min_size,
            outputRejectLevels=True)
        haar_support = [(tuple(map(int, (x,y,x+w,y+h))), float(weight))
                        for (x,y,w,h), weight in zip(raw, weights)]
        for box, weight in haar_support:
            matching = next((index for index, (other, _) in enumerate(candidates)
                             if overlap(box, other) > .45), None)
            if matching is None:
                candidates.append((box, "Haar"))
            else:
                other = candidates[matching][0]
                if weight >= 5 and (box[2]-box[0])*(box[3]-box[1]) > 1.5*(other[2]-other[0])*(other[3]-other[1]):
                    candidates[matching] = (box, "Haar")

        # Validate frontal-face proposals before they can suppress recovery from
        # eyes. A false detection on a mask/nose must not hide the actual face.
        accepted = []
        eye_cache = {}
        for box, source in candidates:
            if not valid_face_box(box,gray.shape,self.config.min_size) or not face_texture(gray,box):
                continue
            found_eyes = self._eyes(gray, box)
            if source in ("LBP", "Haar") and len(found_eyes) < 2:
                if not any(overlap(box, other) > .45 and weight >= 5
                           for other, weight in haar_support):
                    continue
            accepted.append((box, source))
            eye_cache[box] = found_eyes
        candidates = accepted

        # Recover covered faces from validated head ROIs, never scene-wide eyes.
        recovery_eyes = {}
        head_regions = self.face_regions(frame,gray)
        for region in head_regions:
            if any(overlap(region,box) > .75 for box,_ in candidates):
                continue
            found = self._eyes(gray,region)
            if len(found) != 2:
                continue
            left,right = found
            lx,ly = (left[0]+left[2])/2,(left[1]+left[3])/2
            rx,ry = (right[0]+right[2])/2,(right[1]+right[3])/2
            distance = rx-lx
            cx,cy = (lx+rx)/2,(ly+ry)/2
            box = (max(0,round(cx-distance*1.125)),max(0,round(cy-distance*.936)),
                   min(width,round(cx+distance*1.125)),min(height,round(cy+distance*1.664)))
            if not valid_face_box(box,gray.shape,self.config.min_size) or not face_texture(gray,box):
                continue
            if any(overlap(box,old) > .45 for old,_ in candidates):
                continue
            candidates.append((box,"Eyes"))
            recovery_eyes[box] = found

        results = []
        for box, source in candidates:
            x1, y1, x2, y2 = box
            face = frame[y1:y2, x1:x2]
            eyes = recovery_eyes[box] if source == "Eyes" else eye_cache[box]
            mask, ratio = oronasal_eye_region_comparison(face)
            local_eyes = tuple((a-x1,b-y1,c-x1,d-y1) for a,b,c,d in eyes)
            glasses = glasses_detection(face, local_eyes)
            results.append(FaceResult(box, eyes, mask, glasses, source, ratio))
        results.extend(self.profile_faces(frame,gray,occupied=[r.box for r in results],
            occupied_eyes=[eye for r in results for eye in r.eyes],angles=pose_angles,
            head_regions=head_regions))
        kept = suppress_boxes([r.box for r in results])
        return [r for r in results if r.box in kept]
