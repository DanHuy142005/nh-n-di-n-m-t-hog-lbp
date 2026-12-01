"""Reconstructed Python maskdetection.h pipeline using OpenCV, without training.

The supplied C++ references missing preprocessing/facedetection/postprocessing
headers. Their stages are implemented here. Mask and glasses decisions are
heuristics, not probabilities from trained mask/eyewear classifiers.
"""
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from detectors import (DetectorConfig, detect_faces, load_detector,
                       valid_face_box, suppress_boxes, face_texture, aligned_face, detection_view,
                       filter_face_eyes, rotated_view, mapped_box)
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
    from_tracking: bool = False
    track_id: int | None = None
    score: float | None = None
    score_source: str | None = None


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


def _paired_lens_rims(gray):
    """Recover two aligned lens outlines in a normalized, low-contrast face crop."""
    enhanced = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(6,6)).apply(gray)
    # Check nearby edge strengths and bridge small gaps caused by reflections.
    # Compare the lower edges, which are less likely to merge with eyebrows.
    for threshold, gap in ((22,5),(20,5),(24,7),(30,5)):
        edges = cv2.Canny(enhanced,threshold,2.5*threshold)
        closed = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((gap,gap),np.uint8))
        contours, _ = cv2.findContours(closed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        rims = []
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            if (44 <= w <= 103 and 24 <= h <= 76 and 1.05 <= w/h <= 3.1
                    and 23 <= y <= 109 and 73 <= y+h <= 151
                    and cv2.contourArea(contour) >= .50*w*h):
                rims.append((x,y,w,h))
        for (x1,y1,w1,h1), (x2,y2,w2,h2) in combinations(sorted(rims),2):
            center1,center2 = x1+w1/2,x2+w2/2
            if (center1 < 116 and center2 > 124 and abs((center1+center2)/2-120) <= 20
                    and 7 <= x2-x1-w1 <= 43 and .65 <= w1/w2 <= 1/.65
                    and .55 <= h1/h2 <= 1/.55 and abs(y1+h1-y2-h2) <= 12):
                return True
    return False


def glasses_detection(face, eyes):
    """Look for a bridge and rim evidence around the eyes."""
    if min(face.shape[:2]) < (48 if len(eyes) == 2 else 60):
        return "Unknown"
    height, width = face.shape[:2]
    scale_x, scale_y = 240/width, 240/height
    gray = cv2.cvtColor(cv2.resize(face, (240, 240)), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 30, 75)
    if len(eyes) == 2:
        centers = sorted(((a+c)*scale_x/2, (b+d)*scale_y/2) for a,b,c,d in eyes)
    else:
        # Without a verified eye pair, only strong bilateral evidence counts.
        centers = [(65, 88), (175, 88)]
    (lx, ly), (rx, ry) = centers
    distance = rx-lx
    cx, cy = (lx+rx)/2, (ly+ry)/2
    if distance < 48:
        return "Unknown"
    xa, xb = max(0, round(lx+distance*.29)), min(240, round(rx-distance*.29))
    # A mask seam is usually below the bridge. Also require the line to
    # reach the centre of the face so edges on one side cannot qualify.
    ya, yb = max(0, round(cy-distance*.22)), min(240, round(cy+distance*.11))
    bridge = edges[ya:yb, xa:xb]
    lines = cv2.HoughLinesP(bridge, 1, np.pi/180, threshold=6,
                           minLineLength=max(7, round(distance*.12)), maxLineGap=3)
    span = max((abs(int(x2)-int(x1))/distance for x1,y1,x2,y2 in lines[:,0]
                if abs(int(y2)-int(y1)) < .6*abs(int(x2)-int(x1))
                and min(x1,x2)+xa < cx+.08*distance and max(x1,x2)+xa > cx-.08*distance),
               default=0.) if lines is not None else 0.

    def density(left, top, right, bottom):
        region = edges[max(0,round(top)):min(240,round(bottom)),
                       max(0,round(left)):min(240,round(right))]
        return float(np.mean(region > 0)) if region.size else 0.

    rims, outside = [], []
    for (x,y), side in zip(centers,(-1,1)):
        rims.append(density(x-.34*distance,y+.19*distance,x+.34*distance,y+.44*distance))
        a,b = sorted((x+side*.24*distance,x+side*.55*distance))
        outside.append(density(a,y-.17*distance,b,y+.32*distance))

    paired = len(eyes) == 2
    linked = span >= .12 and min(rims) >= .019 and (min(outside) >= .04 or span >= .20)
    outlined = min(rims) >= .04 and min(outside) >= .075
    # In an angled view one clear lens plus a centred bridge can be visible,
    # while the far lens is nearly edge-on.
    one_lens = span >= .11 and any(rim >= .06 and edge >= .055 for rim,edge in zip(rims,outside))
    if (paired and (linked or outlined or one_lens)) or (not paired and span >= .16 and linked and min(outside) >= .03):
        return "Glasses?"
    if _paired_lens_rims(gray):
        return "Glasses?"
    if paired and span < .12 and ((min(outside) < .04 and max(rims) < .065) or
                                  (max(rims) < .037 and min(outside) < .065)):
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
        self.haar_alt = load_cascade(haar_dir / 'haarcascade_frontalface_alt2.xml','Haar face verifier')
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
        video = self.config.video_mode
        skin = ((ycc[:,:,0] > (8 if video else 25)) & (ycc[:,:,1] > 128) & (ycc[:,:,1] < 185) &
                (ycc[:,:,2] > 65) & (ycc[:,:,2] < 145) &
                (ycc[:,:,1]-ycc[:,:,2] > 8)).astype(np.uint8)*255
        # Exclude yellow/green background surfaces that overlap broad YCrCb
        # skin thresholds. This is only a proposal cue, not a face rejection
        # criterion for the colour-independent HOG/LBP/Haar path.
        bgr = small.astype(np.int16)
        if video:
            # Relative chroma avoids an absolute +4/+8 RGB gap excluding dim
            # skin. These are proposals only; native face/eye evidence verifies.
            skin[(bgr[:,:,2] < bgr[:,:,1]*1.02) | (bgr[:,:,2] < bgr[:,:,0]*1.04)] = 0
        else:
            skin[(bgr[:,:,2] <= bgr[:,:,1]+4) | (bgr[:,:,2] <= bgr[:,:,0]+8)] = 0
        skin = cv2.medianBlur(skin,5)
        skin = cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        _,_,stats,_ = cv2.connectedComponentsWithStats(skin)
        regions = []
        for x,y,bw,bh,area in sorted(stats[1:],key=lambda row:int(row[4]),reverse=True):
            if area < (70 if video else 180) or area > skin.size*.70 or not .48 < bw/max(1,bh) < 4.0:
                continue
            cx = (x+bw/2)/scale
            top = (y-bw*.15)/scale
            fw,fh = bw*1.25/scale,max(bh*1.15,bw*1.85)/scale
            box = (max(0,round(cx-fw/2)),max(0,round(top)),
                   min(w,round(cx+fw/2)),min(h,round(top+fh)))
            if valid_face_box(box,gray.shape,(24,24) if video else (40,40)) and face_texture(gray,box):
                if not any(overlap(box,old) > .70 for old in regions):
                    regions.append(box)
            if len(regions) >= 8:
                break
        return regions

    def _eyes(self, gray, box, _scaled=False):
        if not valid_face_box(box,gray.shape) or not face_texture(gray,box):
            return ()
        x1, y1, x2, y2 = box
        height, width = y2-y1, x2-x1
        if self.config.video_mode and width < 140 and not _scaled:
            factor = min(3.,140/width)
            crop = cv2.resize(gray[y1:y2,x1:x2],(round(width*factor),round(height*factor)),
                              interpolation=cv2.INTER_CUBIC)
            eyes = self._eyes(crop,(0,0,crop.shape[1],crop.shape[0]),_scaled=True)
            return tuple((x1+round(a/factor),y1+round(b/factor),x1+round(c/factor),y1+round(d/factor))
                         for a,b,c,d in eyes)
        top, bottom = y1+round(height*.10), y1+round(height*.60)
        roi = gray[top:bottom, x1:x2]
        minimum = max(8, round(width*.10))
        maximum = max(minimum,round(min(width*.34,height*.34)))
        raw = self.eye.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=3,
                                       minSize=(minimum, minimum),maxSize=(maximum,maximum))
        eyes = [(x1+int(x), top+int(y), x1+int(x+w), top+int(y+h)) for x,y,w,h in raw]
        eyes = list(filter_face_eyes(eyes,box))
        pairs = eye_pairs(eyes)
        if not pairs:
            raw = self.plain_eye.detectMultiScale(roi, scaleFactor=1.07, minNeighbors=3,
                                                  minSize=(minimum, minimum),maxSize=(maximum,maximum))
            for x,y,w,h in raw:
                eye_box = (x1+int(x), top+int(y), x1+int(x+w), top+int(y+h))
                if not any(overlap(eye_box, eye) > .4 for eye in eyes):
                    eyes.append(eye_box)
            eyes = list(filter_face_eyes(eyes,box))
            pairs = eye_pairs(eyes)
        if not pairs:
            # Independent side cascades recover eyes that the glasses tree misses.
            for start, end, cascade in ((x1, x1+width//2, self.left_eye),
                                         (x1+width//2, x2, self.right_eye)):
                raw = cascade.detectMultiScale(gray[top:bottom, start:end],
                    scaleFactor=1.1, minNeighbors=3, minSize=(minimum, minimum),maxSize=(maximum,maximum))
                eyes.extend((start+int(x), top+int(y), start+int(x+w), top+int(y+h))
                            for x,y,w,h in raw)
            eyes = list(filter_face_eyes(eyes,box))
            pairs = eye_pairs(eyes)
        if pairs:
            return tuple(pairs[0])
        return tuple(sorted(eyes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:1])

    def _video_face_support(self, gray, box):
        a,b,c,d = box
        w,h = c-a,d-b
        x,y = max(0,a-w//5),max(0,b-h//5)
        right,bottom = min(gray.shape[1],c+w//5),min(gray.shape[0],d+h//5)
        raw = self.haar_alt.detectMultiScale(gray[y:bottom,x:right],scaleFactor=1.08,
            minNeighbors=3,minSize=(max(20,round(w*.6)),max(20,round(h*.6))))
        return any(overlap(box,(x+int(i),y+int(j),x+int(i+pw),y+int(j+ph))) > .65 for i,j,pw,ph in raw)

    def _video_pair_support(self, gray, box, pair):
        """Cross-check eye-only acquisition without any skin-tone condition."""
        a,b,c,d = box
        factor = min(3.,max(1.,160/(c-a)))
        crop = cv2.resize(gray[b:d,a:c],(round((c-a)*factor),round((d-b)*factor)))
        upper = crop[:round(crop.shape[0]*.65)]
        detected = []
        for cascade in (self.eye,self.plain_eye):
            raw = cascade.detectMultiScale(upper,scaleFactor=1.08,minNeighbors=3,
                minSize=(max(8,round(crop.shape[1]*.08)),)*2,
                maxSize=(max(20,round(crop.shape[1]*.4)),)*2)
            detected.append([(a+round(x/factor),b+round(y/factor),
                              a+round((x+w)/factor),b+round((y+h)/factor)) for x,y,w,h in raw])
        return all(all(any(overlap(eye,other) > .3 for other in group) for group in detected) for eye in pair)

    def profile_faces(self, frame, gray, region=None, occupied=(), occupied_eyes=(),
                      angles=None, head_regions=None, *, classify_attributes=True):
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
            if classify_attributes and result.source.startswith('LBP Rotated') and result.quad:
                face,local_eyes = aligned_face(frame,result.quad,result.eyes)
                mask,ratio = oronasal_eye_region_comparison(face)
                glasses = glasses_detection(face,local_eyes)
            score = result.score if self.config.report_scores and result.source != 'LBP Rotated Eyes' else None
            results.append(FaceResult(result.box,result.eyes,mask,glasses,result.source,
                                      ratio,result.angle,result.quad,score=score,
                                      score_source=result.source if score is not None else None))
        return results

    def enhanced_hog_faces(self, frame):
        """Contrast fallback for webcam HOG; attributes still use original BGR."""
        if self.method != 'hog':
            return []
        enhanced,gray = detection_view(frame,'hog')
        boxes = detect_faces(gray,self.face,'hog',self.config,frame=enhanced)
        return [FaceResult(box,self._eyes(gray,box),'Unknown','Unknown','HOG')
                for box in boxes if face_texture(gray,box)]

    def rotated_hog_faces(self, frame, angles):
        """Webcam recovery with the same HOG model in upright rotated views."""
        if self.method != 'hog':
            return []
        results = []
        for angle in angles:
            if not angle:
                continue
            view,forward = rotated_view(frame,angle)
            gray = cv2.equalizeHist(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY))
            boxes = detect_faces(gray,self.face,'hog',self.config,frame=view)
            inverse = cv2.invertAffineTransform(forward)
            for box in boxes:
                mapped = mapped_box(box,inverse,frame.shape)
                if mapped is None or not valid_face_box(mapped[0],frame.shape,self.config.min_size):
                    continue
                eyes = []
                for eye in self._eyes(gray,box):
                    mapped_eye = mapped_box(eye,inverse,frame.shape)
                    if mapped_eye is not None:
                        eyes.append(mapped_eye[0])
                results.append(FaceResult(mapped[0],tuple(eyes),'Unknown','Unknown',
                                          'HOG Rotated',None,float(angle),mapped[1]))
        return results

    def alternative_faces(self, frame, gray=None, config=None, allow_single=False):
        """Light support scan for glasses/pitch without repeating HOG or roll scans."""
        if gray is None:
            gray = detection_view(frame,self.method)[1]
        config = config or self.config
        options = dict(scaleFactor=config.scale_factor, minNeighbors=max(4,config.min_neighbors),
                       minSize=config.min_size)
        if config.report_scores:
            raw, _, scores = self.haar_alt.detectMultiScale3(gray, outputRejectLevels=True, **options)
        else:
            raw = self.haar_alt.detectMultiScale(gray, **options)
            scores = [None] * len(raw)
        found = []
        for (x,y,w,h),score in zip(raw,scores):
            box = tuple(map(int,(x,y,x+w,y+h)))
            if not valid_face_box(box,gray.shape,config.min_size) or not face_texture(gray,box):
                continue
            eyes = self._eyes(gray,box)
            if not eyes or (len(eyes)<2 and not allow_single and not self._video_pair_support(gray,box,eyes)):
                continue
            found.append(FaceResult(box,eyes,'Unknown','Unknown','Haar Alt2',
                                    score=float(score) if score is not None else None,
                                    score_source='Haar Alt2' if score is not None else None))
        return found

    def low_light_faces(self, frame):
        """Recover a shadowed face in the reduced webcam view after a miss."""
        luminance = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(luminance)
        config = self.config
        raw, _, weights = self.haar.detectMultiScale3(
            gray, scaleFactor=config.scale_factor, minNeighbors=max(4, config.min_neighbors),
            minSize=config.min_size, outputRejectLevels=True)
        found = []
        for (x, y, w, h), weight in zip(raw, weights):
            box = tuple(map(int, (x, y, x + w, y + h)))
            if weight < 5 or not valid_face_box(box, gray.shape, config.min_size):
                continue
            # Glasses and shadows can hide the eyes. Require a second frontal
            # cascade in the same region before accepting the face anyway.
            if face_texture(gray, box) and self._video_face_support(gray, box):
                found.append(FaceResult(box, self._eyes(gray, box), "Unknown", "Unknown", "Haar"))
        return found

    def detect(self, frame, gray=None, pose_angles=None, small_faces=False, recover_eyes=True,
               primary_only=False, *, classify_attributes=True):
        detection_frame = frame
        if self.config.video_mode:
            detection_frame,gray = detection_view(frame,self.method)
        elif gray is None:
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        config = self.config
        if small_faces:
            config = replace(config,scale_factor=min(config.scale_factor,1.08),
                min_size=tuple(20 if value == 24 else value for value in config.min_size),
                upsample=max(1,config.upsample) if self.method == 'hog' else config.upsample)
        height, width = gray.shape[:2]
        primary = detect_faces(gray, self.face, self.method, config, frame=detection_frame,
                               include_profiles=False, with_scores=config.report_scores)
        native = primary if config.report_scores else [(box,None) for box in primary]
        candidates = [(box, self.method.upper()) for box, _ in native]
        scores = {box: (score, self.method.upper()) for box, score in native if score is not None}
        if primary_only:
            raw,weights = [],[]
        else:
            raw, _, weights = self.haar.detectMultiScale3(gray, scaleFactor=config.scale_factor,
                minNeighbors=max(4, config.min_neighbors), minSize=config.min_size,
                outputRejectLevels=True)
        haar_support = [(tuple(map(int, (x,y,x+w,y+h))), float(weight))
                        for (x,y,w,h), weight in zip(raw, weights)]
        for box, weight in haar_support:
            matching = next((index for index, (other, _) in enumerate(candidates)
                             if overlap(box, other) > .45), None)
            if matching is None:
                candidates.append((box, "Haar"))
                if config.report_scores:
                    scores[box] = (weight, "Haar")
            else:
                other = candidates[matching][0]
                if weight >= 5 and (box[2]-box[0])*(box[3]-box[1]) > 1.5*(other[2]-other[0])*(other[3]-other[1]):
                    candidates[matching] = (box, "Haar")
                    if config.report_scores:
                        scores[box] = (weight, "Haar")

        # Validate frontal-face proposals before they can suppress recovery from
        # eyes. A false detection on a mask/nose must not hide the actual face.
        accepted = []
        eye_cache = {}
        for box, source in candidates:
            if not valid_face_box(box,gray.shape,config.min_size) or not face_texture(gray,box):
                continue
            found_eyes = self._eyes(gray, box)
            if source in ("LBP", "Haar") and len(found_eyes) < 2:
                # A 20-60px face cannot reliably supply two >=8px eye windows.
                # Independent, aligned LBP+Haar support can validate that case;
                # larger weak detections retain the original stricter gate.
                tiny_agreement = self.config.video_mode and source == 'LBP' and max(box[2]-box[0],box[3]-box[1]) < 90
                if primary_only:
                    if not found_eyes or not self._video_face_support(gray,box):
                        continue
                elif not any(overlap(box, other) > (.65 if tiny_agreement else .45) and
                           weight >= (3.0 if tiny_agreement else 5) and
                           (not tiny_agreement or
                            .65 < (box[2]-box[0])/max(1,other[2]-other[0]) < 1.55)
                           for other, weight in haar_support):
                    continue
                if self.config.video_mode and (not found_eyes or source == 'Haar'):
                    if not self._video_face_support(gray,box):
                        continue
            if self.config.video_mode and source in ('LBP','Haar'):
                # CLAHE can also amplify curtains/printed textures. A lone
                # Haar proposal, or a tiny LBP proposal, needs independent
                # frontal or two-cascade eye support, not two arbitrary blobs.
                needs_support = source == 'Haar' or max(box[2]-box[0],box[3]-box[1]) < 90
                if needs_support and not found_eyes:
                    continue
                if needs_support and not self._video_face_support(gray,box):
                    if len(found_eyes)!=2 or not self._video_pair_support(gray,box,found_eyes):
                        continue
            accepted.append((box, source))
            eye_cache[box] = found_eyes
        candidates = accepted

        # The alternative frontal cascade recovers glasses and moderate pitch
        # that the default frontal model misses. This is a support pass only;
        # an eye must agree in two independent eye cascades before acquisition.
        if not primary_only:
            for alternative in self.alternative_faces(frame,gray,config):
                box,eyes = alternative.box,alternative.eyes
                match = next((i for i,(other,_) in enumerate(candidates) if overlap(box,other)>.65),None)
                if match is not None:
                    other,source = candidates[match]
                    ratio = (box[2]-box[0])*(box[3]-box[1])/max(1,(other[2]-other[0])*(other[3]-other[1]))
                    if not .35 < ratio < .8:
                        continue
                if match is None:
                    candidates.append((box,'Haar Alt2'))
                else:
                    candidates[match] = (box,source)
                eye_cache[box] = eyes
                if alternative.score is not None:
                    scores[box] = (alternative.score, alternative.score_source)

        # Recover covered faces from validated head ROIs, never scene-wide eyes.
        recovery_eyes = {}
        head_regions = (self.face_regions(frame,gray) if not primary_only and (recover_eyes or
                        (self.method == 'lbp' and pose_angles != (0,))) else ())
        for region in head_regions if recover_eyes else ():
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
            if self.config.video_mode and not self._video_pair_support(gray,box,found):
                continue
            if any(overlap(box,old) > .45 for old,_ in candidates):
                continue
            candidates.append((box,"Eyes"))
            recovery_eyes[box] = found

        results = []
        for box, source in candidates:
            eyes = recovery_eyes[box] if source == "Eyes" else eye_cache[box]
            mask, glasses, ratio = 'Unknown', 'Unknown', None
            if classify_attributes:
                x1, y1, x2, y2 = box
                face = frame[y1:y2, x1:x2]
                mask, ratio = oronasal_eye_region_comparison(face)
                local_eyes = tuple((a-x1,b-y1,c-x1,d-y1) for a,b,c,d in eyes)
                glasses = glasses_detection(face, local_eyes)
            score, score_source = scores.get(box, (None, None))
            results.append(FaceResult(box, eyes, mask, glasses, source, ratio,
                                      score=score, score_source=score_source))
        if not primary_only:
            results.extend(self.profile_faces(frame,gray,occupied=[r.box for r in results],
                occupied_eyes=[eye for r in results for eye in r.eyes],angles=pose_angles,
                head_regions=head_regions,classify_attributes=classify_attributes))
        kept = suppress_boxes([r.box for r in results])
        return [r for r in results if r.box in kept]
