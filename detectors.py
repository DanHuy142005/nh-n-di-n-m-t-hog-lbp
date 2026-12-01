"""LBP and lazily loaded Dlib HOG adapters."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from helper import load_cascade

LBP_ANGLES = (0, 15, -15, 30, -30, 45, -45)

@dataclass(frozen=True)
class DetectorConfig:
    scale_factor: float = 1.1
    min_neighbors: int = 4
    min_size: tuple[int, int] = (24, 24)
    upsample: int = 0
    hog_threshold: float = 0.15
    enable_profile: bool = True
    video_mode: bool = False
    video_detect_width: int = 960
    redetect_interval: float = .6
    report_scores: bool = False


def detection_view(frame, method):
    """Local luminance contrast for detection, never for attribute decisions.

    Preserve chroma in HOG's RGB input. No skin colour or brightness threshold
    decides whether a person is allowed to be a face.
    """
    ycc = cv2.cvtColor(frame,cv2.COLOR_BGR2YCrCb)
    ycc[:,:,0] = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(ycc[:,:,0])
    enhanced = cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)
    gray = cv2.cvtColor(enhanced,cv2.COLOR_BGR2GRAY)
    return enhanced,gray

def load_detector(method: str, cascade_path: Path) -> object:
    if method == "hog":
        from HOG.detector import ObjectDetector
        return ObjectDetector()
    if method != "lbp":
        raise ValueError(f"Unknown method: {method}")
    return LBPDetector(cascade_path)

def detect_faces(gray: np.ndarray, detector: object, method: str,
                 config: DetectorConfig, frame=None, include_profiles=True, *, with_scores=False):
    height, width = gray.shape[:2]
    if method == "lbp":
        options = dict(scaleFactor=config.scale_factor, minNeighbors=config.min_neighbors,
                       minSize=config.min_size)
        if with_scores and isinstance(detector, LBPDetector):
            raw, _, scores = detector.frontal.detectMultiScale3(gray, outputRejectLevels=True, **options)
        else:
            raw = detector.detectMultiScale(gray, **options)
            scores = [None] * len(raw)
        boxes = [(int(x), int(y), int(x)+int(w), int(y)+int(h)) for x,y,w,h in raw]
        if include_profiles and config.enable_profile and isinstance(detector,LBPDetector):
            raw_gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame is not None else None
            poses = detector.pose_candidates(gray,config,rotation_gray=raw_gray)
            boxes.extend(pose.box for pose in poses)
            scores = [*scores, *(p.score if p.source != 'LBP Rotated Eyes' else None for p in poses)]
    elif method == "hog":
        # Match the supplied webcam example: Dlib receives RGB, while OpenCV
        # face/eye cascades and the rest of the pipeline continue using gray.
        hog_image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) if frame is not None else gray
        # Dlib exposes native scores without a second detection pass. Simple
        # callable adapters remain supported for alternate implementations.
        if callable(getattr(type(detector), "run", None)):
            rectangles, scores, _ = detector.run(hog_image, config.upsample,
                                                  min(0.0,config.hog_threshold))
            selected = [(r, float(score)) for r, score in zip(rectangles, scores)
                        if float(score) >= config.hog_threshold]
            rectangles = [r for r, _ in selected]
            scores = [score for _, score in selected]
        else:
            rectangles = list(detector(hog_image, config.upsample))
            scores = [None] * len(rectangles)
        boxes = [(int(r.left()), int(r.top()), int(r.right())+1, int(r.bottom())+1)
                 for r in rectangles]
    else:
        raise ValueError(f"Unknown method: {method}")
    clipped = [(max(0,min(width,x1)), max(0,min(height,y1)),
                max(0,min(width,x2)), max(0,min(height,y2))) for x1,y1,x2,y2 in boxes]
    kept = suppress_boxes([b for b in clipped if valid_face_box(b, gray.shape, config.min_size)])
    if not with_scores:
        return kept
    score_by_box = dict(zip(clipped, scores))
    return [(box, float(score_by_box[box]) if score_by_box[box] is not None else None) for box in kept]


def valid_face_box(box, shape, minimum=(24,24)):
    x1,y1,x2,y2 = box
    h,w = shape[:2]
    bw,bh = x2-x1,y2-y1
    return (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and
            bw >= minimum[0] and bh >= minimum[1] and .55 <= bw/bh <= 1.65)


def suppress_boxes(boxes, threshold=.45):
    """Keep one face per overlapping group, using IoU and nested-box checks."""
    kept = []
    for box in sorted(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True):
        area = (box[2]-box[0])*(box[3]-box[1])
        duplicate = False
        for old in kept:
            intersection = max(0,min(box[2],old[2])-max(box[0],old[0]))*max(0,min(box[3],old[3])-max(box[1],old[1]))
            other = (old[2]-old[0])*(old[3]-old[1])
            if intersection/max(1,area+other-intersection) > threshold or intersection/max(1,min(area,other)) > .85:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return sorted(kept,key=boxes.index)


def face_texture(gray, box):
    """Reject flat walls/illumination gradients before searching for eyes."""
    x1,y1,x2,y2 = box
    crop = gray[y1:y2,x1:x2]
    if not crop.size:
        return False
    crop = cv2.resize(crop,(80,80)).astype(np.float32)
    detail = (np.abs(np.diff(crop,axis=0)).mean()+np.abs(np.diff(crop,axis=1)).mean())/2
    return float(crop.std()) >= 8 and float(detail) >= 1.8


def filter_face_eyes(eyes, box, quad=()):
    """Reject eye windows on cheeks, clothes or background, in head coordinates."""
    a,b,c,d = box
    if c <= a or d <= b:
        return ()
    transform = (cv2.getPerspectiveTransform(np.float32(quad),
                 np.float32([[0,0],[1,0],[1,1],[0,1]])) if quad else None)
    kept = []
    for eye in eyes:
        x,y,right,bottom = eye
        if right <= x or bottom <= y:
            continue
        points = np.float32([[[x,y],[right,y],[right,bottom],[x,bottom]]])
        if transform is not None:
            points = cv2.perspectiveTransform(points,transform)[0]
        else:
            points = (points[0]-np.float32([a,b]))/np.float32([c-a,d-b])
        low,high = points.min(axis=0),points.max(axis=0)
        cx,cy = points.mean(axis=0)
        ew,eh = high-low
        limit = .46 if quad else .36
        if (low.min() >= -.04 and high.max() <= 1.04 and
            .10 <= cx <= .90 and .12 <= cy <= .57 and
            .045 <= ew <= limit and .045 <= eh <= limit):
            if eye not in kept:
                kept.append(eye)
    return tuple(kept)


def eye_pair_in_face(pair, box):
    """Eye-only refresh must agree with the size and location of the known head."""
    if len(pair) != 2 or len(filter_face_eyes(pair,box)) != 2:
        return False
    left,right = sorted(pair)
    lx,ly = (left[0]+left[2])/2,(left[1]+left[3])/2
    rx,ry = (right[0]+right[2])/2,(right[1]+right[3])/2
    w,h = box[2]-box[0],box[3]-box[1]
    return (.22*w <= rx-lx <= .68*w and abs(ry-ly) <= .15*h and
            lx < box[0]+.55*w and rx > box[0]+.45*w)


@dataclass(frozen=True)
class ProfileDetection:
    box: tuple[int,int,int,int]
    source: str
    eyes: tuple[tuple[int,int,int,int], ...]
    score: float
    angle: float = 0.0
    quad: tuple = ()


def rotated_view(image, angle):
    """Rotate on an expanded canvas; return the forward source->canvas matrix."""
    h,w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2,h/2),angle,1.0)
    c,s = abs(matrix[0,0]),abs(matrix[0,1])
    nw,nh = int(np.ceil(w*c+h*s)),int(np.ceil(h*c+w*s))
    matrix[:,2] += (nw/2-w/2,nh/2-h/2)
    border = (127,127,127) if image.ndim == 3 else 127
    return cv2.warpAffine(image,matrix,(nw,nh),borderValue=border),matrix


def mapped_box(box, matrix, shape, min_coverage=.90):
    """Map all four corners, reject rotation padding, then clip to real pixels."""
    a,b,c,d = box
    corners = np.float32([[a,b],[c,b],[c,d],[a,d]])
    quad = (corners @ matrix[:,:2].T + matrix[:,2]).astype(np.float32)
    h,w = shape[:2]
    bounds = np.float32([[0,0],[w,0],[w,h],[0,h]])
    area = abs(cv2.contourArea(quad))
    covered,_ = cv2.intersectConvexConvex(quad,bounds)
    if area <= 0 or covered/area < min_coverage:
        return None
    low,high = np.floor(quad.min(axis=0)).astype(int),np.ceil(quad.max(axis=0)).astype(int)
    result = (max(0,int(low[0])),max(0,int(low[1])),min(w,int(high[0])),min(h,int(high[1])))
    return result,tuple(tuple(float(v) for v in point) for point in quad)


def aligned_face(frame, quad, eyes=()):
    """Undo head roll before using the existing mask/glasses heuristics."""
    points = np.float32(quad)
    width = max(8,round(np.linalg.norm(points[1]-points[0])))
    height = max(8,round(np.linalg.norm(points[3]-points[0])))
    scale = min(1.,400/max(width,height))
    width,height = max(8,round(width*scale)),max(8,round(height*scale))
    target = np.float32([[0,0],[width,0],[width,height],[0,height]])
    matrix = cv2.getPerspectiveTransform(points,target)
    face = cv2.warpPerspective(frame,matrix,(width,height),borderMode=cv2.BORDER_REPLICATE)
    local = []
    for a,b,c,d in eyes:
        corners = np.float32([[[a,b],[c,b],[c,d],[a,d]]])
        mapped = cv2.perspectiveTransform(corners,matrix)[0]
        low,high = mapped.min(axis=0),mapped.max(axis=0)
        local.append((max(0,round(float(low[0]))),max(0,round(float(low[1]))),
                      min(width,round(float(high[0]))),min(height,round(float(high[1])))))
    return face,tuple(local)


def suppress_poses(results):
    """Prefer validated eye pairs and native scores over large rotated boxes."""
    kept = []
    for result in sorted(results,key=lambda r:(len(r.eyes)>=2,r.score,-abs(r.angle)),reverse=True):
        area = (result.box[2]-result.box[0])*(result.box[3]-result.box[1])
        for old in kept:
            other = (old.box[2]-old.box[0])*(old.box[3]-old.box[1])
            intersection = max(0,min(old.box[2],result.box[2])-max(old.box[0],result.box[0]))*max(0,min(old.box[3],result.box[3])-max(old.box[1],result.box[1]))
            if intersection/max(1,area+other-intersection) > .35 or intersection/max(1,min(area,other)) > .75:
                break
        else:
            kept.append(result)
    return kept


class LBPDetector:
    """Keep the frontal cascade API and add validated left/right profiles.

    The supplied 20x34 LBP model handles right-facing profiles. Left-facing
    detections are obtained from a flipped image and mapped back explicitly.
    A profile needs one eye OR agreement with a separate profile cascade;
    requiring two frontal eyes would reject the very pose this model supports.
    """

    def __init__(self, cascade_path):
        path = Path(cascade_path)
        self.frontal = load_cascade(path,"LBP")
        root = path.parent.parent if path.parent.name == "models" else path.parent
        profile_path = root / "LBP mat ngang" / "lbpcascade_profileface.xml"
        self.profile = load_cascade(profile_path,"LBP profile") if profile_path.is_file() else None
        data = Path(cv2.data.haarcascades)
        self.profile_eye = load_cascade(data/"haarcascade_eye_tree_eyeglasses.xml","profile eye")
        self.profile_verifier = load_cascade(data/"haarcascade_profileface.xml","Haar profile")
        self.frontal_verifier = load_cascade(data/"haarcascade_frontalface_default.xml","Haar frontal")

    def empty(self):
        return self.frontal.empty()

    def detectMultiScale(self, *args, **kwargs):
        return self.frontal.detectMultiScale(*args,**kwargs)

    def _profile_eyes(self, gray, box):
        x1,y1,x2,y2 = box
        w,h = x2-x1,y2-y1
        top,bottom = y1+round(h*.08),y1+round(h*.65)
        raw = self.profile_eye.detectMultiScale(gray[top:bottom,x1:x2],
            scaleFactor=1.1,minNeighbors=3,minSize=(max(8,round(w*.1)),)*2,
            maxSize=(max(20,round(w*.50)),)*2)
        eyes = [(x1+int(x),top+int(y),x1+int(x+ew),top+int(y+eh)) for x,y,ew,eh in raw]
        return tuple(sorted(eyes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)[:1])

    def _profile_supported(self, gray, box):
        x1,y1,x2,y2 = box
        w,h = x2-x1,y2-y1
        a,b = max(0,x1-w//5),max(0,y1-h//5)
        c,d = min(gray.shape[1],x2+w//5),min(gray.shape[0],y2+h//5)
        roi = gray[b:d,a:c]
        for flipped in (False,True):
            image = cv2.flip(roi,1) if flipped else roi
            raw = self.profile_verifier.detectMultiScale(image,scaleFactor=1.1,
                minNeighbors=4,minSize=(max(20,round(w*.55)),max(20,round(h*.45))))
            for x,y,ew,eh in raw:
                if flipped:
                    x = roi.shape[1]-x-ew
                other = (a+int(x),b+int(y),a+int(x+ew),b+int(y+eh))
                intersection = max(0,min(x2,other[2])-max(x1,other[0]))*max(0,min(y2,other[3])-max(y1,other[1]))
                if intersection/max(1,min(w*h,int(ew)*int(eh))) > .55:
                    return True
        return False

    def profile_candidates(self, gray, config, region=None):
        if self.profile is None or not config.enable_profile:
            return []
        height,width = gray.shape[:2]
        a,b,c,d = region if region is not None else (0,0,width,height)
        a,b,c,d = max(0,round(a)),max(0,round(b)),min(width,round(c)),min(height,round(d))
        if c-a < 20 or d-b < 34:
            return []
        roi = gray[b:d,a:c]
        results = []
        for flipped in (False,True):
            image = cv2.flip(roi,1) if flipped else roi
            boxes,_,weights = self.profile.detectMultiScale3(image,
                scaleFactor=config.scale_factor,minNeighbors=max(4,config.min_neighbors),
                minSize=(max(20,config.min_size[0]),max(34,config.min_size[1])),
                outputRejectLevels=True)
            for (x,y,w,h),weight in zip(boxes,weights):
                if flipped:
                    x = roi.shape[1]-x-w
                box = (a+int(x),b+int(y),a+int(x+w),b+int(y+h))
                if not valid_face_box(box,gray.shape,config.min_size) or not face_texture(gray,box):
                    continue
                if float(weight) < 0:
                    continue
                eyes = self._profile_eyes(gray,box)
                if not eyes and not self._profile_supported(gray,box):
                    continue
                results.append(ProfileDetection(box,"LBP Profile L" if flipped else "LBP Profile R",eyes,float(weight)))
        # Mirrored scans can return identical boxes. Keep the strongest
        # representative rather than returning both by box membership.
        unique = {}
        for result in sorted(results,key=lambda item:item.score,reverse=True):
            unique.setdefault(result.box,result)
        return [unique[box] for box in suppress_boxes(list(unique))]

    def _eye_pair(self, gray, box):
        """Two-eye geometry is checked in the upright detection view."""
        x1,y1,x2,y2 = box
        w,h = x2-x1,y2-y1
        top,bottom = max(0,y1),min(gray.shape[0],y1+round(h*.70))
        raw = self.profile_eye.detectMultiScale(gray[top:bottom,x1:x2],
            scaleFactor=1.1,minNeighbors=3,minSize=(max(8,round(w*.08)),)*2,
            maxSize=(max(20,round(w*.45)),)*2)
        eyes = [(x1+int(x),top+int(y),x1+int(x+ew),top+int(y+eh)) for x,y,ew,eh in raw]
        pairs = []
        for i,a in enumerate(eyes):
            for b in eyes[i+1:]:
                left,right = sorted((a,b))
                lw,rw = left[2]-left[0],right[2]-right[0]
                gap = (right[0]+right[2]-left[0]-left[2])/2
                dy = abs(right[1]+right[3]-left[1]-left[3])/2
                size = (lw+rw)/2
                if min(lw,rw) >= .6*max(lw,rw) and 1.05*size < gap < 3.5*size and dy < .45*max(lw,rw):
                    pairs.append((dy,(left,right)))
        return min(pairs,key=lambda item:item[0])[1] if pairs else ()

    def _frontal_supported(self, gray, box):
        x1,y1,x2,y2 = box
        w,h = x2-x1,y2-y1
        a,b = max(0,x1-w//5),max(0,y1-h//5)
        c,d = min(gray.shape[1],x2+w//5),min(gray.shape[0],y2+h//5)
        raw,_,weights = self.frontal_verifier.detectMultiScale3(gray[b:d,a:c],
            scaleFactor=1.1,minNeighbors=4,minSize=(max(24,w//2),max(24,h//2)),outputRejectLevels=True)
        for (x,y,ew,eh),weight in zip(raw,weights):
            intersection = max(0,min(x2,a+x+ew)-max(x1,a+x))*max(0,min(y2,b+y+eh)-max(y1,b+y))
            if float(weight) >= 5 and intersection/max(1,min(w*h,int(ew)*int(eh))) > .55:
                return True
        return False

    def pose_candidates(self, gray, config, region=None, angles=None, recovery_regions=(),
                        rotation_gray=None):
        """LBP frontal + mirrored profiles at 0, +/-15, +/-30, +/-45 degrees.

        The unchanged frontal pass owns angle zero. Rotated eye recovery is
        limited to supplied head ROIs (or an already tracked face), never the
        full scene. Webcam callers may schedule a subset of angles per update.
        """
        if not config.enable_profile:
            return []
        angles = LBP_ANGLES if angles is None else tuple(dict.fromkeys(angles))
        results = self.profile_candidates(gray,config,region) if 0 in angles else []
        if not any(angle != 0 for angle in angles):
            return results
        height,width = gray.shape[:2]
        a,b,c,d = region if region is not None else (0,0,width,height)
        a,b,c,d = max(0,round(a)),max(0,round(b)),min(width,round(c)),min(height,round(d))
        if c-a < 24 or d-b < 24:
            return results
        crop = (rotation_gray if rotation_gray is not None else gray)[b:d,a:c]
        # Flat rotation borders distort global histogram equalization. Local
        # contrast normalization preserves eyes behind reflective glasses.
        if rotation_gray is not None:
            crop = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(crop)
        scale = min(1.,400/crop.shape[1],480/crop.shape[0])
        small = cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale))) if scale < 1 else crop
        # Actual per-axis factors avoid coordinate drift from resize rounding.
        sx,sy = small.shape[1]/crop.shape[1],small.shape[0]/crop.shape[0]
        minimum = (max(24,round(config.min_size[0]*sx)),max(24,round(config.min_size[1]*sy)))
        regions = (tuple((a,b,c,d)),) if region is not None else recovery_regions
        for angle in angles:
            if angle == 0:
                continue
            view,forward = rotated_view(small,angle)
            inverse = cv2.invertAffineTransform(forward)
            to_frame = inverse.copy()
            to_frame[0] /= sx
            to_frame[1] /= sy
            to_frame[:,2] += (a,b)
            proposals = []
            raw,_,weights = self.frontal.detectMultiScale3(view,scaleFactor=config.scale_factor,
                minNeighbors=max(4,config.min_neighbors),minSize=minimum,outputRejectLevels=True)
            for (x,y,w,h),weight in zip(raw,weights):
                box = tuple(map(int,(x,y,x+w,y+h)))
                if float(weight) < 0 or not face_texture(view,box):
                    continue
                pair = self._eye_pair(view,box)
                if pair or self._frontal_supported(view,box):
                    proposals.append(ProfileDetection(box,'LBP Rotated',pair,float(weight)))
            # Verification is done before undoing rotation so a tilted eye
            # remains upright to the eye/profile cascades.
            proposals.extend(self.profile_candidates(view,config))
            for head in regions:
                x1,y1,x2,y2 = head
                roi_box = ((x1-a)*sx,(y1-b)*sy,(x2-a)*sx,(y2-b)*sy)
                mapped = mapped_box(roi_box,forward,view.shape,min_coverage=.5)
                if mapped is None:
                    continue
                pair = self._eye_pair(view,mapped[0])
                if not pair:
                    continue
                left,right = pair
                gap = (right[0]+right[2]-left[0]-left[2])/2
                cx,cy = (left[0]+left[2]+right[0]+right[2])/4,(left[1]+left[3]+right[1]+right[3])/4
                box = tuple(round(v) for v in (cx-1.125*gap,cy-.936*gap,cx+1.125*gap,cy+1.664*gap))
                if valid_face_box(box,view.shape,minimum) and face_texture(view,box):
                    proposals.append(ProfileDetection(box,'LBP Rotated Eyes',pair,0.0))
            for candidate in proposals:
                # Reject artificial canvas detections in source ROI coordinates,
                # rather than letting another person's pixels validate padding.
                real = mapped_box(candidate.box,inverse,small.shape)
                mapped = mapped_box(candidate.box,to_frame,gray.shape)
                if real is None or mapped is None or not valid_face_box(mapped[0],gray.shape,config.min_size):
                    continue
                eyes = []
                for eye in candidate.eyes:
                    mapped_eye = mapped_box(eye,to_frame,gray.shape)
                    if mapped_eye is not None:
                        eyes.append(mapped_eye[0])
                results.append(ProfileDetection(mapped[0],candidate.source,tuple(eyes),
                    candidate.score,float(angle),mapped[1]))
        return suppress_poses(results)
