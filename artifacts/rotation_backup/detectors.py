"""LBP and lazily loaded Dlib HOG adapters."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from helper import load_cascade

@dataclass(frozen=True)
class DetectorConfig:
    scale_factor: float = 1.1
    min_neighbors: int = 4
    min_size: tuple[int, int] = (24, 24)
    upsample: int = 0
    hog_threshold: float = 0.15
    enable_profile: bool = True

def load_detector(method: str, cascade_path: Path) -> object:
    if method == "hog":
        from HOG.detector import ObjectDetector
        return ObjectDetector()
    if method != "lbp":
        raise ValueError(f"Unknown method: {method}")
    return LBPDetector(cascade_path)

def detect_faces(gray: np.ndarray, detector: object, method: str,
                 config: DetectorConfig, frame=None, include_profiles=True) -> list[tuple[int, int, int, int]]:
    height, width = gray.shape[:2]
    if method == "lbp":
        raw = detector.detectMultiScale(gray, scaleFactor=config.scale_factor,
            minNeighbors=config.min_neighbors, minSize=config.min_size)
        boxes = [(int(x), int(y), int(x)+int(w), int(y)+int(h)) for x,y,w,h in raw]
        if include_profiles and config.enable_profile and isinstance(detector,LBPDetector):
            boxes.extend(result.box for result in detector.profile_candidates(gray,config))
    elif method == "hog":
        # Match the supplied webcam example: Dlib receives RGB, while OpenCV
        # face/eye cascades and the rest of the pipeline continue using gray.
        hog_image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) if frame is not None else gray
        # Dlib exposes native scores without a second detection pass. Simple
        # callable adapters remain supported for alternate implementations.
        if callable(getattr(type(detector), "run", None)):
            rectangles, scores, _ = detector.run(hog_image, config.upsample,
                                                  min(0.0,config.hog_threshold))
            rectangles = [r for r, score in zip(rectangles, scores)
                          if float(score) >= config.hog_threshold]
        else:
            rectangles = detector(hog_image, config.upsample)
        boxes = [(int(r.left()), int(r.top()), int(r.right())+1, int(r.bottom())+1)
                 for r in rectangles]
    else:
        raise ValueError(f"Unknown method: {method}")
    clipped = [(max(0,min(width,x1)), max(0,min(height,y1)),
                max(0,min(width,x2)), max(0,min(height,y2))) for x1,y1,x2,y2 in boxes]
    return suppress_boxes([b for b in clipped if valid_face_box(b, gray.shape, config.min_size)])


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


@dataclass(frozen=True)
class ProfileDetection:
    box: tuple[int,int,int,int]
    source: str
    eyes: tuple[tuple[int,int,int,int], ...]
    score: float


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
        if self.profile is not None:
            data = Path(cv2.data.haarcascades)
            self.profile_eye = load_cascade(data/"haarcascade_eye_tree_eyeglasses.xml","profile eye")
            self.profile_verifier = load_cascade(data/"haarcascade_profileface.xml","Haar profile")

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
