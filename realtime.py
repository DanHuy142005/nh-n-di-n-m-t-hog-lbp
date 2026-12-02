"""Responsive camera/video display, mask recovery and visual tracking.

Preview cascades run on a worker while the UI tracks between updates, with one
replaceable pending frame. Offline exports sample analyses in media time while
preserving all output frames.
"""
from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations
from threading import Condition, Thread
import time

import cv2
import numpy as np
from detectors import (valid_face_box, face_texture, aligned_face,
                       LBP_ANGLES, detection_view, filter_face_eyes, eye_pair_in_face)

from maskdetection import (FaceResult, glasses_detection, overlap,
                           oronasal_eye_region_comparison)


def clip_box(box, shape):
    height, width = shape[:2]
    a,b,c,d = (round(float(value)) for value in box)
    return max(0,a), max(0,b), min(width,c), min(height,d)


def scale_results(results, source_shape, target_shape):
    """Map detections, eyes and pose polygons between analysis/display sizes."""
    sx,sy = target_shape[1]/source_shape[1],target_shape[0]/source_shape[0]
    def box(values):
        a,b,c,d = values
        return clip_box((a*sx,b*sy,c*sx,d*sy),target_shape)
    return [replace(r,box=box(r.box),eyes=tuple(box(e) for e in r.eyes),
        quad=tuple((x*sx,y*sy) for x,y in r.quad)) for r in results]


def face_from_eyes(pair, shape):
    left, right = sorted(pair)
    lx,ly = (left[0]+left[2])/2, (left[1]+left[3])/2
    rx,ry = (right[0]+right[2])/2, (right[1]+right[3])/2
    gap = rx-lx
    cx,cy = (lx+rx)/2, (ly+ry)/2
    return clip_box((cx-1.125*gap, cy-.936*gap,
                     cx+1.125*gap, cy+1.664*gap), shape)


def plausible_pairs(eyes):
    pairs = []
    for a,b in combinations(eyes, 2):
        left,right = sorted((a,b))
        lw,rw = left[2]-left[0], right[2]-right[0]
        gap = (right[0]+right[2]-left[0]-left[2])/2
        dy = abs(right[1]+right[3]-left[1]-left[3])/2
        size = (lw+rw)/2
        if min(lw,rw) >= .55*max(lw,rw) and 1.05*size < gap < 4.2*size and dy < .60*size:
            pairs.append((left,right))
    return sorted(pairs, key=lambda pair: abs(pair[0][1]+pair[0][3]-pair[1][1]-pair[1][3]))


def deduplicate_faces(results):
    """A weak hat/cheek box cannot become a second face beside verified eyes."""
    identified = {}
    unassigned = []
    for result in results:
        if result.track_id is None:
            unassigned.append(result)
            continue
        quality = lambda r:(not r.from_tracking and not r.source.startswith('Tracked '),bool(r.eyes),len(r.eyes))
        old = identified.get(result.track_id)
        if old is None or quality(result)>quality(old):
            identified[result.track_id] = result
    results = unassigned+list(identified.values())
    kept = []
    for result in sorted(results,key=lambda r:(bool(r.eyes),r.source!='Eyes',len(r.eyes)),reverse=True):
        a,b,c,d=result.box
        duplicate = False
        for other in kept:
            score=overlap(result.box,other.box)
            x,y,right,bottom=other.box
            same_head=(score>.2 and abs((a+c-x-right)/2)<.6*max(c-a,right-x) and
                       abs((b+d-y-bottom)/2)<.75*max(d-b,bottom-y))
            if score>.65 or (not result.eyes and other.eyes and same_head):
                duplicate=True
                break
        if not duplicate:kept.append(result)
    return kept


def live_mask_comparison(face, eyes=()):
    """Use visible upper-face skin instead of treating webcam hair as skin.

    A webcam face crop can contain much more hair or a colour cast than a still
    image. Select skin-coloured upper-face pixels before estimating its chroma.
    The still-image algorithm is preserved as the fallback.
    """
    fallback = oronasal_eye_region_comparison(face)
    if min(face.shape[:2]) < 45:
        return fallback
    image = cv2.resize(face, (160,180), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (5,5), 0)
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    if float(np.std(ycc[:,:,1:])) < 2:
        return "Unknown", None
    samples = np.concatenate((ycc[16:47,40:120].reshape(-1,3),
                               ycc[50:74,72:88].reshape(-1,3),
                               ycc[52:83,22:40].reshape(-1,3),
                               ycc[52:83,120:138].reshape(-1,3)))
    visible = samples[(samples[:,0] > 35) & (samples[:,1] > 129) &
                      (samples[:,2] < 139) & (samples[:,1]-samples[:,2] > 8)]
    if len(visible) < 100:
        return fallback
    center = np.median(visible, axis=0)
    tolerance = np.clip(2.5*np.median(np.abs(visible[:,1:]-center[1:]),axis=0), 10, 20)
    lower = ycc[100:155,35:125]
    if len(eyes) == 2:
        h,w = face.shape[:2]
        left,right = sorted(((a+c)*80/w,(b+d)*90/h) for a,b,c,d in eyes)
        gap = right[0]-left[0]
        cx,cy = (left[0]+right[0])/2,(left[1]+right[1])/2
        if 38 <= gap <= 105 and abs(left[1]-right[1]) < .22*gap:
            # Follow the nose/mouth area if a detector box shifts up or
            # down. Stay away from the eye band and from the chin/background.
            x1,x2 = max(0,round(cx-.57*gap)),min(160,round(cx+.57*gap))
            y1,y2 = max(88,round(cy+.43*gap)),min(163,round(cy+1.12*gap))
            if y2-y1 >= 24:
                lower = ycc[y1:y2,x1:x2]
    skin = np.all(np.abs(lower[:,:,1:]-center[1:]) < tolerance,axis=2)
    skin &= lower[:,:,0] > max(18,center[0]*.4)
    coverage = float(skin.mean())
    chroma_change = float(np.linalg.norm(np.median(lower[:,:,1:],axis=(0,1))-center[1:]))
    if coverage < .30 or (coverage < .50 and chroma_change > 15):
        return "Mask", coverage
    if coverage > .65:
        return "No mask", coverage
    return fallback


@dataclass
class _PoseMemory:
    result: FaceResult
    frame: np.ndarray
    updated_at: float
    verified_at: float
    histogram: np.ndarray
    tracker: object = None


class PoseRecovery:
    """Local classical tracking for a verified face temporarily outside model poses."""

    def __init__(self):
        self.memories = []
        self.next_id = 1

    @staticmethod
    def _histogram(frame, box):
        a,b,c,d = box
        w,h = c-a,d-b
        # Mouth coverings may change while the same person remains visible.
        a,b,c,d = clip_box((a+.15*w,b+.12*h,c-.15*w,b+.55*h),frame.shape)
        if c-a<4 or d-b<4:
            return None
        hsv = cv2.cvtColor(frame[b:d,a:c],cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv],[0,1],None,[16,16],[0,180,0,256])
        return cv2.normalize(histogram,None,1,0,cv2.NORM_L1)

    def _reacquire(self, frame, view, memory, analyzer):
        """Recheck only a remembered head, at original analysis resolution."""
        if not callable(getattr(type(analyzer),'alternative_faces',None)):
            return None
        a,b,c,d = memory.result.box
        w,h = c-a,d-b
        region = clip_box((a-.7*w,b-.5*h,c+.7*w,d+.6*h),view.shape)
        sx,sy = frame.shape[1]/view.shape[1],frame.shape[0]/view.shape[0]
        x,y,right,bottom = clip_box((region[0]*sx,region[1]*sy,region[2]*sx,region[3]*sy),frame.shape)
        crop = frame[y:bottom,x:right]
        if not crop.size:
            return None
        factor = min(2.,max(1.,240/crop.shape[1]))
        enlarged = cv2.resize(crop,None,fx=factor,fy=factor) if factor>1 else crop
        candidates = analyzer.alternative_faces(enlarged,allow_single=True)
        best = None
        for result in candidates:
            mapped = scale_results([result],enlarged.shape,crop.shape)[0]
            def restore(box):
                return tuple(round(v) for v in ((box[0]+x)/sx,(box[1]+y)/sy,
                                               (box[2]+x)/sx,(box[3]+y)/sy))
            box = restore(mapped.box)
            ratio = (box[2]-box[0])*(box[3]-box[1])/(w*h)
            histogram = self._histogram(view,box)
            distance = (cv2.compareHist(memory.histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)
                        if histogram is not None else 1.)
            if .5<ratio<1.8 and overlap(box,memory.result.box)>.2 and distance<.5:
                score = overlap(box,memory.result.box)-distance
                found = replace(memory.result,box=box,eyes=tuple(restore(e) for e in mapped.eyes),
                                source='Haar Alt2',quad=(),angle=0.,from_tracking=False,
                                score=mapped.score,score_source=mapped.score_source)
                if best is None or score>best[0]:
                    best = (score,found)
        return best[1] if best else None

    def process(self, frame, results, analyzer, now):
        if not self.memories and not results:
            return results
        scale = min(1.,640/frame.shape[1])
        view = cv2.resize(frame,(round(frame.shape[1]*scale),round(frame.shape[0]*scale))) if scale<1 else frame.copy()
        gray = cv2.equalizeHist(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY))
        measurements = scale_results(results,frame.shape,view.shape)
        valid_measurements = []
        for result in measurements:
            reject = False
            if not result.from_tracking and len(result.eyes)<2:
                histogram = self._histogram(view,result.box)
                for memory in self.memories:
                    if overlap(result.box,memory.result.box)>.2 and histogram is not None and (
                        cv2.compareHist(memory.histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)>.4):
                        reject=True
                        break
            if not reject:valid_measurements.append(result)
        filtered_measurements = len(valid_measurements)!=len(measurements)
        measurements = valid_measurements
        used = set()
        retained = []
        recovered = []
        changed = filtered_measurements
        rejected = set()
        for memory in self.memories:
            native = []
            a,b,c,d = memory.result.box
            for i,r in enumerate(measurements):
                if i in used or r.from_tracking or r.source.startswith('Tracked ') or not r.eyes:
                    continue
                x,y,right,bottom = r.box
                score = overlap(r.box,memory.result.box)
                near = ((score>.12 or memory.tracker is not None) and
                        abs((a+c-x-right)/2)<1.25*max(c-a,right-x) and
                        abs((b+d-y-bottom)/2)<.65*max(d-b,bottom-y))
                histogram = self._histogram(view,r.box) if near else None
                if near and histogram is not None and cv2.compareHist(
                        memory.histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)<.5:
                    native.append((score,i))
            match = max(native,default=(0,None))[1]
            if match is None:
                match = next((i for i,r in enumerate(measurements) if i not in used and
                              r.track_id==memory.result.track_id),None)
            if match is None:
                match = next((i for i,r in enumerate(measurements) if i not in used and
                              overlap(r.box,memory.result.box)>.45),None)
            measured = measurements[match] if match is not None else None
            if measured is not None:
                measured = replace(measured,track_id=memory.result.track_id)
                measurements[match] = measured
            if measured is not None and not measured.eyes:
                w,h = measured.box[2]-measured.box[0],measured.box[3]-measured.box[1]
                pw,ph = memory.result.box[2]-memory.result.box[0],memory.result.box[3]-memory.result.box[1]
                if w*h>1.8*pw*ph:
                    # A larger hat/scarf proposal is not a new face scale.
                    measurements[match] = replace(memory.result,from_tracking=True)
                    changed = True
                    measured = measurements[match]
            if measured is not None and not measured.from_tracking and not measured.source.startswith('Tracked '):
                used.add(match)
                histogram = self._histogram(view,measured.box)
                if histogram is not None:
                    retained.append(_PoseMemory(measured,view,now,now,histogram))
                continue
            if measured is not None and memory.tracker is None:
                w,h = memory.result.box[2]-memory.result.box[0],memory.result.box[3]-memory.result.box[1]
                center = (np.float32(measured.quad).mean(axis=0) if measured.quad else
                          np.array([(measured.box[0]+measured.box[2])/2,(measured.box[1]+measured.box[3])/2]))
                a,b = round(float(center[0])-w/2),round(float(center[1])-h/2)
                position = clip_box((a,b,a+w,b+h),view.shape)
                histogram = self._histogram(view,position)
                if histogram is not None and cv2.compareHist(memory.histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)<=.5:
                    used.add(match)
                    memory.result = replace(measured,box=position,quad=(),angle=0.)
                    memory.frame,memory.updated_at = view,now
                    if measured.eyes:
                        memory.verified_at = now
                    retained.append(memory)
                    continue
                # The flow/eye ROI has drifted. Recover from the last verified
                # image instead of throwing away the only useful face memory.
                rejected.add(match)
                changed = True
            if now-memory.verified_at>6.:
                continue
            box = None
            try:
                if memory.tracker is None:
                    a,b,c,d = memory.result.box
                    params = cv2.TrackerMIL_Params()
                    params.samplerInitMaxNegNum = 32
                    params.samplerTrackMaxNegNum = 32
                    params.samplerTrackMaxPosNum = 200
                    memory.tracker = cv2.TrackerMIL_create(params)
                    memory.tracker.init(memory.frame,(a,b,c-a,d-b))
                ok,(a,b,w,h) = memory.tracker.update(view)
                if ok and now-memory.verified_at<=2.5:
                    box = clip_box((a,b,a+w,b+h),view.shape)
            except cv2.error:
                memory.tracker = None
            histogram = self._histogram(view,box) if box else None
            colour_distance = (cv2.compareHist(memory.histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)
                               if histogram is not None else 1.)
            eyes = analyzer._eyes(gray,box) if box and colour_distance<=.5 and valid_face_box(box,view.shape,(20,20)) else ()
            valid = box is not None and colour_distance<=.5 and valid_face_box(box,view.shape,(20,20))
            valid &= bool(eyes) or now-memory.verified_at<=(2.5 if colour_distance<.25 else 1.25)
            local = None if valid else self._reacquire(frame,view,memory,analyzer)
            if local is not None:
                box,eyes = local.box,local.eyes
                memory.tracker = None
                memory.histogram = self._histogram(view,box)
                valid = True
            if not valid:
                # Keep identity briefly for reassociation, without drawing a
                # stale box or learning from the background.
                retained.append(memory)
                if match is not None:
                    rejected.add(match)
                    changed = True
                continue
            if eyes:
                memory.verified_at = now
            # MIL keeps its initialized size. A single verified eye can retain
            # a pitched/profile head; no scene-wide eye scan creates new faces.
            base = local if local is not None and local.score is not None else memory.result
            source = base.source.removeprefix('Tracked ')
            result = replace(base,box=box,eyes=eyes,source='Tracked '+source,
                             quad=((box[0],box[1]),(box[2],box[1]),(box[2],box[3]),(box[0],box[3])),
                             angle=0.,from_tracking=False)
            memory.result,memory.frame,memory.updated_at = result,view,now
            retained.append(memory)
            recovered.append(result)
            changed = True
            if match is not None:
                used.add(match)
                measurements[match] = result
                rejected.discard(match)
                recovered.pop()
        for i,result in enumerate(measurements):
            if i in used or i in rejected or result.from_tracking or result.source.startswith('Tracked '):
                continue
            histogram = self._histogram(view,result.box)
            if histogram is not None:
                result = replace(result,track_id=self.next_id)
                self.next_id += 1
                measurements[i] = result
                retained.append(_PoseMemory(result,view,now,now,histogram))
        self.memories = retained[:12]
        return scale_results([r for i,r in enumerate(measurements) if i not in rejected]+recovered,
                             view.shape,frame.shape) if changed else [
                                 replace(original,track_id=measured.track_id)
                                 for original,measured in zip(results,measurements)]


class LiveMaskDetector:
    """Refresh known faces from their eyes even when a mask defeats LBP/Haar."""

    def __init__(self, analyzer, clock=time.monotonic):
        self.analyzer = analyzer
        self.clock = clock
        self.previous = []
        self.last_scan = -float('inf')
        self.last_face_scan = -float('inf')
        self.history = []
        self.tracked_faces = None
        self.pose_step = 0
        self.last_fine_scan = -float('inf')
        self.video_pose_step = 0
        self.last_support_scan = None
        self.primary_only_scan = False
        self.pose_recovery = PoseRecovery()

    def set_tracks(self, results):
        """Use current visually tracked positions for the next local eye search."""
        self.tracked_faces = list(results)

    def _find_eyes(self, gray, region=None, expected_width=None, new_heads=False):
        height,width = gray.shape[:2]
        if region is None:
            return []
        # Only eye searches inside a head ROI are permitted.
        x1,y1,x2,y2 = clip_box(region,gray.shape)
        # A cropped eye band is wider than a complete head; the face aspect
        # ratio gate must not reject the search region of a verified track.
        if x2-x1 < 24 or y2-y1 < 12 or not face_texture(gray,(x1,y1,x2,y2)):
            return []
        roi = gray[y1:y2,x1:x2]
        minimum = max(10, round(expected_width*.08)) if expected_width else max(12,round(width*.02))
        maximum = max(minimum+1,round(expected_width*.30)) if expected_width else max(30,round(width*.19))
        video = bool(getattr(getattr(self.analyzer,'config',None),'video_mode',False))
        factor = 1.
        if video:
            if new_heads:
                roi = roi[:max(8,round(roi.shape[0]*.7))]
            factor = min(2.,640/roi.shape[1],1000/roi.shape[0])
            if factor > 1:
                roi = cv2.resize(roi,(round(roi.shape[1]*factor),round(roi.shape[0]*factor)),interpolation=cv2.INTER_CUBIC)
            else:
                factor = 1.
            minimum = round(max(6,(expected_width or 100)*.025)*factor)
            maximum = round(max(20,min(60,(expected_width or 100)*.3))*factor)
        eyes = []
        for cascade,neighbors in ((self.analyzer.eye,3), (self.analyzer.plain_eye,3)):
            raw = cascade.detectMultiScale(roi,scaleFactor=1.12,minNeighbors=neighbors,
                minSize=(minimum,minimum),maxSize=(maximum,maximum))
            for x,y,w,h in sorted(raw,key=lambda b:int(b[2])*int(b[3]),reverse=True):
                box = (x1+round(x/factor),y1+round(y/factor),
                       x1+round((x+w)/factor),y1+round((y+h)/factor))
                if not any(overlap(box,other) > .4 for other in eyes):
                    eyes.append(box)
            if plausible_pairs(eyes):
                break
        return plausible_pairs(eyes)

    def _result(self, frame, box, eyes, source, angle=0.0, quad=(), *, score=None, score_source=None):
        eyes = filter_face_eyes(eyes,box,quad)
        if source.startswith("LBP Profile"):
            return FaceResult(box,tuple(eyes),"Unknown","Unknown",source,None,angle,quad,
                              score=score,score_source=score_source)
        x1,y1,x2,y2 = box
        face = frame[y1:y2,x1:x2]
        local = tuple((a-x1,b-y1,c-x1,d-y1) for a,b,c,d in eyes)
        if quad:
            face,local = aligned_face(frame,quad,eyes)
        state,ratio = live_mask_comparison(face,local)
        return FaceResult(box,tuple(eyes),state,glasses_detection(face,local),source,ratio,angle,quad,
                          score=score,score_source=score_source)

    def _video_scan(self, frame, gray, results, pose_angles, now):
        period = self.analyzer.config.redetect_interval
        fine = now-self.last_fine_scan >= period
        if fine:
            self.last_fine_scan = now
        self.last_face_scan = now
        width = self.analyzer.config.video_detect_width if fine else 640
        scale = min(1.,width/frame.shape[1]) if width else 1.
        small = cv2.resize(frame,(round(frame.shape[1]*scale),round(frame.shape[0]*scale))) if scale < 1 else frame
        support = self.last_support_scan is None or now-self.last_support_scan >= max(1.8,period*3)
        # A support scan already includes the primary detector. Avoid running
        # the same multiscale HOG/LBP pass twice on this frame.
        # Classification happens on the detailed frame after scaling the boxes.
        found = [] if support else self.analyzer.detect(small,pose_angles=(0,),small_faces=fine,
                                                       recover_eyes=False,primary_only=True,classify_attributes=False)
        support = support or not found
        # Recheck bounded eye regions at every fine scan so a newly arrived
        # masked face need not wait for the slower full support pass.
        self.primary_only_scan = not (support or fine)
        angles = (0,)
        if support and self.analyzer.method == 'lbp' and self.analyzer.config.enable_profile and self.last_support_scan is not None:
            # A slow fine scan must not starve the existing roll/profile passes.
            # Advance on actual global scans, not on unrelated ROI updates.
            angles = ((0,15,-15),(0,30,-30),(0,45,-45))[self.video_pose_step % 3]
            self.video_pose_step += 1
        if support:
            self.last_support_scan = now
            found = self.analyzer.detect(small,pose_angles=angles,small_faces=fine,recover_eyes=False,
                                         classify_attributes=False)
        missing = len(found)<len(self.pose_recovery.memories)
        if callable(getattr(type(self.analyzer),'alternative_faces',None)) and not support and (fine or missing):
            # A cheap independent support pass must not wait for the slower
            # global roll schedule when an already known person turns away.
            alternatives = self.analyzer.alternative_faces(small)
            for alternative in alternatives:
                if not any(overlap(alternative.box,r.box)>.65 for r in found):
                    found.append(alternative)
        completed = self.clock()
        if support:
            self.last_support_scan = completed
        self.last_face_scan = completed
        if fine:
            self.last_fine_scan = completed
        for result in scale_results(found,small.shape,frame.shape):
            index = next((i for i,r in enumerate(results) if overlap(result.box,r.box)>.4),None)
            detected = self._result(frame,result.box,result.eyes,result.source,result.angle,result.quad,
                                    score=result.score,score_source=result.score_source)
            if index is None:
                results.append(detected)
            elif not result.from_tracking:
                results[index] = detected
        return results

    def detect(self, frame):
        video = bool(getattr(getattr(self.analyzer,'config',None),'video_mode',False))
        gray = (detection_view(frame,self.analyzer.method)[1] if video else
                cv2.equalizeHist(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)))
        height,width = gray.shape[:2]
        results = []
        # Remember the successful orientation locally (facetrack's lastface
        # idea). Spread scene acquisition over three updates to bound latency.
        pose_angles = ((0,15,-15),(0,30,-30),(0,45,-45))[self.pose_step % 3]
        self.pose_step += 1
        lbp_poses = (getattr(self.analyzer,'method',None) == 'lbp' and
                     self.analyzer.config.enable_profile)
        # A local eye search keeps the same person detectable while putting a
        # mask on, without running all frontal-face cascades on every frame.
        known_faces = self.previous if self.tracked_faces is None else self.tracked_faces
        for known_index,previous in enumerate(known_faces):
            x1,y1,x2,y2 = previous.box
            w,h = x2-x1,y2-y1
            region = (x1-w*.12,y1-h*.08,x2+w*.12,y1+h*.62)
            if lbp_poses and (previous.source.startswith(("LBP Profile","LBP Rotated")) or
                              (video and abs(previous.angle)>8)):
                # A side view may have only one visible eye. Refresh it with
                # the profile cascade instead of forcing a frontal eye pair.
                region = (x1-w*.3,y1-h*.2,x2+w*.3,y2+h*.2)
                preferred = min(LBP_ANGLES,key=lambda value:abs(value-previous.angle))
                found = self.analyzer.profile_faces(frame,gray,region,angles=(preferred,))
                if not found:
                    found = self.analyzer.profile_faces(frame,gray,region,angles=pose_angles)
                results.extend(found)
                continue
            pairs = [pair for pair in self._find_eyes(gray,region,w)
                     if eye_pair_in_face(pair,previous.box)]
            if not pairs:
                if lbp_poses and (not video or known_index == self.pose_step % max(1,len(known_faces))):
                    region = (x1-w*.3,y1-h*.3,x2+w*.3,y2+h*.3)
                    results.extend(self.analyzer.profile_faces(frame,gray,region,angles=pose_angles))
                continue
            pair = min(pairs,key=lambda eyes: sum(abs(a-b) for a,b in zip(
                face_from_eyes(eyes,gray.shape),previous.box)))
            box = face_from_eyes(pair,gray.shape)
            if overlap(box,previous.box) > .25:
                # Eye positions update attributes; flow/native detections own
                # head size, so every refresh cannot shrink or inflate it.
                results.append(replace(self._result(frame,previous.box,pair,previous.source,
                                                   previous.angle,previous.quad,score=previous.score,
                                                   score_source=previous.score_source),from_tracking=True,
                                       track_id=previous.track_id))

        now = self.clock()
        interval = (.40 if results else .16) if video else (.35 if results else .20)
        if now-self.last_scan >= interval:
            self.last_scan = now
            if video and (not results or now-self.last_face_scan >= self.analyzer.config.redetect_interval or len(results)<len(known_faces)):
                # Native multiscale detection first: don't scan enlarged skin
                # components for eyes when these faces are already supported.
                results = self._video_scan(frame,gray,results,pose_angles,now)
            if not video and (not results or now-self.last_face_scan >= .85 or len(results)<len(known_faces)):
                self.last_face_scan = now
                # Keep native face geometry. Downsizing to 400px and replacing
                # it with eye-gap estimates lost glasses and the second person.
                detected_faces = (self.analyzer.detect(frame,pose_angles=pose_angles) if lbp_poses
                                  else self.analyzer.detect(frame))
                if not detected_faces and not results and self.analyzer.method == 'lbp':
                    # CLAHE lifts the face locally when a bright background
                    # dominates the normal webcam histogram. Use one small
                    # view, and leave the original image for display/tracking.
                    if max(width, height) > 320:
                        ratio = 320 / max(width, height)
                        shadow_view = cv2.resize(frame, (max(1, round(width * ratio)),
                                                         max(1, round(height * ratio))),
                                                 interpolation=cv2.INTER_AREA)
                    else:
                        shadow_view = frame
                    recovered = self.analyzer.low_light_faces(shadow_view)
                    detected_faces = scale_results(recovered, shadow_view.shape, frame.shape)
                if not detected_faces and width > 400:
                    # Cascade pyramids can miss a face at one sampling scale.
                    # Retain the old 400px view as a bounded miss-only fallback.
                    small = cv2.resize(frame,(400,round(height*400/width)))
                    fallback = self.analyzer.detect(small,pose_angles=(0,))
                    detected_faces = scale_results(fallback,small.shape,frame.shape)
                if self.analyzer.method == 'hog' and not any(r.source == 'HOG' for r in detected_faces):
                    detected_faces.extend(self.analyzer.enhanced_hog_faces(frame))
                if self.analyzer.method == 'hog' and not detected_faces:
                    preferred = tuple(dict.fromkeys(r.angle for r in known_faces
                                      if r.source == 'HOG Rotated' and r.angle))
                    detected_faces = self.analyzer.rotated_hog_faces(frame,preferred or pose_angles)
                for result in detected_faces:
                    match = next((i for i,r in enumerate(results) if overlap(result.box,r.box) > .4),None)
                    if match is None:
                        results.append(self._result(frame,result.box,result.eyes,result.source,result.angle,result.quad))
                    elif result.source != 'Eyes':
                        results[match] = self._result(frame,result.box,result.eyes,result.source,result.angle,result.quad)
            # Mask recovery remains bounded to head proposals, including a
            # person who starts with a mask already on.
            regions = (self.analyzer.face_regions(frame,gray) if self.analyzer is not None and
                       not (video and self.primary_only_scan) else [])
            regions = [region for region in regions if
                       not any(overlap(region,r.box)>.7 for r in results)]
            for pair in [pair for region in regions
                         for pair in self._find_eyes(gray,region,region[2]-region[0],new_heads=video)]:
                box = face_from_eyes(pair,gray.shape)
                if video and not self.analyzer._video_pair_support(gray,box,pair):
                    continue
                matching = next((i for i,r in enumerate(results) if overlap(box,r.box) > .4),None)
                if matching is None:
                    if not video and not self.analyzer._video_pair_support(gray,box,pair):
                        continue
                    results.append(self._result(frame,box,pair,"Eyes"))
        results = self.pose_recovery.process(frame,deduplicate_faces(results),self.analyzer,now)
        # A newly acquired box must have a genuine two-eye arrangement or
        # trusted frontal-face support. Reject invalid and duplicate proposals.
        filtered = []
        for result in results:
            if not valid_face_box(result.box,gray.shape,(20,20) if video else (24,24)) or not face_texture(gray,result.box):
                continue
            if result.source == "Eyes" and len(result.eyes) != 2:
                continue
            filtered.append(result)
        results = deduplicate_faces(filtered)
        stable = []
        histories = []
        for result in results:
            match = next((history for box,track_id,history in self.history
                          if (result.track_id is not None and result.track_id==track_id)
                          or (result.track_id is None and overlap(box,result.box) > .4)),{})
            history = {}
            for field, hold in (("mask",.45),("glasses",.85)):
                value = getattr(result,field)
                previous,valid_at = match.get(field,((),now))
                samples = deque(previous if now-valid_at <= hold else (),maxlen=3)
                if value != "Unknown":
                    samples.append(value)
                    valid_at = now
                if samples:
                    value = max(samples,key=lambda item:(samples.count(item),item==value))
                    result = replace(result,**{field:value})
                history[field] = (samples,valid_at)
            stable.append(result)
            histories.append((result.box,result.track_id,history))
        self.history = histories
        self.previous = stable
        return stable


@dataclass
class _FaceTrack:
    result: FaceResult
    points: object
    template: np.ndarray
    visible_at: float
    seeded_at: float
    velocity: tuple = (0.,0.)
    anchor_area: float = 0.0
    identity_template: object = None
    identity_at: float = 0.0


class FlowTracker:
    """Keep a face while its upper-face appearance is verified in current frames.

    A cascade miss does not expire a visibly present face. Expiry is measured
    from the last successful image check, with a separate limit on frame gaps.
    Templates cover the upper face, so covering the mouth does not erase them.
    """

    def __init__(self, max_age=.65, preserve_rotation=False, guard_drift=False):
        self.max_age = max_age
        self.preserve_rotation = preserve_rotation
        self.guard_drift = guard_drift
        self.gray = None
        self.tracks = []
        self.timestamp = 0.0

    @staticmethod
    def _upper_box(box, shape):
        x1,y1,x2,y2 = box
        w,h = x2-x1,y2-y1
        return clip_box((x1+.12*w,y1+.10*h,x2-.12*w,y1+.56*h),shape)

    @classmethod
    def _patch(cls, gray, box):
        a,b,c,d = cls._upper_box(box,gray.shape)
        crop = gray[b:d,a:c]
        if crop.size == 0 or min(crop.shape) < 4:
            return None
        patch = cv2.GaussianBlur(cv2.resize(crop,(96,64)),(3,3),0)
        if patch.std() < 12:
            patch = cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(patch)
        return patch

    @classmethod
    def _features(cls, gray, box, quad=()):
        a,b,c,d = box
        points = np.float32(quad or ((a,b),(c,b),(c,d),(a,d)))
        u,v = points[1]-points[0],points[3]-points[0]
        # Keep points on the face, including nose/cheeks when eyes disappear.
        # A rotated enclosing rectangle also contains background and clothes.
        polygon = np.float32([points[0]+x*u+y*v for x,y in
                             ((.2,.15),(.8,.15),(.85,.65),(.65,.82),(.35,.82),(.15,.65))])
        polygon = np.rint(polygon).astype(np.int32)
        x,y,w,h = cv2.boundingRect(polygon)
        # Leave the gradient, 3x3 corner-response and local-maximum filters
        # their full neighbourhood around every eligible point.
        left,top = max(0,x-4),max(0,y-4)
        right,bottom = min(gray.shape[1],x+w+4),min(gray.shape[0],y+h+4)
        if right <= left or bottom <= top:
            return None
        roi = gray[top:bottom,left:right]
        mask = np.zeros(roi.shape,np.uint8)
        cv2.fillConvexPoly(mask,polygon-(left,top),255)
        corners = cv2.goodFeaturesToTrack(roi,50,.01,4,mask=mask)
        if corners is not None:
            corners += np.float32((left,top))
        return corners

    @staticmethod
    def _identity_patch(gray, result):
        """Fixed upper-face reference, normalized for the actual head rotation."""
        a,b,c,d = result.box
        points = np.float32(result.quad or ((a,b),(c,b),(c,d),(a,d)))
        u,v = points[1]-points[0],points[3]-points[0]
        region = np.float32([points[0]+x*u+y*v for x,y in
                            ((.12,.10),(.88,.10),(.88,.56),(.12,.56))])
        matrix = cv2.getPerspectiveTransform(region,np.float32([[0,0],[95,0],[95,63],[0,63]]))
        patch = cv2.warpPerspective(gray,matrix,(96,64),borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(patch,(3,3),0)

    @classmethod
    def _identity_score(cls, gray, result, template):
        if template is None or template.std() < 2:
            return 0.0
        patch = cls._identity_patch(gray,result)
        if patch.std() < 2:
            return 0.0
        score = float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0])
        if score>=.75:
            return score
        # Glasses/reflections and pitch can change one part of a real face.
        # Require agreement in two substantial quadrants, rather than letting
        # a single bright lens erase the whole upper-face match.
        parts = []
        for y in (0,32):
            for x in (0,48):
                a,b = patch[y:y+32,x:x+48],template[y:y+32,x:x+48]
                if a.std() >= 5 and b.std() >= 5:
                    parts.append(float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]))
        parts.sort(reverse=True)
        if len(parts)>=2 and parts[1]>=.55:
            score = max(score,.9*(parts[0]+parts[1])/2)
        return score

    def _seed(self, gray, result, now):
        if self.preserve_rotation and not result.quad:
            a,b,c,d = result.box
            result = replace(result,quad=((a,b),(c,b),(c,d),(a,d)))
        template = self._patch(gray,result.box)
        if template is None or template.std() < 2:
            return None
        area = (abs(cv2.contourArea(np.float32(result.quad))) if result.quad else
                (result.box[2]-result.box[0])*(result.box[3]-result.box[1]))
        identity = self._identity_patch(gray,result)
        return _FaceTrack(result,self._features(gray,result.box,result.quad),template,now,now,
                          anchor_area=area,identity_template=identity,identity_at=now)

    def reset(self, frame, results, timestamp):
        self.gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        self.timestamp = timestamp
        self.tracks = []
        for result in results:
            track = self._seed(self.gray,result,timestamp)
            if track is not None:
                self.tracks.append(track)

    @staticmethod
    def _move(result, matrix, shape):
        quad = ()
        if result.quad:
            points = np.float32(result.quad) @ matrix[:,:2].T + matrix[:,2]
            quad = tuple(tuple(float(v) for v in point) for point in points)
        def transform(box):
            a,b,c,d = box
            corners = np.float32([[a,b],[c,b],[c,d],[a,d]])
            mapped = corners @ matrix[:,:2].T + matrix[:,2]
            return clip_box((*mapped.min(axis=0),*mapped.max(axis=0)),shape)
        if quad:
            # Transform the original face polygon, not its enclosing box again:
            # repeated small rotations otherwise inflate the rectangle forever.
            points = np.float32(quad)
            box = clip_box((*points.min(axis=0),*points.max(axis=0)),shape)
        else:
            box = transform(result.box)
        angle = result.angle
        if quad:
            angle += float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
        return replace(result,box=box,quad=quad,angle=angle,
                       eyes=tuple(transform(eye) for eye in result.eyes))

    def _flow(self, track, gray):
        points = track.points
        if points is None or len(points) < 4:
            return None,None
        cached = getattr(self,'_flow_cache',{}).get(id(track))
        if cached is not None:
            forward,status,backward,back_status = cached
        else:
            fast = np.linalg.norm(track.velocity) > 5
            window,levels = ((31,31),3) if fast else ((21,21),2)
            forward,status,_ = cv2.calcOpticalFlowPyrLK(self.gray,gray,points,None,
                                                      winSize=window,maxLevel=levels)
            if forward is None:
                return None,None
            backward,back_status,_ = cv2.calcOpticalFlowPyrLK(gray,self.gray,forward,None,
                                                          winSize=window,maxLevel=levels)
        if forward is None:
            return None,None
        if backward is None:
            return None,None
        valid = ((status.ravel() != 0) & (back_status.ravel() != 0) &
                 (np.linalg.norm(points-backward,axis=2).ravel() < 1.5))
        if valid.sum() < max(4,len(points)*.35):
            return None,None
        old,new = points[valid].reshape(-1,2),forward[valid].reshape(-1,2)
        delta = np.median(new-old,axis=0)
        face_w,face_h = track.result.box[2]-track.result.box[0],track.result.box[3]-track.result.box[1]
        if np.linalg.norm(delta) > max(16,max(face_w,face_h)*.8):
            return None,None
        matrix = np.float32([[1,0,delta[0]],[0,1,delta[1]]])
        if len(new) >= 8:
            affine,inliers = cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,
                                                        ransacReprojThreshold=2)
            if affine is not None and inliers.mean() >= .6:
                scale = np.linalg.norm(affine[0,:2])
                if .85 < scale < 1.18:
                    # Pitch/yaw changes the spacing of facial features. It must
                    # not compound into a large zoom between real detections.
                    current_area = (abs(cv2.contourArea(np.float32(track.result.quad))) if track.result.quad else
                                    face_w*face_h)
                    low,high = .99,1.01
                    if track.anchor_area and current_area > 0:
                        low = max(low,np.sqrt(.85*track.anchor_area/current_area))
                        high = min(high,np.sqrt(1.15*track.anchor_area/current_area))
                    target_scale = float(np.clip(scale,min(low,high),max(low,high)))
                    rotation = affine[:,:2]/scale
                    affine[:,:2] = rotation*target_scale
                    affine[:,2] = np.median(new-old @ affine[:,:2].T,axis=0)
                    matrix = affine
        result = self._move(track.result,matrix,gray.shape)
        area = (abs(cv2.contourArea(np.float32(result.quad))) if result.quad else
                (result.box[2]-result.box[0])*(result.box[3]-result.box[1]))
        if track.anchor_area and not .55 <= area/track.anchor_area <= 1.8:
            return None,None
        return result,forward[valid]

    def _score(self, gray, result, template, identity_template=None):
        patch = self._patch(gray,result.box)
        if patch is None or patch.std() < 1.5:
            return 0.0
        score = float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0])
        if identity_template is not None and score<.75:
            score = max(score,self._identity_score(gray,result,identity_template))
        return score

    def _locate(self, gray, track):
        """Recover locally from a blink, a dropped feature set or slight blur."""
        a,b,c,d = self._upper_box(track.result.box,gray.shape)
        w,h = c-a,d-b
        if min(w,h) < 4:
            return None
        vx,vy = track.velocity
        mx = min(max(w*.65,abs(vx)*2+16),max(12,w*1.5))
        my = min(max(h*.75,abs(vy)*2+16),max(12,h*1.5))
        x1,y1,x2,y2 = clip_box((a+vx-mx,b+vy-my,c+vx+mx,d+vy+my),gray.shape)
        search = gray[y1:y2,x1:x2]
        sx,sy = 96/w,64/h
        down = min(1.,320/(search.shape[1]*sx),240/(search.shape[0]*sy))
        sx,sy = sx*down,sy*down
        template = cv2.resize(track.template,(max(8,round(96*down)),max(8,round(64*down))))
        search = cv2.resize(search,(max(template.shape[1],round(search.shape[1]*sx)),
                                    max(template.shape[0],round(search.shape[0]*sy))))
        search = cv2.GaussianBlur(search,(3,3),0)
        if search.std() < 12:
            search = cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(search)
        scores = cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,position = cv2.minMaxLoc(scores)
        if score < .64:
            return None
        dx,dy = x1+position[0]/sx-a,y1+position[1]/sy-b
        return self._move(track.result,np.float32([[1,0,dx],[0,1,dy]]),gray.shape)

    def update(self, frame, now):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        if self.gray is None or self.gray.shape != gray.shape or now-self.timestamp > self.max_age:
            self.tracks = []
            self.gray = gray
            self.timestamp = now
            return []
        # Build the LK pyramids once for a group, rather than twice per face.
        self._flow_cache = {}
        eligible = [track for track in self.tracks if track.points is not None and len(track.points) >= 4]
        if len(eligible) > 1:
            points = np.concatenate([track.points for track in eligible])
            fast = any(np.linalg.norm(track.velocity)>5 for track in eligible)
            window,levels = ((31,31),3) if fast else ((21,21),2)
            forward,status,_ = cv2.calcOpticalFlowPyrLK(self.gray,gray,points,None,winSize=window,maxLevel=levels)
            if forward is not None:
                backward,back_status,_ = cv2.calcOpticalFlowPyrLK(gray,self.gray,forward,None,winSize=window,maxLevel=levels)
                if backward is not None:
                    offset = 0
                    for track in eligible:
                        end = offset+len(track.points)
                        self._flow_cache[id(track)] = (forward[offset:end],status[offset:end],
                                                       backward[offset:end],back_status[offset:end])
                        offset = end
        retained = []
        for track in self.tracks:
            candidate,points = self._flow(track,gray)
            score = self._score(gray,candidate or track.result,track.template,track.identity_template)
            # A nod changes the face relative to the frontal reference. Verify
            # gradual change against the preceding frame as well, but only
            # while the same forward/backward-checked features remain alive.
            continuity = False
            if score<.52 and candidate is not None and points is not None and len(points)>=12 and now-track.identity_at<=1.25:
                previous = self._identity_patch(self.gray,track.result)
                continuity = self._identity_score(gray,candidate,previous)>=.6
            if candidate is None or (score < .52 and not continuity):
                recovered = self._locate(gray,track)
                if recovered is not None and self._identity_score(gray,recovered,track.identity_template)>=.45:
                    candidate,points = recovered,None
                    score = self._score(gray,candidate,track.template,track.identity_template)
            if candidate is not None and (score >= .52 or continuity):
                identity_score = self._identity_score(gray,candidate,track.identity_template)
                if identity_score >= .5:
                    track.identity_at = now
                elif self.guard_drift and now-track.identity_at > 1.25:
                    # An adaptive template must not turn a face into a shirt.
                    continue
                if points is not None and len(points)>=8 and score>=.75 and identity_score>=.5:
                    patch=self._patch(gray,candidate.box)
                    if patch is not None:
                        track.template=cv2.addWeighted(track.template,.8,patch,.2,0)
                old = track.result.box
                new = candidate.box
                track.velocity = ((new[0]+new[2]-old[0]-old[2])/2,
                                  (new[1]+new[3]-old[1]-old[3])/2)
                track.result = candidate
                track.visible_at = now
                track.points = points
                # Replenish features rather than letting every track gradually
                # lose all its points between intermittent eye detections.
                if identity_score >= .45 and (points is None or len(points) < 18 or now-track.seeded_at > .35):
                    track.points = self._features(gray,candidate.box,candidate.quad)
                    track.seeded_at = now
            elif score < .12 or now-track.visible_at > .22:
                continue
            else:
                track.points = self._features(gray,track.result.box,track.result.quad)
            x1,y1,x2,y2 = track.result.box
            if x2-x1 >= 12 and y2-y1 >= 12:
                retained.append(track)
        self.gray = gray
        self.timestamp = now
        self.tracks = retained
        return [track.result for track in retained]

    @staticmethod
    def _smooth(old, new, shape):
        if old.quad and new.quad and (old.source.startswith('LBP') or new.source.startswith('LBP')):
            # Smooth the head's own dimensions/angle, not its enclosing box.
            # Enclosing widths change with roll even when the head size does not.
            before,after = np.float32(old.quad),np.float32(new.quad)
            old_edge,new_edge = before[1]-before[0],after[1]-after[0]
            old_angle,new_angle = np.arctan2(old_edge[1],old_edge[0]),np.arctan2(new_edge[1],new_edge[0])
            delta = (new_angle-old_angle+np.pi) % (2*np.pi)-np.pi
            angle = old_angle+.28*delta
            old_size = np.array([np.linalg.norm(old_edge),np.linalg.norm(before[3]-before[0])])
            new_size = np.array([np.linalg.norm(new_edge),np.linalg.norm(after[3]-after[0])])
            size = old_size+.28*(new_size-old_size)
            center = before.mean(axis=0)+.28*(after.mean(axis=0)-before.mean(axis=0))
            axes = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            points = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*size @ axes+center
            box = clip_box((*np.floor(points.min(axis=0)),*np.ceil(points.max(axis=0))),shape)
            return replace(new,box=box,quad=tuple(map(tuple,points)),angle=float(np.degrees(angle)))
        old_box,new_box = np.array(old.box,float),np.array(new.box,float)
        # Detector coordinates wobble even with a stationary face. Motion is
        # already followed by optical flow; use detections as gentle corrections.
        box = np.where(np.abs(new_box-old_box) <= 2,old_box,
                       old_box+.28*(new_box-old_box))
        quad = new.quad
        if quad:
            # Keep the polygon consistent with the smoothed enclosing box.
            points = np.float32(quad)
            points = (points-new_box[:2])*(box[2:]-box[:2])/np.maximum(1,new_box[2:]-new_box[:2])+box[:2]
            quad = tuple(tuple(float(v) for v in point) for point in points)
        return replace(new,box=clip_box(box,shape),quad=quad)

    def correct(self, reference, results, timestamp, frame, now):
        """Merge delayed detections into current tracks instead of erasing them."""
        # Slow small-face scans can exceed 1.5s. Accept a delayed measurement
        # only if its face appearance still verifies in the current image.
        measurements = FlowTracker(max_age=2.5,preserve_rotation=self.preserve_rotation,
                                   guard_drift=self.guard_drift)
        measurements.reset(reference,results,timestamp)
        projected = measurements.update(frame,now)
        used = set()
        for result in projected:
            matches = [((1.1 if result.track_id is not None and result.track_id==track.result.track_id else
                         overlap(result.box,track.result.box)),i)
                       for i,track in enumerate(self.tracks) if i not in used]
            score,index = max(matches,default=(0,None))
            if score > .45:
                original_track = self.tracks[index]
                old = original_track.result
                old_area = (old.box[2]-old.box[0])*(old.box[3]-old.box[1])
                area = (result.box[2]-result.box[0])*(result.box[3]-result.box[1])
                # Ignore a partial-face proposal nested inside a healthy track.
                if (area > 1.8*old_area and not result.eyes and
                        (old.source != 'Eyes' or old.eyes)):
                    continue
                if not .55 < area/max(1,old_area) < 1.8:
                    # A native face can repair an eye/nose-sized or oversized
                    # stale track. Eye-only measurements cannot change its size.
                    reliable = (score>1 and not result.from_tracking) or result.source.startswith('HOG') or (result.source in ('LBP','Haar') and
                        len(filter_face_eyes(result.eyes,result.box,result.quad)) == 2)
                    if not reliable:
                        continue
                else:
                    reacquired = (score>1 and overlap(old.box,result.box)<.45) or (self.guard_drift and not result.from_tracking and
                        self._identity_score(self.gray,old,original_track.identity_template) < .5 and
                        self._identity_score(self.gray,result,original_track.identity_template) >= .6)
                    if not reacquired:
                        result = self._smooth(old,result,frame.shape)
                seeded = self._seed(self.gray,result,now)
                if seeded is not None:
                    if self.guard_drift and result.from_tracking:
                        # An eye refresh from the same ROI is not a new model
                        # confirmation; it cannot replace the fixed reference.
                        seeded.identity_template = original_track.identity_template
                        seeded.identity_at = original_track.identity_at
                        identity = self._identity_score(self.gray,result,seeded.identity_template)
                        if identity >= .5:
                            seeded.identity_at = now
                        elif now-seeded.identity_at > 1.25:
                            continue
                    self.tracks[index] = seeded
                    used.add(index)
            else:
                if self.guard_drift and result.from_tracking:
                    # A delayed eye refresh must not resurrect a removed track.
                    continue
                seeded = self._seed(self.gray,result,now)
                if seeded is not None:
                    self.tracks.append(seeded)
                    used.add(len(self.tracks)-1)
        if self.guard_drift and used:
            # Reacquisition may create a new track above a stale body box. Drop
            # only unmatched boxes whose original face now matches a confirmed
            # neighbour better than their current (drifted) image patch.
            confirmed = [self.tracks[i].result for i in used if not self.tracks[i].result.from_tracking]
            retained = []
            for i,track in enumerate(self.tracks):
                stale_duplicate = False
                if i not in used and self._identity_score(self.gray,track.result,track.identity_template) < .5:
                    a,b,c,d = track.result.box
                    w,h = c-a,d-b
                    for face in confirmed:
                        x,y,right,bottom = face.box
                        fw,fh = right-x,bottom-y
                        near = (overlap(track.result.box,face.box) > .12 and
                                abs((a+c-x-right)/2) < .55*max(w,fw) and
                                abs((b+d-y-bottom)/2) < .95*max(h,fh) and
                                .4 < w*h/max(1,fw*fh) < 2.5)
                        if near and self._identity_score(self.gray,face,track.identity_template) >= .6:
                            stale_duplicate = True
                            break
                if not stale_duplicate:
                    retained.append(track)
            self.tracks = retained
        visible = {id(r) for r in deduplicate_faces([t.result for t in self.tracks])}
        self.tracks = [t for t in self.tracks if id(t.result) in visible]
        return [track.result for track in self.tracks]


class FaceOnlyAnalyzer:
    """The selected native face detector, without mask/glasses recovery."""

    def __init__(self, method, config):
        from detectors import load_detector
        from helper import ROOT
        self.method,self.config = method,config
        self.face = load_detector(method,ROOT/'models/lbpcascade_frontalface.xml')

    def detect(self, frame):
        from detectors import detect_faces, suppress_boxes
        if self.config.video_mode:
            frame,gray = detection_view(frame,self.method)
            config = replace(self.config,upsample=max(1,self.config.upsample) if self.method == 'hog' else self.config.upsample)
        else:
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            config = self.config
        if self.method == 'lbp' and not self.config.video_mode:
            gray = cv2.equalizeHist(gray)
        results = [FaceResult(box,(),'Unknown','Unknown',self.method.upper())
                   for box in detect_faces(gray,self.face,self.method,config,frame=frame,include_profiles=False)]
        if self.method == 'lbp' and config.enable_profile:
            poses = self.face.pose_candidates(gray,config,rotation_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            results.extend(FaceResult(p.box,(),'Unknown','Unknown',p.source,None,p.angle,p.quad) for p in poses)
            kept = suppress_boxes([r.box for r in results])
            results = [r for r in results if r.box in kept]
        return results


class VideoDetector:
    """Sample offline analysis in media time while tracking every output frame.

    Preview uses WebcamDetector instead. This path ensures exports/headless runs
    do not outrun an asynchronous worker or silently omit their first faces.
    """

    def __init__(self, analyzer_factory, method, faces_only=False, interval=.15):
        self.analyzer_factory,self.faces_only = analyzer_factory,faces_only
        self.detector = None
        self.timestamp = 0.
        self.interval,self.last_analysis = interval,-float('inf')
        self.tracker = FlowTracker(preserve_rotation=True)
        self.analyses,self.analysis_seconds = 0,0.
        self.analysis_samples = deque(maxlen=20)

    def process(self, frame, timestamp, detection_frame=None):
        self.timestamp = timestamp
        if self.detector is None:
            analyzer = self.analyzer_factory()
            self.detector = analyzer if self.faces_only else LiveMaskDetector(analyzer,clock=lambda:self.timestamp)
        visible = self.tracker.update(frame,timestamp)
        if timestamp-self.last_analysis >= self.interval:
            set_tracks = getattr(self.detector,'set_tracks',None)
            analysis_frame = (detection_frame() if callable(detection_frame) else
                              frame if detection_frame is None else detection_frame)
            if set_tracks is not None:
                set_tracks(scale_results(visible,frame.shape,analysis_frame.shape))
            start = time.perf_counter()
            results = self.detector.detect(analysis_frame)
            if detection_frame is not None:
                results = scale_results(results,analysis_frame.shape,frame.shape)
            duration = time.perf_counter()-start
            self.analyses += 1
            self.analysis_seconds += duration
            self.analysis_samples.append(duration)
            self.last_analysis = timestamp
            visible = self.tracker.correct(frame,results,timestamp,frame,timestamp)
        return visible

    def reset_scene(self):
        self.tracker = FlowTracker(preserve_rotation=True)
        self.last_analysis = -float('inf')
        if self.detector is not None and not self.faces_only:
            self.detector = LiveMaskDetector(self.detector.analyzer, clock=lambda: self.timestamp)

    def stats(self):
        return {'analysis_ms': (sum(self.analysis_samples)/len(self.analysis_samples)*1000
                                if self.analysis_samples else None),
                'loading': self.detector is None}

    def close(self):
        pass


class WebcamDetector:
    """Bounded asynchronous detection: camera/UI never wait for a cascade scan."""

    def __init__(self, analyzer=None, clock=time.monotonic, *, analyzer_factory=None,
                 method=None, faces_only=False, keep_first_frame=False):
        self.detector = (None if analyzer_factory is not None else
                         analyzer if faces_only else LiveMaskDetector(analyzer))
        self.analyzer_factory = analyzer_factory
        self.faces_only = faces_only
        self.keep_first_frame = keep_first_frame
        self.clock = clock
        self.condition = Condition()
        self.pending = None
        self.completed = None
        self.failure = None
        self.stopped = False
        self.tracker = FlowTracker(preserve_rotation=True,
                                  guard_drift=(method or getattr(analyzer,'method',None)) == 'lbp')
        self.analyses = 0
        self.analysis_seconds = 0.0
        self.analysis_samples = deque(maxlen=20)
        self.last_submission = -float('inf')
        self.history = deque(maxlen=75)
        self.thread = Thread(target=self._work,name="webcam-detection",daemon=True)
        self.thread.start()

    def _work(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.stopped or self.pending is not None)
                if self.stopped:
                    return
                frame,timestamp,tracks,detection_frame = self.pending
                self.pending = None
            try:
                if self.detector is None:
                    analyzer = self.analyzer_factory()
                    detector = analyzer if self.faces_only else LiveMaskDetector(analyzer)
                    with self.condition:
                        self.detector = detector
                        if self.stopped:
                            return
                        # For webcam use the latest image after loading. For
                        # video the initial frame may show a face we need later.
                        if self.pending is not None and not self.keep_first_frame:
                            frame,timestamp,tracks,detection_frame = self.pending
                            self.pending = None
                start = time.perf_counter()
                analysis_frame = (detection_frame() if callable(detection_frame) else
                                  frame if detection_frame is None else detection_frame)
                set_tracks = getattr(self.detector,"set_tracks",None)
                if set_tracks is not None:
                    set_tracks(scale_results(tracks,frame.shape,analysis_frame.shape))
                results = self.detector.detect(analysis_frame)
                if detection_frame is not None:
                    results = scale_results(results,analysis_frame.shape,frame.shape)
                if results:
                    with self.condition:
                        history=[(t,g) for t,g in self.history if timestamp<t and
                                 t-timestamp<=2.5 and g.shape==frame.shape[:2]]
                    if history:
                        # Follow the actual intervening motion, instead of
                        # jumping a small dancing face across a whole second.
                        projected=FlowTracker(max_age=2.5,preserve_rotation=True,
                                              guard_drift=self.tracker.guard_drift)
                        projected.reset(frame,results,timestamp)
                        stride=max(1,(len(history)+15)//16)
                        selected=history[stride-1::stride]
                        if not selected or selected[-1][0]!=history[-1][0]:selected.append(history[-1])
                        for t,g in selected:
                            results=projected.update(g,t)
                            if not results:break
                        frame,timestamp=history[-1][1],history[-1][0]
            except Exception as exc:
                with self.condition:
                    self.failure = exc
                return
            with self.condition:
                duration = time.perf_counter()-start
                # A cheap empty update can finish immediately after a slow
                # positive scan, before the UI reads the mailbox. Preserve the
                # unread positive result; correct() checks it on the live image.
                if self.completed is None or results or not self.completed[1]:
                    self.completed = (frame,results,timestamp)
                self.analyses += 1
                self.analysis_seconds += duration
                self.analysis_samples.append(duration)

    def stats(self):
        """Actual recent worker analysis time; excludes model load and UI work."""
        with self.condition:
            return {'analysis_ms': (sum(self.analysis_samples)/len(self.analysis_samples)*1000
                                    if self.analysis_samples else None),
                    'loading': self.detector is None}

    def process(self, frame, detection_frame=None):
        now = self.clock()
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        visible = self.tracker.update(gray,now)
        with self.condition:
            self.history.append((now,gray))
            budget=max(2,min(75,24*1024*1024//max(1,gray.nbytes)))
            while len(self.history)>budget:self.history.popleft()
            if self.failure:
                raise RuntimeError(f"Webcam detector failed: {self.failure}") from self.failure
            completed = self.completed
            self.completed = None
        if completed:
            reference,results,timestamp = completed
            if results:
                visible = self.tracker.correct(reference,results,timestamp,frame,now)
        with self.condition:
            if now-self.last_submission >= .075:
                self.pending = (frame.copy(),now,tuple(visible),
                                detection_frame if callable(detection_frame) else
                                detection_frame.copy() if detection_frame is not None else None)
                self.last_submission = now
                self.condition.notify()
        return visible

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError("Webcam detection worker did not stop")
