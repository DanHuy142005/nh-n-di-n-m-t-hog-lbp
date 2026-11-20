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
from detectors import valid_face_box, face_texture, suppress_boxes, aligned_face, LBP_ANGLES, detection_view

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


def live_mask_comparison(face):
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
    skin = np.all(np.abs(lower[:,:,1:]-center[1:]) < tolerance,axis=2)
    skin &= lower[:,:,0] > max(18,center[0]*.4)
    coverage = float(skin.mean())
    chroma_change = float(np.linalg.norm(np.median(lower[:,:,1:],axis=(0,1))-center[1:]))
    if coverage < .30 or (coverage < .50 and chroma_change > 15):
        return "Mask", coverage
    if coverage > .65:
        return "No mask", coverage
    return fallback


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

    def set_tracks(self, results):
        """Use current visually tracked positions for the next local eye search."""
        self.tracked_faces = list(results)

    def _find_eyes(self, gray, region=None, expected_width=None, new_heads=False):
        height,width = gray.shape[:2]
        if region is None:
            return []
        # Only eye searches inside a head ROI are permitted.
        if not valid_face_box(clip_box(region,gray.shape),gray.shape) or not face_texture(gray,clip_box(region,gray.shape)):
            return []
        x1,y1,x2,y2 = clip_box(region,gray.shape)
        roi = gray[y1:y2,x1:x2]
        minimum = max(10, round(expected_width*.08)) if expected_width else max(12,round(width*.02))
        maximum = max(minimum+1,round(expected_width*.38)) if expected_width else max(30,round(width*.19))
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
        for cascade,neighbors in ((self.analyzer.eye,2), (self.analyzer.plain_eye,3)):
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

    def _result(self, frame, box, eyes, source, angle=0.0, quad=()):
        if source.startswith("LBP Profile"):
            return FaceResult(box,tuple(eyes),"Unknown","Unknown",source,None,angle,quad)
        x1,y1,x2,y2 = box
        face = frame[y1:y2,x1:x2]
        local = tuple((a-x1,b-y1,c-x1,d-y1) for a,b,c,d in eyes)
        if quad:
            face,local = aligned_face(frame,quad,eyes)
        state,ratio = live_mask_comparison(face)
        return FaceResult(box,tuple(eyes),state,glasses_detection(face,local),source,ratio,angle,quad)

    def _video_scan(self, frame, gray, results, pose_angles, now):
        period = self.analyzer.config.redetect_interval
        fine = now-self.last_fine_scan >= period
        if fine:
            self.last_fine_scan = now
        self.last_face_scan = now
        width = self.analyzer.config.video_detect_width if fine else 640
        scale = min(1.,width/frame.shape[1]) if width else 1.
        small = cv2.resize(frame,(round(frame.shape[1]*scale),round(frame.shape[0]*scale))) if scale < 1 else frame
        found = self.analyzer.detect(small,pose_angles=(0,),small_faces=fine,
                                   recover_eyes=False,primary_only=True)
        if self.last_support_scan is None and found:
            self.last_support_scan = now
        support = not found or self.last_support_scan is None or now-self.last_support_scan >= max(1.8,period*3)
        self.primary_only_scan = not support
        angles = (0,)
        if support and self.analyzer.method == 'lbp' and self.analyzer.config.enable_profile:
            # A slow fine scan must not starve the existing roll/profile passes.
            # Advance on actual global scans, not on unrelated ROI updates.
            angles = ((0,15,-15),(0,30,-30),(0,45,-45))[self.video_pose_step % 3]
            self.video_pose_step += 1
        if support:
            self.last_support_scan = now
            found = self.analyzer.detect(small,pose_angles=angles,small_faces=fine,recover_eyes=False)
        for result in scale_results(found,small.shape,frame.shape):
            index = next((i for i,r in enumerate(results) if overlap(result.box,r.box)>.4),None)
            detected = self._result(frame,result.box,result.eyes,result.source,result.angle,result.quad)
            if index is None:
                results.append(detected)
            elif result.source == 'HOG' or results[index].source.startswith(('LBP Profile','LBP Rotated')):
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
            region = (x1-w*.3,y1-h*.2,x2+w*.3,y1+h*.72)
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
            pairs = self._find_eyes(gray,region,w)
            if not pairs:
                if lbp_poses and (not video or known_index == self.pose_step % max(1,len(known_faces))):
                    region = (x1-w*.3,y1-h*.3,x2+w*.3,y2+h*.3)
                    results.extend(self.analyzer.profile_faces(frame,gray,region,angles=pose_angles))
                continue
            pair = min(pairs,key=lambda eyes: sum(abs(a-b) for a,b in zip(
                face_from_eyes(eyes,gray.shape),previous.box)))
            box = face_from_eyes(pair,gray.shape)
            if overlap(box,previous.box) > .25:
                if video:
                    # Flow already places the current head. A tiny eye pair
                    # must not shrink a valid native box into an eye/nose box.
                    results.append(self._result(frame,previous.box,pair,previous.source,
                                                previous.angle,previous.quad))
                else:
                    results.append(self._result(frame,box,pair,"Eyes"))

        now = self.clock()
        interval = (.40 if results else .16) if video else (.90 if results else .20)
        if now-self.last_scan >= interval:
            self.last_scan = now
            if video and (not results or now-self.last_face_scan >= self.analyzer.config.redetect_interval or len(results)<len(known_faces)):
                # Native multiscale detection first: don't scan enlarged skin
                # components for eyes when these faces are already supported.
                results = self._video_scan(frame,gray,results,pose_angles,now)
            # Mask recovery remains bounded to head proposals, including a
            # person who starts with a mask already on.
            regions = (self.analyzer.face_regions(frame,gray) if self.analyzer is not None and
                       not (video and self.primary_only_scan) else [])
            regions = [region for region in regions if not video or
                       not any(overlap(region,r.box)>.7 for r in results)]
            for pair in [pair for region in regions
                         for pair in self._find_eyes(gray,region,region[2]-region[0],new_heads=video)]:
                box = face_from_eyes(pair,gray.shape)
                if video and not self.analyzer._video_pair_support(gray,box,pair):
                    continue
                matching = next((i for i,r in enumerate(results) if overlap(box,r.box) > .4),None)
                if matching is None:
                    results.append(self._result(frame,box,pair,"Eyes"))
                elif len(results[matching].eyes) < 2:
                    results[matching] = self._result(frame,box,pair,"Eyes")
            if not video and not known_faces and results and getattr(self.analyzer,"method","lbp") != "hog":
                self.last_face_scan = now
            # Restrict cascade work to a smaller copy; retain full-resolution
            # eyes so a masked person farther from the camera can be acquired.
            if not video and (not results or now-self.last_face_scan >= 2.5):
                self.last_face_scan = now
                scale = min(1.0,400/width)
                small = cv2.resize(frame,(round(width*scale),round(height*scale))) if scale < 1 else frame
                detected_faces = (self.analyzer.detect(small,pose_angles=pose_angles) if lbp_poses
                                  else self.analyzer.detect(small))
                for result in detected_faces:
                    box = clip_box(tuple(v/scale for v in result.box),frame.shape)
                    eyes = tuple(clip_box(tuple(v/scale for v in eye),frame.shape) for eye in result.eyes)
                    quad = tuple(tuple(v/scale for v in point) for point in result.quad)
                    matching = next((i for i,other in enumerate(results) if overlap(box,other.box) > .4),None)
                    returning_frontal = (matching is not None and
                        results[matching].source.startswith(("LBP Profile","LBP Rotated")) and
                        not result.source.startswith(("LBP Profile","LBP Rotated")))
                    if matching is None or result.source == "HOG" or returning_frontal:
                        if len(eyes) == 2 and not result.source.startswith(("LBP Profile","LBP Rotated")):
                            box = face_from_eyes(eyes,gray.shape)
                        detected = self._result(frame,box,eyes,result.source,result.angle,quad)
                        if matching is None:
                            results.append(detected)
                        else:
                            results[matching] = detected
        # A newly acquired box must have a genuine two-eye arrangement or
        # trusted frontal-face support. Reject invalid and duplicate proposals.
        filtered = []
        for result in results:
            if not valid_face_box(result.box,gray.shape,(20,20) if video else (24,24)) or not face_texture(gray,result.box):
                continue
            if result.source == "Eyes" and len(result.eyes) != 2:
                continue
            filtered.append(result)
        keep = suppress_boxes([r.box for r in filtered])
        results = [r for r in filtered if r.box in keep]
        stable = []
        histories = []
        for result in results:
            match = next(((history,valid_at) for box,history,valid_at in self.history
                          if overlap(box,result.box) > .4),None)
            history = deque(match[0] if match else (),maxlen=3)
            valid_at = match[1] if match else now
            if result.mask != "Unknown":
                history.append(result.mask)
                valid_at = now
            elif now-valid_at > .45:
                history.clear()
            if history:
                mask = max(set(history),key=lambda item:(history.count(item),item == result.mask))
                result = replace(result,mask=mask)
            stable.append(result)
            histories.append((result.box,history,valid_at))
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


class FlowTracker:
    """Keep a face while its upper-face appearance is verified in current frames.

    A cascade miss does not expire a visibly present face. Expiry is measured
    from the last successful image check, with a separate limit on frame gaps.
    Templates cover the upper face, so covering the mouth does not erase them.
    """

    def __init__(self, max_age=.65, preserve_rotation=False):
        self.max_age = max_age
        self.preserve_rotation = preserve_rotation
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
    def _features(cls, gray, box):
        a,b,c,d = cls._upper_box(box,gray.shape)
        mask = np.zeros(gray.shape,np.uint8)
        mask[b:d,a:c] = 255
        return cv2.goodFeaturesToTrack(gray,50,.01,4,mask=mask)

    def _seed(self, gray, result, now):
        if self.preserve_rotation and not result.quad:
            a,b,c,d = result.box
            result = replace(result,quad=((a,b),(c,b),(c,d),(a,d)))
        template = self._patch(gray,result.box)
        if template is None or template.std() < 2:
            return None
        return _FaceTrack(result,self._features(gray,result.box),template,now,now)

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
                    matrix = affine
        return self._move(track.result,matrix,gray.shape),forward[valid]

    def _score(self, gray, result, template):
        patch = self._patch(gray,result.box)
        if patch is None or patch.std() < 1.5:
            return 0.0
        return float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0])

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
            score = self._score(gray,candidate or track.result,track.template)
            if candidate is None or score < .52:
                recovered = self._locate(gray,track)
                if recovered is not None:
                    candidate,points = recovered,None
                    score = self._score(gray,candidate,track.template)
            if candidate is not None and score >= .52:
                if points is not None and len(points)>=8 and score>=.75:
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
                if points is None or len(points) < 18 or now-track.seeded_at > .35:
                    track.points = self._features(gray,candidate.box)
                    track.seeded_at = now
            elif score < .12 or now-track.visible_at > .22:
                continue
            else:
                track.points = self._features(gray,track.result.box)
            x1,y1,x2,y2 = track.result.box
            if x2-x1 >= 12 and y2-y1 >= 12:
                retained.append(track)
        self.gray = gray
        self.timestamp = now
        self.tracks = retained
        return [track.result for track in retained]

    @staticmethod
    def _smooth(old, new, shape):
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
        measurements = FlowTracker(max_age=2.5,preserve_rotation=self.preserve_rotation)
        measurements.reset(reference,results,timestamp)
        projected = measurements.update(frame,now)
        used = set()
        for result in projected:
            matches = [(overlap(result.box,track.result.box),i)
                       for i,track in enumerate(self.tracks) if i not in used]
            score,index = max(matches,default=(0,None))
            if score > .45:
                old = self.tracks[index].result
                old_area = (old.box[2]-old.box[0])*(old.box[3]-old.box[1])
                area = (result.box[2]-result.box[0])*(result.box[3]-result.box[1])
                # Ignore a partial-face proposal nested inside a healthy track.
                if not .55 < area/max(1,old_area) < 1.8:
                    continue
                result = self._smooth(old,result,frame.shape)
                seeded = self._seed(self.gray,result,now)
                if seeded is not None:
                    self.tracks[index] = seeded
                    used.add(index)
            else:
                seeded = self._seed(self.gray,result,now)
                if seeded is not None:
                    self.tracks.append(seeded)
                    used.add(len(self.tracks)-1)
        return [track.result for track in self.tracks]


class FaceOnlyAnalyzer:
    """The selected native face detector, without mask/glasses recovery."""

    def __init__(self, method, config):
        from detectors import load_detector
        from helper import ROOT
        self.method,self.config = method,config
        self.face = load_detector(method,ROOT/'models/lbpcascade_frontalface.xml')

    def detect(self, frame):
        from detectors import detect_faces
        if self.config.video_mode:
            frame,gray = detection_view(frame,self.method)
            config = replace(self.config,upsample=max(1,self.config.upsample) if self.method == 'hog' else self.config.upsample)
        else:
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            config = self.config
        if self.method == 'lbp' and not self.config.video_mode:
            gray = cv2.equalizeHist(gray)
        return [FaceResult(box,(),'Unknown','Unknown',self.method.upper())
                for box in detect_faces(gray,self.face,self.method,config,frame=frame)]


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

    def stats(self):
        return {'analysis_ms': (sum(self.analysis_samples)/len(self.analysis_samples)*1000
                                if self.analysis_samples else None),
                'loading': self.detector is None}

    def close(self):
        pass


class WebcamDetector:
    """Bounded asynchronous detection: camera/UI never wait for a cascade scan."""

    def __init__(self, analyzer=None, clock=time.monotonic, *, analyzer_factory=None,
                 method=None, faces_only=False):
        self.detector = (None if analyzer_factory is not None else
                         analyzer if faces_only else LiveMaskDetector(analyzer))
        self.analyzer_factory = analyzer_factory
        self.faces_only = faces_only
        self.clock = clock
        self.condition = Condition()
        self.pending = None
        self.completed = None
        self.failure = None
        self.stopped = False
        self.tracker = FlowTracker(preserve_rotation=True)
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
                        # Model loading can take a moment. Analyze the newest
                        # pending image instead of an old startup frame.
                        if self.pending is not None:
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
                        projected=FlowTracker(max_age=2.5,preserve_rotation=True)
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
