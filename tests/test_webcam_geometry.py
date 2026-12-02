"""Regressions for eye/face drift in the supplied webcam error screenshots."""
from dataclasses import replace
from threading import Event
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from detectors import DetectorConfig, filter_face_eyes
from helper import ROOT, read_image
from maskdetection import FaceResult, MaskDetector
from realtime import FlowTracker, LiveMaskDetector, WebcamDetector, deduplicate_faces
from utils import draw_overlay


class WebcamGeometryTests(unittest.TestCase):
    def test_corner_search_preserves_full_frame_points(self):
        gray = np.random.default_rng(44).integers(0,256,(240,320),dtype=np.uint8)
        fractions = ((.2,.15),(.8,.15),(.85,.65),(.65,.82),(.35,.82),(.15,.65))
        for x,y,w,h in ((70,60,78,83),(-20,-25,100,95),(230,155,110,108)):
            mask = np.zeros_like(gray)
            polygon = np.float32([(x+u*w,y+v*h) for u,v in fractions])
            cv2.fillConvexPoly(mask,np.rint(polygon).astype(np.int32),255)
            expected = cv2.goodFeaturesToTrack(gray,50,.01,4,mask=mask)
            actual = FlowTracker._features(gray,(x,y,x+w,y+h))
            np.testing.assert_array_equal(actual,expected)

    def setUp(self):
        self.frame = np.random.default_rng(31).integers(20,220,(240,320,3),dtype=np.uint8)
        self.face = FaceResult((60,30,220,220),((90,80,112,102),(164,80,186,102)),
                               'Unknown','Unknown','HOG')

    def test_known_face_does_not_shrink_to_a_smaller_eye_gap(self):
        live = LiveMaskDetector(MaskDetector('hog'),clock=lambda:.1)
        live.set_tracks([self.face])
        live.last_scan = live.last_face_scan = 0.
        pair = ((104,80,120,96),(144,80,160,96))
        with patch.object(live,'_find_eyes',return_value=[pair]):
            found = live.detect(self.frame)
        self.assertEqual([r.box for r in found],[self.face.box])
        self.assertEqual(found[0].source,'HOG')

    def test_cheek_and_background_pair_cannot_refresh_a_face(self):
        live = LiveMaskDetector(MaskDetector('hog'),clock=lambda:.1)
        live.set_tracks([self.face])
        live.last_scan = live.last_face_scan = 0.
        pair = ((160,140,185,165),(230,145,255,170))
        with patch.object(live,'_find_eyes',return_value=[pair]):
            self.assertEqual(live.detect(self.frame),[])

    def test_native_face_dimensions_win_over_eye_estimates(self):
        analyzer = MaskDetector('hog')
        live = LiveMaskDetector(analyzer,clock=lambda:0.)
        with patch.object(analyzer,'detect',return_value=[self.face]) as detect, \
             patch.object(analyzer,'face_regions',return_value=[]):
            found = live.detect(self.frame)
        self.assertEqual(detect.call_args.args[0].shape,self.frame.shape)
        self.assertEqual([r.box for r in found],[self.face.box])

    def test_new_eye_only_head_requires_independent_support(self):
        analyzer = MaskDetector('lbp',DetectorConfig(enable_profile=False))
        live = LiveMaskDetector(analyzer,clock=lambda:0.)
        with patch.object(analyzer,'detect',return_value=[]), \
             patch.object(analyzer,'face_regions',return_value=[self.face.box]), \
             patch.object(live,'_find_eyes',return_value=[self.face.eyes]), \
             patch.object(analyzer,'_video_pair_support',return_value=False):
            self.assertEqual(live.detect(self.frame),[])

    def test_oversized_and_lower_face_eyes_are_not_drawn(self):
        wrong = ((80,40,180,140),(90,150,112,172))
        result = replace(self.face,eyes=wrong)
        self.assertEqual(filter_face_eyes(wrong,result.box),())
        frame = np.zeros_like(self.frame)
        draw_overlay(frame,[result.box],'hog',None,[result])
        self.assertFalse(frame[40:180,75:185].any())

    def test_verified_face_replaces_a_nearby_eyeless_hat_box_in_hog(self):
        face=replace(self.face,box=(100,80,180,180),eyes=((115,100,130,115),(150,100,165,115)))
        hat=replace(face,box=(130,40,210,140),eyes=())
        self.assertEqual(deduplicate_faces([hat,face]),[face])
        tracker=FlowTracker(preserve_rotation=True)
        tracker.reset(self.frame,[hat],0.)
        tracker.update(self.frame,.1)
        found=tracker.correct(self.frame,[face],.1,self.frame,.1)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,face.box)

    def test_two_nearby_verified_faces_are_not_removed_as_hat_duplicates(self):
        first=replace(self.face,box=(100,80,180,180),eyes=((115,100,130,115),))
        second=replace(self.face,box=(150,40,230,140),eyes=((180,60,195,75),))
        self.assertEqual(len(deduplicate_faces([first,second])),2)

    def test_relocalized_track_id_replaces_a_drifted_box_without_a_second_track(self):
        frame,face,body=self._ghost_scene()
        face=replace(face,track_id=7)
        body=replace(body,track_id=7)
        tracker=FlowTracker(preserve_rotation=True)
        tracker.reset(frame,[body],0.)
        tracker.update(frame,.1)
        found=tracker.correct(frame,[face],.1,frame,.1)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,face.box)

    def test_fresh_native_measurement_wins_over_old_recovery_with_the_same_id(self):
        native=replace(self.face,track_id=4)
        stale=replace(self.face,box=(150,70,270,220),source='Tracked LBP',track_id=4)
        self.assertEqual(deduplicate_faces([stale,native]),[native])

    def test_native_detection_repairs_an_old_nose_sized_track(self):
        tiny = replace(self.face,box=(100,80,130,115),eyes=(),source='Eyes')
        tracker = FlowTracker(preserve_rotation=True)
        tracker.reset(self.frame,[tiny],0.)
        tracker.update(self.frame,.03)
        found = tracker.correct(self.frame,[self.face],0.,self.frame,.03)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,self.face.box)

    def test_flow_scale_cannot_accumulate_without_detector_confirmation(self):
        tracker = FlowTracker(preserve_rotation=True)
        tracker.reset(self.frame,[self.face],0.)
        track = tracker.tracks[0]
        for _ in range(20):
            old = track.points.copy()
            new = old*1.06-np.float32([[[8.,7.]]])
            status = np.ones((len(old),1),np.uint8)
            tracker._flow_cache = {id(track):(new,status,old,status)}
            found,points = tracker._flow(track,tracker.gray)
            if found is None:
                break
            track.result,track.points = found,points
        area = abs(cv2.contourArea(np.float32(track.result.quad)))
        self.assertLessEqual(area,track.anchor_area*1.15+2)

    def test_fast_empty_update_does_not_erase_an_unread_positive_scan(self):
        started,release,second = Event(),Event(),Event()
        face=self.face
        class BurstDetector:
            calls=0
            def detect(self,frame):
                self.calls+=1
                if self.calls==1:
                    started.set()
                    if not release.wait(2):raise RuntimeError('Test release timed out')
                    return [face]
                second.set()
                return []
        now=[0.]
        worker=WebcamDetector(BurstDetector(),faces_only=True,clock=lambda:now[0])
        try:
            worker.process(self.frame)
            self.assertTrue(started.wait(1))
            now[0]=.1;worker.process(self.frame)
            release.set();self.assertTrue(second.wait(1))
            deadline=time.monotonic()+1
            while worker.analyses<2 and time.monotonic()<deadline:time.sleep(.005)
            self.assertGreaterEqual(worker.analyses,2)
            now[0]=.2
            self.assertEqual(len(worker.process(self.frame)),1)
        finally:
            release.set();worker.close()

    @staticmethod
    def _ghost_scene():
        frame=np.random.default_rng(812).integers(20,220,(480,640,3),dtype=np.uint8)
        face=FaceResult((230,100,390,280),(),'Unknown','Unknown','LBP')
        body=replace(face,box=(195,230,375,430),source='LBP Rotated',
                     quad=((195,230),(375,230),(375,430),(195,430)))
        return frame,face,body

    @staticmethod
    def _drift_to_body(tracker,body):
        track=tracker.tracks[0]
        track.result=body
        track.points=tracker._features(tracker.gray,body.box)
        # Reproduce the previous adaptive-template failure: clothes verify
        # against a template that has already been contaminated by clothes.
        track.template=tracker._patch(tracker.gray,body.box)

    def test_reacquired_face_removes_the_old_box_that_drifted_onto_clothes(self):
        frame,face,body=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        self._drift_to_body(tracker,body)
        self.assertEqual(len(tracker.update(frame,.1)),1)
        found=tracker.correct(frame,[face],.1,frame,.1)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,face.box)

    def test_a_shirt_cannot_keep_a_ghost_alive_through_template_adaptation(self):
        frame,face,body=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        self._drift_to_body(tracker,body)
        for t in (.2,.6,1.,1.4):
            found=tracker.update(frame,t)
        self.assertEqual(found,[])

    def test_overlapping_drift_snaps_back_to_the_confirmed_face(self):
        frame,face,body=self._ghost_scene()
        body=replace(body,box=(215,180,375,360),quad=((215,180),(375,180),(375,360),(215,360)))
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        self._drift_to_body(tracker,body)
        tracker.update(frame,.1)
        found=tracker.correct(frame,[face],.1,frame,.1)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,face.box)

    def test_two_real_nearby_faces_survive_when_only_one_is_redetected(self):
        frame,face,other=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        # In this scene the lower rectangle is a real second person's face,
        # with its own original appearance, not a displaced first person's box.
        tracker.reset(frame,[face,other],0.)
        tracker.update(frame,.1)
        found=tracker.correct(frame,[face],.1,frame,.1)
        self.assertEqual(len(found),2)

    def test_original_face_reference_is_normalized_for_strong_head_roll(self):
        frame,face,_=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        track=tracker.tracks[0]
        for angle in (-45,-30,30,45):
            matrix=cv2.getRotationMatrix2D((310,190),angle,1.)
            rotated=cv2.warpAffine(frame,matrix,(640,480))
            result=tracker._move(track.result,matrix,rotated.shape)
            score=tracker._identity_score(cv2.cvtColor(rotated,cv2.COLOR_BGR2GRAY),result,track.identity_template)
            self.assertGreater(score,.6,angle)

    def test_guard_preserves_a_stationary_masked_face_without_new_detections(self):
        frame,face,_=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        masked=frame.copy();masked[200:280,230:390]=(180,145,90)
        for i in range(1,91):
            found=tracker.update(masked,i/30)
            self.assertEqual(len(found),1,i)

    def test_drift_guard_is_enabled_for_lbp_webcam_and_keeps_hog_policy(self):
        for method in ('lbp','hog'):
            worker=WebcamDetector(analyzer_factory=lambda:None,method=method)
            try:
                self.assertEqual(worker.tracker.guard_drift,method=='lbp')
            finally:worker.close()

    def test_eye_refresh_cannot_replace_the_original_face_reference(self):
        frame,face,body=self._ghost_scene()
        tracker=FlowTracker(preserve_rotation=True,guard_drift=True)
        tracker.reset(frame,[face],0.)
        identity=tracker.tracks[0].identity_template.copy()
        self._drift_to_body(tracker,body)
        tracker.update(frame,.1)
        refresh=replace(body,from_tracking=True)
        tracker.correct(frame,[refresh],.1,frame,.1)
        np.testing.assert_array_equal(tracker.tracks[0].identity_template,identity)
        for t in (.5,.9,1.4):tracker.update(frame,t)
        self.assertEqual(tracker.tracks,[])
        self.assertEqual(tracker.correct(frame,[refresh],1.4,frame,1.4),[])

    @unittest.skipUnless((ROOT/'lỗi').is_dir(),'Optional user screenshots unavailable')
    def test_supplied_two_people_do_not_collapse_into_nose_boxes(self):
        path = next((ROOT/'lỗi').glob('d26c*.jpg'),None)
        if path is None:self.skipTest('Optional two-person screenshot unavailable')
        frame = cv2.resize(read_image(path)[29:630,:800],(640,480))
        for method in ('lbp','hog'):
            now=[0.]; live=LiveMaskDetector(MaskDetector(method),clock=lambda:now[0])
            tracker=FlowTracker(preserve_rotation=True)
            for t in (0.,.1,1.):
                now[0]=t
                tracks=tracker.update(frame,t)
                live.set_tracks(tracks)
                measured=live.detect(frame)
                found=tracker.correct(frame,measured,t,frame,t)
                self.assertEqual(len(found),2,(method,t,found))
                self.assertTrue(all(r.box[2]-r.box[0]>100 and r.box[3]-r.box[1]>120 for r in found))

    @unittest.skipUnless((ROOT/'lỗi').is_dir(),'Optional user screenshots unavailable')
    def test_mask_transition_preserves_the_known_face_box(self):
        path=next((ROOT/'lỗi').glob('5ad7*.jpg'),None)
        if path is None:self.skipTest('Optional frontal screenshot unavailable')
        frame=cv2.resize(read_image(path)[29:630,:800],(640,480))
        for method in ('lbp','hog'):
            now=[0.]; live=LiveMaskDetector(MaskDetector(method),clock=lambda:now[0])
            found=live.detect(frame)
            self.assertTrue(found,method)
            original=found[0]
            a,b,c,d=original.box
            masked=frame.copy()
            masked[b+round((d-b)*.52):d,a:c]=(180,145,90)
            now[0]=.1
            found=live.detect(masked)
            self.assertTrue(found,method)
            self.assertEqual(found[0].box,original.box)
            self.assertEqual(found[0].mask,'Mask')

    @unittest.skipUnless((ROOT/'lỗi').is_dir(),'Optional user screenshots unavailable')
    def test_hog_roll_recovery_on_supplied_glasses_screenshots(self):
        for prefix in ('08bf','8aa4'):
            path=next((ROOT/'lỗi').glob(prefix+'*.jpg'),None)
            if path is None:self.skipTest('Optional tilted screenshot unavailable')
            frame=cv2.resize(read_image(path)[322:922,471:1271],(640,480))
            now=[0.]; live=LiveMaskDetector(MaskDetector('hog'),clock=lambda:now[0]);found=[]
            for t in (0.,.3,.7):
                now[0]=t; found=live.detect(frame)
                if found:break
            self.assertEqual(len(found),1,(prefix,found))
            self.assertEqual(found[0].source,'HOG Rotated')


if __name__ == '__main__':
    unittest.main()
