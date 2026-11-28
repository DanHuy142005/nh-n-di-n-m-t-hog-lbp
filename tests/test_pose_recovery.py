"""Pose loss and reacquisition, including the user's actual three-person clip."""
from dataclasses import replace
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

from detectors import DetectorConfig
from helper import ROOT,VideoPaths
from maskdetection import FaceResult,MaskDetector
from realtime import PoseRecovery


CLIP=ROOT/'video test/7506877-uhd_3840_2160_25fps.mp4'


class PoseRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.random.default_rng(887).integers(50,200,(200,300,3),dtype=np.uint8)
        self.face=FaceResult((100,40,180,140),((120,65,135,80),),'Unknown','Unknown','LBP')
        self.analyzer=Mock()
        self.analyzer._eyes.return_value=self.face.eyes

    def test_known_face_with_one_visible_eye_survives_a_native_detector_miss(self):
        recovery=PoseRecovery()
        initial=recovery.process(self.frame,[self.face],self.analyzer,0.)
        self.assertEqual(initial[0].box,self.face.box)
        self.assertIsNotNone(initial[0].track_id)
        tracker=Mock();tracker.update.return_value=(True,(100,40,80,100))
        with patch('cv2.TrackerMIL_create',return_value=tracker):
            found=recovery.process(self.frame,[],self.analyzer,.4)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,self.face.box)
        self.assertTrue(found[0].source.startswith('Tracked '))
        self.assertEqual(len(found[0].eyes),1)
        self.assertEqual(found[0].track_id,initial[0].track_id)

    def test_native_reacquisition_keeps_the_id_after_local_tracker_drift(self):
        recovery=PoseRecovery()
        initial=recovery.process(self.frame,[self.face],self.analyzer,0.)[0]
        memory=recovery.memories[0]
        memory.result=replace(memory.result,box=(145,40,225,140),source='Tracked LBP')
        memory.tracker=Mock()
        current=replace(self.face,eyes=((120,65,135,80),(150,65,165,80)))
        found=recovery.process(self.frame,[current],self.analyzer,.5)
        self.assertEqual(len(recovery.memories),1)
        self.assertEqual(found[0].track_id,initial.track_id)
        self.assertEqual(found[0].box,self.face.box)

    def test_no_new_face_is_invented_without_a_verified_initial_face(self):
        recovery=PoseRecovery()
        self.assertEqual(recovery.process(self.frame,[],self.analyzer,0.),[])
        recovery.process(self.frame,[replace(self.face,from_tracking=True)],self.analyzer,.1)
        self.assertEqual(recovery.memories,[])

    def test_recovery_expires_when_no_eye_reconfirms_the_pose(self):
        recovery=PoseRecovery();recovery.process(self.frame,[self.face],self.analyzer,0.)
        self.analyzer._eyes.return_value=()
        tracker=Mock();tracker.update.return_value=(True,(100,40,80,100))
        with patch('cv2.TrackerMIL_create',return_value=tracker):
            self.assertEqual(len(recovery.process(self.frame,[],self.analyzer,.5)),1)
            self.assertEqual(len(recovery.process(self.frame,[],self.analyzer,1.4)),1)
            self.assertEqual(recovery.process(self.frame,[],self.analyzer,2.6),[])

    def test_recovery_rejects_a_face_track_that_has_landed_on_different_colours(self):
        recovery=PoseRecovery();recovery.process(self.frame,[self.face],self.analyzer,0.)
        changed=self.frame.copy();changed[40:140,100:180]=(255,0,0)
        tracker=Mock();tracker.update.return_value=(True,(100,40,80,100))
        with patch('cv2.TrackerMIL_create',return_value=tracker):
            self.assertEqual(recovery.process(changed,[],self.analyzer,.4),[])

    def test_optional_tracker_failure_does_not_crash_the_detector(self):
        recovery=PoseRecovery();recovery.process(self.frame,[self.face],self.analyzer,0.)
        with patch('cv2.TrackerMIL_create',side_effect=cv2.error('Unavailable tracker')):
            self.assertEqual(recovery.process(self.frame,[],self.analyzer,.4),[])

    def test_failed_tracker_keeps_identity_without_drawing_a_stale_box(self):
        recovery=PoseRecovery()
        initial=recovery.process(self.frame,[self.face],self.analyzer,0.)[0]
        with patch('cv2.TrackerMIL_create',side_effect=cv2.error('Unavailable tracker')):
            self.assertEqual(recovery.process(self.frame,[],self.analyzer,.4),[])
        self.assertEqual(len(recovery.memories),1)
        found=recovery.process(self.frame,[self.face],self.analyzer,1.)
        self.assertEqual(found[0].track_id,initial.track_id)

    def test_dormant_identity_eventually_expires(self):
        recovery=PoseRecovery()
        recovery.process(self.frame,[self.face],self.analyzer,0.)
        self.assertEqual(recovery.process(self.frame,[],self.analyzer,6.1),[])
        self.assertEqual(recovery.memories,[])

    def test_local_reacquisition_maps_crop_and_preserves_identity(self):
        class LocalAnalyzer:
            def _eyes(self,*args): return ()
            def alternative_faces(self,frame,allow_single=False):
                self.single=allow_single
                # At 300px the clipped search is (44,0)-(236,200),
                # enlarged 1.25 times before running the cascade.
                return [FaceResult((70,50,170,175),((95,81,114,100),),
                                   'Unknown','Unknown','Haar Alt2')]
        analyzer=LocalAnalyzer()
        recovery=PoseRecovery()
        initial=recovery.process(self.frame,[self.face],analyzer,0.)[0]
        tracker=Mock();tracker.update.return_value=(False,(0,0,0,0))
        with patch('cv2.TrackerMIL_create',return_value=tracker):
            found=recovery.process(self.frame,[],analyzer,.4)
        self.assertTrue(analyzer.single)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,self.face.box)
        self.assertEqual(found[0].track_id,initial.track_id)

    def test_bad_flow_roi_falls_back_to_last_verified_face_instead_of_losing_it(self):
        frame=np.full_like(self.frame,(255,0,0))
        frame[40:140,100:180]=(90,140,190)
        recovery=PoseRecovery();recovery.process(frame,[self.face],self.analyzer,0.)
        drift=replace(self.face,box=(140,40,220,140),from_tracking=True)
        tracker=Mock();tracker.update.return_value=(True,(100,40,80,100))
        with patch('cv2.TrackerMIL_create',return_value=tracker):
            found=recovery.process(frame,[drift],self.analyzer,.4)
        tracker.update.assert_called_once()
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].box,self.face.box)

    @unittest.skipUnless(CLIP.is_file(),'Optional user video unavailable')
    def test_real_video_initial_and_turned_head_have_three_native_supported_faces(self):
        paths=VideoPaths();capture=cv2.VideoCapture(paths.source(str(CLIP)))
        try:
            for t in (0.,13.7):
                capture.set(cv2.CAP_PROP_POS_MSEC,t*1000)
                ok,frame=capture.read();self.assertTrue(ok)
                frame=cv2.resize(frame,(960,540))
                for method in ('lbp','hog'):
                    analyzer=MaskDetector(method,DetectorConfig(video_mode=True))
                    found=analyzer.detect(frame,pose_angles=(0,),small_faces=True,recover_eyes=False)
                    center=[r for r in found if 390<(r.box[0]+r.box[2])/2<570 and (r.box[1]+r.box[3])/2<240]
                    self.assertEqual(len(center),1,(method,t,found))
                    self.assertLess(center[0].box[2]-center[0].box[0],135)
                    self.assertGreaterEqual(len(found),3,(method,t))
        finally:
            capture.release();paths.close()

    @unittest.skipUnless(CLIP.is_file(),'Optional user video unavailable')
    def test_real_video_keeps_the_verified_man_while_he_looks_down(self):
        paths=VideoPaths();capture=cv2.VideoCapture(paths.source(str(CLIP)))
        try:
            ok,frame=capture.read();self.assertTrue(ok)
            frame=cv2.resize(frame,(640,360))
            analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True))
            initial=FaceResult((321,76,378,133),(),'Unknown','Unknown','Haar Alt2')
            recovery=PoseRecovery();recovery.process(frame,[initial],analyzer,0.)
            at_target=[]
            for index in range(1,76):
                ok,frame=capture.read();self.assertTrue(ok)
                if index%5:continue
                frame=cv2.resize(frame,(640,360))
                found=recovery.process(frame,[],analyzer,index/25)
                if index==70:at_target=found
            self.assertEqual(len(at_target),1)
            box=at_target[0].box
            self.assertTrue(310<(box[0]+box[2])/2<400,box)
            self.assertLessEqual(box[2]-box[0],60)
        finally:
            capture.release();paths.close()


if __name__=='__main__':
    unittest.main()
