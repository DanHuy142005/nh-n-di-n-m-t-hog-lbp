import importlib.util
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from detectors import (DetectorConfig, LBPDetector, ProfileDetection,
                       detect_faces, load_detector)
from helper import ROOT, ARCHIVE_ROOT, read_image
from main import parse_args
from maskdetection import MaskDetector
from realtime import LiveMaskDetector
from utils import preprocess


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_detector('lbp',ROOT/'models/lbpcascade_frontalface.xml')

    def test_real_profile_xml_and_frontal_api_load(self):
        self.assertIsInstance(self.model,LBPDetector)
        self.assertFalse(self.model.empty())
        self.assertFalse(self.model.profile.empty())
        self.assertEqual(self.model.profile.getOriginalWindowSize(),(20,34))
        self.assertEqual(self.model.profile_candidates(np.zeros((240,320),np.uint8),DetectorConfig()),[])

    def test_both_directions_and_roi_coordinates(self):
        gray = np.random.default_rng(3).integers(0,256,(300,400),dtype=np.uint8)
        cascade = Mock()
        cascade.detectMultiScale3.side_effect = [
            ([(20,30,40,68)],[],[1.5]),([(10,40,40,68)],[],[1.3])]
        calls = []
        def eye(image,box):
            calls.append(box)
            return ((box[0]+8,box[1]+15,box[0]+26,box[1]+33),)
        with patch.object(self.model,'profile',cascade), \
             patch.object(self.model,'_profile_eyes',side_effect=eye), \
             patch.object(self.model,'_profile_supported',side_effect=AssertionError('One visible eye is sufficient')):
            results = self.model.profile_candidates(gray,DetectorConfig(),region=(100,50,300,250))
        self.assertEqual([(r.box,r.source) for r in results],[
            ((120,80,160,148),'LBP Profile R'),((250,90,290,158),'LBP Profile L')])
        self.assertEqual(len(calls),2)
        np.testing.assert_array_equal(cascade.detectMultiScale3.call_args_list[0].args[0],gray[50:250,100:300])
        np.testing.assert_array_equal(cascade.detectMultiScale3.call_args_list[1].args[0],cv2.flip(gray[50:250,100:300],1))

    def test_unsupported_profile_candidates_are_rejected(self):
        gray = np.random.default_rng(6).integers(0,256,(240,320),dtype=np.uint8)
        cascade = Mock()
        cascade.detectMultiScale3.return_value = ([(30,30,40,68)],[],[1.5])
        with patch.object(self.model,'profile',cascade), \
             patch.object(self.model,'_profile_eyes',return_value=()), \
             patch.object(self.model,'_profile_supported',return_value=False):
            self.assertEqual(self.model.profile_candidates(gray,DetectorConfig()),[])
        with patch.object(self.model,'profile',cascade), \
             patch.object(self.model,'_profile_eyes',return_value=()), \
             patch.object(self.model,'_profile_supported',return_value=True):
            self.assertTrue(self.model.profile_candidates(gray,DetectorConfig()))

    def test_identical_mirrored_boxes_keep_strongest_detection(self):
        gray = np.random.default_rng(20).integers(0,256,(240,320),dtype=np.uint8)
        cascade = Mock()
        cascade.detectMultiScale3.side_effect = [
            ([(30,30,40,68)],[],[1.5]),([(250,30,40,68)],[],[2.0])]
        with patch.object(self.model,'profile',cascade), \
             patch.object(self.model,'_profile_eyes',return_value=((40,40,55,55),)):
            results = self.model.profile_candidates(gray,DetectorConfig())
        self.assertEqual(len(results),1)
        self.assertEqual(results[0].score,2.0)

    def test_partial_profile_sharing_frontal_eye_is_not_an_extra_face(self):
        image = np.random.default_rng(21).integers(40,210,(240,320,3),dtype=np.uint8)
        analyzer = MaskDetector()
        partial = ProfileDetection((140,20,220,156),'LBP Profile R',((148,80,170,102),),1.8)
        neighbor = ProfileDetection((235,30,315,166),'LBP Profile L',((250,75,272,97),),1.8)
        with patch.object(analyzer.face,'pose_candidates',return_value=[partial,neighbor]):
            found = analyzer.profile_faces(image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),
                occupied=[(60,60,180,200)],occupied_eyes=[(145,78,172,104)])
        self.assertEqual([r.box for r in found],[neighbor.box])

    def test_frontal_only_switch_and_nms(self):
        gray = np.random.default_rng(8).integers(0,256,(240,320),dtype=np.uint8)
        profile = ProfileDetection((110,80,190,200),'LBP Profile R',(),1.5)
        with patch.object(self.model,'detectMultiScale',return_value=[(100,70,120,140)]), \
             patch.object(self.model,'pose_candidates',return_value=[profile]) as profiles:
            self.assertEqual(detect_faces(gray,self.model,'lbp',DetectorConfig()),[(100,70,220,210)])
            profiles.assert_called_once()
            profiles.reset_mock()
            self.assertEqual(detect_faces(gray,self.model,'lbp',DetectorConfig(enable_profile=False)),[(100,70,220,210)])
            profiles.assert_not_called()
        self.assertFalse(parse_args([]).frontal_only)
        self.assertTrue(parse_args(['--frontal-only']).frontal_only)

    def test_profile_is_not_rejected_for_missing_second_eye(self):
        image = np.random.default_rng(9).integers(40,210,(240,320,3),dtype=np.uint8)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        candidate = ProfileDetection((70,30,150,166),'LBP Profile R',((100,60,120,80),),1.8)
        analyzer = MaskDetector()
        with patch.object(analyzer.face,'detectMultiScale',return_value=[]), \
             patch.object(analyzer.face,'pose_candidates',return_value=[candidate]), \
             patch.object(analyzer,'haar') as haar, \
             patch.object(analyzer,'face_regions',return_value=[]):
            haar.detectMultiScale3.return_value = ([],[],[])
            results = analyzer.detect(image,gray)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0].source,'LBP Profile R')
        self.assertEqual(len(results[0].eyes),1)
        self.assertEqual((results[0].mask,results[0].glasses),('Unknown','Unknown'))

    def test_known_profile_refresh_uses_profile_roi_not_two_eyes(self):
        image = np.random.default_rng(12).integers(40,210,(240,320,3),dtype=np.uint8)
        analyzer = MaskDetector()
        candidate = ProfileDetection((70,30,150,166),'LBP Profile R',((100,60,120,80),),1.8)
        with patch.object(analyzer.face,'pose_candidates',return_value=[candidate]):
            prior = analyzer.profile_faces(image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))[0]
        detector = LiveMaskDetector(analyzer,clock=lambda: .1)
        detector.set_tracks([prior])
        detector.last_scan = detector.last_face_scan = 0.0
        with patch.object(analyzer,'profile_faces',return_value=[prior]) as scan, \
             patch.object(detector,'_find_eyes',side_effect=AssertionError('A profile must not need an eye pair')):
            results = detector.detect(image)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0].source,'LBP Profile R')
        self.assertIsNotNone(scan.call_args.args[2])

    def test_frontal_mask_and_hog_regressions_unchanged(self):
        path = ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg'
        if not path.is_file(): self.skipTest('Local dataset unavailable')
        frame,gray = preprocess(read_image(path),640,'lbp')
        enabled = MaskDetector().detect(frame,gray)
        disabled = MaskDetector(config=DetectorConfig(enable_profile=False)).detect(frame,gray)
        self.assertEqual([(r.box,r.mask) for r in enabled],[(r.box,r.mask) for r in disabled])
        self.assertEqual(enabled[0].mask,'Mask')

    def test_profile_can_return_to_frontal_on_next_scan(self):
        from maskdetection import FaceResult
        image = np.random.default_rng(15).integers(40,210,(240,320,3),dtype=np.uint8)
        analyzer = MaskDetector()
        previous = FaceResult((70,30,150,166),((100,60,120,80),),'Unknown','Unknown','LBP Profile R')
        frontal = FaceResult((42,20,153,131),(),'No mask','Unknown','LBP')
        detector = LiveMaskDetector(analyzer,clock=lambda:3.0)
        detector.set_tracks([previous])
        detector.last_scan = detector.last_face_scan = 0.0
        with patch.object(analyzer,'profile_faces',return_value=[previous]), \
             patch.object(analyzer,'face_regions',return_value=[]), \
             patch.object(analyzer,'detect',return_value=[frontal]):
            results = detector.detect(image)
        self.assertTrue(any(result.source == 'LBP' for result in results))

    @unittest.skipUnless((ARCHIVE_ROOT/'LBP mat ngang/FaceDet.py').is_file(),'Optional archived example unavailable')
    def test_legacy_example_is_safe_to_import_and_uses_main(self):
        spec = importlib.util.spec_from_file_location('profile_sample',ARCHIVE_ROOT/'LBP mat ngang/FaceDet.py')
        module = importlib.util.module_from_spec(spec)
        with patch('cv2.VideoCapture') as capture:
            spec.loader.exec_module(module)
            capture.assert_not_called()
        with patch('main.main',return_value=0) as execute:
            self.assertEqual(module.main(['--headless','--max-frames','3']),0)
            self.assertEqual(execute.call_args.args[0][:4],['--method','lbp','--source','0'])


if __name__ == '__main__': unittest.main()
