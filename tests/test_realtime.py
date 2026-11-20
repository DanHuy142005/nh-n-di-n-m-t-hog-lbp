from threading import Event
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from helper import ROOT, ARCHIVE_ROOT, read_image
from maskdetection import FaceResult, MaskDetector
from realtime import FlowTracker, LiveMaskDetector, WebcamDetector, live_mask_comparison
from utils import draw_overlay, preprocess


class RealtimeTests(unittest.TestCase):
    @staticmethod
    def _tracking_scene():
        random = np.random.default_rng(17)
        frame = np.zeros((240,320,3),np.uint8)
        frame[45:195,70:190] = random.integers(0,256,(150,120,3),dtype=np.uint8)
        result = FaceResult((70,45,190,195),((85,70,105,90),(150,70,170,90)),
                            'Mask','Unknown','Eyes')
        return frame,result

    def test_overlay_has_no_text_or_label_background(self):
        frame = np.zeros((240,320,3),np.uint8)
        result = FaceResult((80,60,200,200),((100,90,120,110),(160,90,180,110)),
                            'Mask','Glasses?','Eyes')
        with patch('cv2.putText') as text:
            draw_overlay(frame,[result.box],'lbp',30,[result])
            text.assert_not_called()
        self.assertFalse(frame[:55].any())
        self.assertFalse(frame[65:85,90:190].any())
        self.assertTrue(frame[60,80].any())

    def test_flow_follows_motion_and_drops_lost_or_expired_faces(self):
        random = np.random.default_rng(17)
        frame = np.zeros((180,220,3),np.uint8)
        frame[35:145,50:140] = random.integers(0,256,(110,90,3),dtype=np.uint8)
        result = FaceResult((50,35,140,145),((60,55,80,75),(105,55,125,75)),
                            'Mask','Unknown','Eyes')
        tracker = FlowTracker()
        tracker.reset(frame,[result],1.0)
        moved = cv2.warpAffine(frame,np.float32([[1,0,8],[0,1,5]]),(220,180))
        results = tracker.update(moved,1.03)
        self.assertEqual(len(results),1)
        np.testing.assert_allclose(results[0].box,(58,40,148,150),atol=1)
        self.assertEqual(tracker.update(np.zeros_like(frame),1.06),[])
        tracker.reset(frame,[result],1.0)
        self.assertEqual(tracker.update(frame,1.8),[])

    def test_masked_face_stays_visible_through_six_seconds_without_redetection(self):
        path = ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg'
        if not path.is_file():
            self.skipTest('Local dataset unavailable')
        frame,_ = preprocess(read_image(path),320,'lbp')
        detected = MaskDetector().detect(frame)
        self.assertEqual(len(detected),1)
        tracker = FlowTracker()
        tracker.reset(frame,detected,0.0)
        for i in range(1,181):
            now = i/30
            # Repeated negative cascade updates must not erase a visually
            # verified face, or expire it merely because 0.65 s has elapsed.
            results = tracker.update(frame,now)
            if i%4 == 0:
                results = tracker.correct(frame,[],now,frame,now)
            self.assertEqual(len(results),1,f'Face disappeared on frame {i}')
            self.assertEqual(results[0].mask,'Mask')
        self.assertEqual(tracker.update(np.zeros_like(frame),6.04),[])

    def test_upper_face_template_recovers_when_flow_features_drop(self):
        frame,result = self._tracking_scene()
        tracker = FlowTracker()
        tracker.reset(frame,[result],0.0)
        with patch.object(tracker,'_flow',return_value=(None,None)):
            for i in range(1,10):
                tracked = tracker.update(frame,i/30)
                self.assertEqual(len(tracked),1)
                np.testing.assert_allclose(tracked[0].box,result.box,atol=1)

    def test_noisy_detections_correct_gently_without_clearing_track(self):
        frame,result = self._tracking_scene()
        tracker = FlowTracker()
        tracker.reset(frame,[result],0.0)
        last_box = np.array(result.box)
        for i,offset in enumerate((6,-6,5,-5,7,-7,4,-4),1):
            now = i/30
            tracker.update(frame,now)
            noisy = replace(result,box=tuple(v+offset for v in result.box))
            results = tracker.correct(frame,[noisy],now,frame,now)
            self.assertEqual(len(results),1)
            box = np.array(results[0].box)
            self.assertLessEqual(np.max(np.abs(box-last_box)),3)
            last_box = box

    def test_delayed_result_does_not_rewind_motion_or_revive_a_departed_face(self):
        frame,result = self._tracking_scene()
        tracker = FlowTracker()
        tracker.reset(frame,[result],0.0)
        moved = cv2.warpAffine(frame,np.float32([[1,0,12],[0,1,7]]),(320,240))
        tracker.update(moved,.20)
        results = tracker.correct(frame,[result],0.0,moved,.20)
        self.assertEqual(len(results),1)
        np.testing.assert_allclose(results[0].box,(82,52,202,202),atol=2)
        empty = np.zeros_like(frame)
        self.assertEqual(tracker.update(empty,.23),[])
        self.assertEqual(tracker.correct(frame,[result],.20,empty,.24),[])

    def test_detection_of_one_person_does_not_erase_the_other(self):
        frame,result = self._tracking_scene()
        second = replace(result,box=(210,45,310,195),eyes=())
        frame[45:195,210:310] = np.random.default_rng(8).integers(0,256,(150,100,3),dtype=np.uint8)
        tracker = FlowTracker()
        tracker.reset(frame,[result,second],0.0)
        tracker.update(frame,.03)
        results = tracker.correct(frame,[result],.0,frame,.03)
        self.assertEqual(len(results),2)

    def test_mask_comparison_under_lighting_and_hair(self):
        face = np.full((180,160,3),(95,145,195),np.uint8)
        face[:45] = (15,20,25)
        for color in ((240,240,240),(180,145,90),(12,12,12)):
            masked = face.copy()
            masked[95:] = color
            for brightness in (.6,1.0):
                dimmed = np.clip(masked.astype(np.float32)*brightness,0,255).astype(np.uint8)
                self.assertEqual(live_mask_comparison(dimmed)[0],'Mask')
        self.assertEqual(live_mask_comparison(np.full_like(face,120))[0],'Unknown')

    def test_real_eye_acquisition_and_mask_transition(self):
        path = ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg'
        if not path.is_file():
            self.skipTest('Local dataset unavailable')
        clock = lambda: 0.0
        detector = LiveMaskDetector(MaskDetector(),clock=clock)
        frame,_ = preprocess(read_image(path),640,'lbp')
        results = detector.detect(frame)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0].mask,'No mask')
        x1,y1,x2,y2 = results[0].box
        # Once acquired, the covered person must remain detectable from eyes
        # even when no frontal-face scan is allowed during this transition.
        with patch.object(detector.analyzer,'detect',side_effect=AssertionError('Unexpected full-face scan')):
            for color in ((240,240,240),(180,145,90),(12,12,12)):
                masked = frame.copy()
                masked[y1+round((y2-y1)*.51):y2,x1:x2] = color
                for _ in range(3):
                    results = detector.detect(masked)
                self.assertEqual(len(results),1)
                self.assertEqual(results[0].mask,'Mask')
                self.assertEqual(len(results[0].eyes),2)
        # A person can also start with a mask already on, without a known face.
        masked_frame,_ = preprocess(read_image(ARCHIVE_ROOT/'Dataset/withmask/with_mask_30_count_1.jpg'),640,'lbp')
        acquired = LiveMaskDetector(MaskDetector()).detect(masked_frame)
        self.assertTrue(any(result.mask == 'Mask' and len(result.eyes) == 2 for result in acquired))

    def test_slow_detector_does_not_block_and_pending_frame_is_replaced(self):
        started,release,latest = Event(),Event(),Event()
        seen = []
        class SlowDetector:
            def __init__(self,*args):
                pass
            def detect(self,frame):
                seen.append(int(frame[0,0,0]))
                if len(seen) == 1:
                    started.set()
                    if not release.wait(2):
                        raise RuntimeError('Test worker not released')
                else:
                    latest.set()
                return []
        now = [0.0]
        with patch('realtime.LiveMaskDetector',SlowDetector):
            worker = WebcamDetector(None,clock=lambda:now[0])
            try:
                worker.process(np.full((80,100,3),7,np.uint8))
                self.assertTrue(started.wait(1))
                now[0] = .1
                worker.process(np.full((80,100,3),22,np.uint8))
                now[0] = .2
                worker.process(np.full((80,100,3),33,np.uint8))
                # Both UI calls returned while detection was still blocked.
                self.assertFalse(release.is_set())
                release.set()
                self.assertTrue(latest.wait(1))
                self.assertEqual(seen[:2],[7,33])
            finally:
                release.set()
                worker.close()
            self.assertFalse(worker.thread.is_alive())

    def test_worker_errors_propagate_and_worker_stops(self):
        class BrokenDetector:
            def __init__(self,*args):
                pass
            def detect(self,frame):
                raise ValueError('failed scan')
        with patch('realtime.LiveMaskDetector',BrokenDetector):
            worker = WebcamDetector(None)
            try:
                worker.process(np.zeros((60,80,3),np.uint8))
                worker.thread.join(timeout=1)
                with self.assertRaisesRegex(RuntimeError,'failed scan'):
                    worker.process(np.zeros((60,80,3),np.uint8))
            finally:
                worker.close()

    def test_unknown_mask_does_not_keep_old_state_indefinitely(self):
        frame = np.random.default_rng(4).integers(40,180,(180,180,3),dtype=np.uint8)
        pair = ((45,50,65,70),(105,50,125,70))
        now = [0.0]
        detector = LiveMaskDetector(None,clock=lambda:now[0])
        detector.set_tracks([FaceResult((18,4,152,160),pair,'Mask','Unknown','Eyes')])
        detector.last_scan = detector.last_face_scan = 0.0
        with patch.object(detector,'_find_eyes',return_value=[pair]), \
             patch('realtime.glasses_detection',return_value='Unknown'), \
             patch('realtime.live_mask_comparison',return_value=('Mask',.1)):
            self.assertEqual(detector.detect(frame)[0].mask,'Mask')
        now[0] = .1
        with patch.object(detector,'_find_eyes',return_value=[pair]), \
             patch('realtime.glasses_detection',return_value='Unknown'), \
             patch('realtime.live_mask_comparison',return_value=('Unknown',None)):
            self.assertEqual(detector.detect(frame)[0].mask,'Mask')
            now[0] = .6
            self.assertEqual(detector.detect(frame)[0].mask,'Unknown')



if __name__ == '__main__':
    unittest.main()
