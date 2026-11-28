from dataclasses import replace
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from detectors import DetectorConfig, detect_faces, valid_face_box, suppress_boxes, face_texture
from helper import ROOT, ARCHIVE_ROOT, read_image
from maskdetection import MaskDetector, FaceResult
from realtime import LiveMaskDetector
from utils import draw_overlay, preprocess


class FalsePositiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = MaskDetector()

    def test_invalid_geometry_and_duplicate_boxes(self):
        self.assertFalse(valid_face_box((0,0,100,10),(240,320)))
        self.assertFalse(valid_face_box((-5,0,100,100),(240,320)))
        self.assertFalse(valid_face_box((5,5,20,20),(240,320)))
        self.assertEqual(suppress_boxes([(20,20,120,140),(20,20,120,140),(22,22,118,138),(180,20,280,140)]),
                         [(20,20,120,140),(180,20,280,140)])

    def test_hog_filters_native_low_scores(self):
        rectangle = Mock()
        rectangle.left.return_value=30; rectangle.top.return_value=30
        rectangle.right.return_value=99; rectangle.bottom.return_value=109
        second = Mock()
        second.left.return_value=130; second.top.return_value=30
        second.right.return_value=199; second.bottom.return_value=109
        class ScoredDetector:
            def run(self,gray,upsample,threshold):
                return [rectangle,second],[-.2,.8],[0,0]
        self.assertEqual(detect_faces(np.zeros((240,320),np.uint8),ScoredDetector(),'hog',DetectorConfig()),
                         [(130,30,200,110)])

    def test_flat_wall_never_triggers_eye_search(self):
        gray=np.full((240,320),140,np.uint8)
        self.assertFalse(face_texture(gray,(30,30,200,220)))
        fake=Mock()
        with patch.object(self.analyzer,'eye',fake):
            self.assertEqual(self.analyzer._eyes(gray,(30,30,200,220)),())
        fake.detectMultiScale.assert_not_called()
        self.assertEqual(LiveMaskDetector(self.analyzer)._find_eyes(gray),[])

    def test_walls_and_repeated_object_patterns_have_no_faces(self):
        wall=np.full((240,320,3),(90,140,190),np.uint8)
        gradient=np.repeat(np.tile(np.arange(320,dtype=np.float32)*.3+65,(240,1))[:,:,None],3,axis=2).astype(np.uint8)
        bricks=wall.copy()
        for y in range(0,240,30):
            cv2.line(bricks,(0,y),(319,y),(50,65,80),2)
            for x in range((y//30%2)*30,320,60):
                cv2.line(bricks,(x,y),(x,y+30),(50,65,80),2)
        for image in (wall,gradient,bricks):
            self.assertEqual(self.analyzer.detect(image),[])
            self.assertEqual(LiveMaskDetector(self.analyzer).detect(image),[])

    def test_overlay_only_draws_orange_face_even_with_eye_detections(self):
        frame=np.zeros((200,300,3),np.uint8)
        result=FaceResult((20,30,140,180),((40,60,60,80),(200,70,220,90),(50,150,70,170)),
                          'Mask','Unknown','Eyes')
        for mask in ('Mask', 'No mask', 'Unknown'):
            with self.subTest(mask=mask):
                frame.fill(0)
                draw_overlay(frame,[result.box],'hog',None,[replace(result, mask=mask)])
                self.assertFalse(frame[60:80,40:60].any())
                self.assertFalse(frame[65:100,190:230].any())
                self.assertFalse(frame[145:175,45:75].any())
                self.assertTupleEqual(tuple(frame[30,80]), (0,100,255))

    def test_positive_mask_acquisition_uses_bounded_eye_rois(self):
        path=ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg'
        if not path.exists(): self.skipTest('Local dataset unavailable')
        frame,_=preprocess(read_image(path),640,'lbp')
        shapes=[]
        class SpyCascade:
            def __init__(self,cascade): self.cascade=cascade
            def detectMultiScale(self,image,*args,**kwargs):
                shapes.append(image.shape)
                return self.cascade.detectMultiScale(image,*args,**kwargs)
        with patch.object(self.analyzer,'eye',SpyCascade(self.analyzer.eye)), \
             patch.object(self.analyzer,'plain_eye',SpyCascade(self.analyzer.plain_eye)):
            results=self.analyzer.detect(frame)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0].mask,'Mask')
        self.assertTrue(shapes)
        self.assertNotIn(frame.shape[:2],shapes)


if __name__=='__main__': unittest.main()
