from dataclasses import replace
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

from detectors import (LBP_ANGLES, DetectorConfig, ProfileDetection, aligned_face,
                       load_detector, mapped_box, rotated_view, suppress_poses)
from helper import ROOT, ARCHIVE_ROOT, read_image
from maskdetection import FaceResult, MaskDetector
from realtime import FlowTracker, LiveMaskDetector, FaceOnlyAnalyzer
from utils import draw_overlay, upright_face_box


class RotationTests(unittest.TestCase):
    @staticmethod
    def _rolled_face(angle):
        quad = np.float32([[110,70],[230,70],[230,250],[110,250]])
        matrix = cv2.getRotationMatrix2D((170,160),angle,1.)
        points = quad @ matrix[:,:2].T+matrix[:,2]
        box = tuple(np.r_[np.floor(points.min(axis=0)),np.ceil(points.max(axis=0))].astype(int))
        return FaceResult(box,(),'Unknown','Unknown','LBP Rotated',None,-angle,tuple(map(tuple,points)))

    def test_lbp_draws_the_same_upright_square_at_every_head_angle(self):
        for angle in (-45,-30,-15,0,15,30,45):
            result = self._rolled_face(angle)
            visible = upright_face_box(result.box,'lbp',result.quad)
            self.assertEqual(visible,(80,70,260,250),angle)
            frame = np.zeros((360,360,3),np.uint8)
            draw_overlay(frame,[result.box],'lbp',None,[result])
            self.assertTrue(frame[70,80].any())
            self.assertTrue(frame[70,259].any())
            self.assertTrue(frame[249,80].any())
            self.assertTrue(frame[249,259].any())
            self.assertFalse(frame[90:230,100:240].any())

    def test_lbp_smoothing_keeps_the_head_area_when_roll_changes(self):
        old=self._rolled_face(45)
        for angle in (-45,-30,0,30,45):
            new=self._rolled_face(angle)
            for _ in range(5):
                old=FlowTracker._smooth(old,new,(360,360))
                self.assertAlmostEqual(abs(cv2.contourArea(np.float32(old.quad))),120*180,delta=2)
                points=np.float32(old.quad)
                self.assertAlmostEqual(np.linalg.norm(points[1]-points[0]),120,places=3)
                self.assertAlmostEqual(np.linalg.norm(points[3]-points[0]),180,places=3)

    def test_lbp_square_stays_upright_without_rotation_metadata(self):
        self.assertEqual(upright_face_box((110,70,230,250),'lbp'),(80,70,260,250))
        self.assertEqual(upright_face_box((110,70,230,250),'hog'),(110,70,230,250))

    def test_lbp_outline_edges_are_antialiased(self):
        result=self._rolled_face(15)
        frame=np.zeros((360,360,3),np.uint8)
        draw_overlay(frame,[result.box],'lbp',None,[result])
        self.assertTrue(((frame[:,:,2]>0)&(frame[:,:,2]<255)).any())

    def test_hog_roll_keeps_an_upright_box_with_intrinsic_head_dimensions(self):
        result=self._rolled_face(45)
        frame=np.zeros((360,360,3),np.uint8)
        draw_overlay(frame,[result.box],'hog',None,[result])
        self.assertEqual(upright_face_box(result.box,'hog',result.quad),(110,70,230,250))
        self.assertTrue(frame[70,110].any())
        a,b,c,d=result.box
        self.assertFalse(frame[b,a].any())

    def test_faces_only_lbp_retains_the_rotated_face_corners(self):
        result=self._rolled_face(30)
        pose=ProfileDetection(result.box,'LBP Rotated',(),1.,result.angle,result.quad)
        analyzer=FaceOnlyAnalyzer('lbp',DetectorConfig())
        with patch.object(analyzer.face,'detectMultiScale',return_value=[]), \
             patch.object(analyzer.face,'pose_candidates',return_value=[pose]):
            found=analyzer.detect(np.zeros((360,360,3),np.uint8))
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].quad,result.quad)
        self.assertEqual(found[0].angle,result.angle)

    def test_inverse_maps_four_corners_at_every_angle(self):
        image = np.zeros((210,320),np.uint8)
        original = np.float32([[105,55],[185,55],[185,155],[105,155]])
        for angle in LBP_ANGLES:
            with self.subTest(angle=angle):
                view,matrix = rotated_view(image,angle)
                transformed = original @ matrix[:,:2].T + matrix[:,2]
                recovered = transformed @ cv2.invertAffineTransform(matrix)[:,:2].T + cv2.invertAffineTransform(matrix)[:,2]
                np.testing.assert_allclose(recovered,original,atol=1e-4)
                box = (view.shape[1]/2-25,view.shape[0]/2-40,
                       view.shape[1]/2+25,view.shape[0]/2+40)
                mapped,quad = mapped_box(box,cv2.invertAffineTransform(matrix),image.shape)
                quad = np.float32(quad)
                np.testing.assert_array_equal(mapped,(*np.floor(quad.min(axis=0)).astype(int),
                                                       *np.ceil(quad.max(axis=0)).astype(int)))

    def test_rotation_padding_rejected_and_small_edge_clip_allowed(self):
        identity = np.float64([[1,0,0],[0,1,0]])
        self.assertIsNone(mapped_box((-60,30,40,130),identity,(200,300)))
        result = mapped_box((-2,30,98,130),identity,(200,300))
        self.assertEqual(result[0],(0,30,98,130))

    def test_rotation_recovers_color_crop_for_attributes(self):
        frame = np.full((120,90,3),(95,145,195),np.uint8)
        frame[65:] = (240,240,240)
        rotated,matrix = rotated_view(frame,30)
        quad = np.float32([[0,0],[90,0],[90,120],[0,120]]) @ matrix[:,:2].T+matrix[:,2]
        crop,eyes = aligned_face(rotated,quad,())
        self.assertEqual(crop.shape,frame.shape)
        self.assertLess(float(np.abs(crop[5:-5,5:-5].astype(float)-frame[5:-5,5:-5]).mean()),2)
        self.assertEqual(eyes,())

    def test_score_nms_preserves_neighbors_and_prefers_eye_pair(self):
        profile = ProfileDetection((20,20,130,180),'LBP Profile R',((60,50,80,70),),3)
        frontal = ProfileDetection((25,30,135,185),'LBP Rotated',((50,50,70,70),(90,50,110,70)),1,30)
        neighbor = replace(profile,box=(180,20,290,180))
        self.assertEqual(suppress_poses([profile,frontal,neighbor]),[frontal,neighbor])

    def test_roi_resize_and_nonzero_angle_coordinates(self):
        detector = load_detector('lbp',ROOT/'models/lbpcascade_frontalface.xml')
        gray = np.random.default_rng(45).integers(0,256,(600,1000),dtype=np.uint8)
        region = (100,80,800,500)
        small = cv2.resize(gray[80:500,100:800],(400,240))
        view,forward = rotated_view(small,30)
        x,y,w,h = view.shape[1]//2-35,view.shape[0]//2-40,70,80
        native = Mock()
        native.detectMultiScale3.return_value = ([(x,y,w,h)],[],[2.0])
        pair = ((x+12,y+20,x+27,y+35),(x+40,y+20,x+55,y+35))
        with patch.object(detector,'frontal',native), \
             patch.object(detector,'profile_candidates',return_value=[]), \
             patch.object(detector,'_eye_pair',return_value=pair):
            found = detector.pose_candidates(gray,DetectorConfig(),region,angles=(30,))
        self.assertEqual(len(found),1)
        inverse = cv2.invertAffineTransform(forward)
        inverse[0] /= 400/700
        inverse[1] /= 240/420
        inverse[:,2] += (100,80)
        expected,quad = mapped_box((x,y,x+w,y+h),inverse,gray.shape)
        self.assertEqual(found[0].box,expected)
        np.testing.assert_allclose(found[0].quad,quad)
        self.assertEqual(found[0].angle,30)

    def test_worker_remembers_angle_and_schedules_all_acquisition_angles(self):
        frame = np.random.default_rng(33).integers(40,210,(240,320,3),dtype=np.uint8)
        analyzer = MaskDetector()
        previous = FaceResult((50,30,180,190),(),'Unknown','Unknown','LBP Rotated',None,30)
        worker = LiveMaskDetector(analyzer,clock=lambda:.1)
        worker.set_tracks([previous])
        worker.last_scan = worker.last_face_scan = 0.
        with patch.object(analyzer,'profile_faces',return_value=[previous]) as scan:
            worker.detect(frame)
        self.assertEqual(scan.call_args.kwargs['angles'],(30,))
        worker = LiveMaskDetector(analyzer,clock=lambda:10.)
        seen = []
        with patch.object(analyzer,'face_regions',return_value=[]), \
             patch.object(analyzer,'detect',side_effect=lambda f,pose_angles:seen.extend(pose_angles) or []):
            for _ in range(3):
                worker.last_scan = -float('inf')
                worker.detect(frame)
        self.assertEqual(set(seen),set(LBP_ANGLES))

    def test_mirrored_profile_rotation_and_roi_are_composed(self):
        detector = load_detector('lbp',ROOT/'models/lbpcascade_frontalface.xml')
        gray = np.random.default_rng(46).integers(0,256,(400,500),dtype=np.uint8)
        roi = (70,40,390,340)
        view,matrix = rotated_view(gray[40:340,70:390],-30)
        x,y,w,h = view.shape[1]//2-20,view.shape[0]//2-34,40,68
        profile,frontal = Mock(),Mock()
        frontal.detectMultiScale3.return_value = ([],[],[])
        profile.detectMultiScale3.side_effect = [([],[],[]),([(x,y,w,h)],[],[1.8])]
        def eye(image,box):
            a,b,c,d = box
            return ((a+10,b+15,a+25,b+30),)
        with patch.object(detector,'frontal',frontal), \
             patch.object(detector,'profile',profile), \
             patch.object(detector,'_profile_eyes',side_effect=eye):
            found = detector.pose_candidates(gray,DetectorConfig(),roi,angles=(-30,))
        inverse = cv2.invertAffineTransform(matrix)
        inverse[:,2] += (70,40)
        flipped_x = view.shape[1]-x-w
        expected,_ = mapped_box((flipped_x,y,flipped_x+w,y+h),inverse,gray.shape)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].source,'LBP Profile L')
        self.assertEqual(found[0].box,expected)

    def test_tracking_does_not_repeatedly_enclose_rotated_box(self):
        result = FaceResult((80,60,180,200),(),'Unknown','Unknown','LBP Rotated',None,0,
                            ((80,60),(180,60),(180,200),(80,200)))
        moved = result
        matrix = cv2.getRotationMatrix2D((130,130),1,1)
        for _ in range(45):
            moved = FlowTracker._move(moved,matrix,(400,400))
        expected = FlowTracker._move(result,cv2.getRotationMatrix2D((130,130),45,1),(400,400))
        np.testing.assert_allclose(moved.box,expected.box,atol=1)
        self.assertAlmostEqual(moved.angle,-45,places=4)

    def test_real_cascades_find_tilted_faces_mask_and_glasses(self):
        files = [('Dataset/withoutmask/without_mask_100_count_1.jpg','No mask'),
                 ('Dataset/withmask/with_mask_76_count_1.jpg','Mask')]
        if any(not (ARCHIVE_ROOT/p).exists() for p,_ in files):
            self.skipTest('Local example images unavailable')
        analyzer = MaskDetector()
        frontal = MaskDetector(config=DetectorConfig(enable_profile=False))
        for file,state in files:
            image = read_image(ARCHIVE_ROOT/file)
            image = cv2.resize(image,(320,round(image.shape[0]*320/image.shape[1])))
            original = frontal.detect(image)[0].box
            for angle in (15,-15,30,-30,45,-45):
                with self.subTest(file=file,angle=angle):
                    rotated,matrix = rotated_view(image,angle)
                    expected,_ = mapped_box(original,matrix,rotated.shape)
                    found = analyzer.detect(rotated)
                    self.assertEqual(len(found),1)
                    self.assertEqual(found[0].mask,state)
                    if state == 'Mask':
                        self.assertEqual(found[0].glasses,'Glasses?')
                    a,b = found[0].box,expected
                    intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                    area = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
                    self.assertGreater(intersection/max(1,area),.45)


if __name__ == '__main__':
    unittest.main()
