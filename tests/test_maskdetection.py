import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from helper import ROOT, ARCHIVE_ROOT, VideoPaths, get_file_names, read_image, write_image
from main import parse_args, run
from maskdetection import MaskDetector, eye_pairs, glasses_detection, oronasal_eye_region_comparison


class MaskDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = MaskDetector()

    def test_mask_skin_comparison_and_unknown(self):
        face = np.full((180, 160, 3), (95, 145, 195), np.uint8)
        self.assertEqual(oronasal_eye_region_comparison(face)[0], "No mask")
        for color in ((240, 240, 240), (180, 140, 60), (10, 10, 10)):
            masked = face.copy()
            masked[95:] = color
            self.assertEqual(oronasal_eye_region_comparison(masked)[0], "Mask")
        self.assertEqual(oronasal_eye_region_comparison(np.full_like(face, 120))[0], "Unknown")
        self.assertEqual(oronasal_eye_region_comparison(face[:20, :20])[0], "Unknown")

    def test_eye_geometry_rejects_cross_face_pairs(self):
        left = (20, 30, 40, 50)
        right = (65, 31, 85, 51)
        self.assertEqual(len(eye_pairs([left, right])), 1)
        for bad in ((22, 32, 42, 52), (65, 70, 85, 90), (190, 30, 210, 50), (65, 30, 110, 75)):
            self.assertEqual(eye_pairs([left, bad]), [])

    def test_eyes_are_not_automatically_glasses(self):
        face = np.full((180, 160, 3), (95, 145, 195), np.uint8)
        eyes = ((25, 50, 50, 75), (105, 50, 130, 75))
        self.assertNotEqual(glasses_detection(face, eyes), "Glasses?")
        self.assertEqual(glasses_detection(face, ()), "Unknown")
        self.assertEqual(self.detector.detect(np.zeros((120, 160, 3), np.uint8)), [])

    def test_mask_seam_is_not_a_glasses_bridge(self):
        face = np.full((240,240,3),(100,150,200),np.uint8)
        eyes = ((53,63,87,97),(153,63,187,97))
        seam = np.array([[0,120],[72,119],[120,103],[169,119],[239,120],[239,239],[0,239]])
        cv2.fillConvexPoly(face,seam,(225,229,231))
        self.assertNotEqual(glasses_detection(face,eyes),"Glasses?")

        cv2.ellipse(face,(70,80),(42,31),0,0,360,(35,35,35),3)
        cv2.ellipse(face,(170,80),(42,31),0,0,360,(35,35,35),3)
        cv2.line(face,(110,78),(130,78),(35,35,35),3)
        self.assertEqual(glasses_detection(face,eyes),"Glasses?")

    def test_dim_glasses_with_no_eye_pair_or_visible_bridge(self):
        face = np.full((240,240,3),(82,92,102),np.uint8)
        cv2.ellipse(face,(68,106),(39,27),0,0,360,(64,74,84),2,cv2.LINE_AA)
        self.assertEqual(glasses_detection(face,()),"Unknown")
        cv2.ellipse(face,(173,104),(37,25),0,0,360,(64,74,84),2,cv2.LINE_AA)
        self.assertEqual(glasses_detection(face,()),"Glasses?")
        self.assertEqual(glasses_detection(face,((49,86,85,123),)),"Glasses?")

    def test_unicode_image_io_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "Ảnh kiểm thử"
            directory.mkdir()
            image = np.full((80, 100, 3), (95, 145, 195), np.uint8)
            path = directory / "with_mask_42_count_2.PNG"
            write_image(path, image)
            self.assertTrue(np.array_equal(read_image(path), image))
            record = get_file_names(directory)[0]
            self.assertEqual((record.masked, record.image_id, record.faces), (True, "42", 2))
            (directory / 'broken.jpg').write_bytes(b'bad')
            with self.assertRaisesRegex(RuntimeError, 'Invalid image'):
                read_image(directory / 'broken.jpg')

    def test_real_mask_face_recovery_and_glasses(self):
        path = ARCHIVE_ROOT / 'Dataset/withmask/with_mask_76_count_1.jpg'
        if not path.exists():
            self.skipTest('Local dataset unavailable')
        from utils import preprocess
        frame, gray = preprocess(read_image(path), 640, 'lbp')
        results = self.detector.detect(frame, gray)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].mask, 'Mask')
        self.assertEqual(len(results[0].eyes), 2)
        self.assertEqual(results[0].glasses, 'Glasses?')
        for result in results:
            x1,y1,x2,y2 = result.box
            self.assertTrue(0 <= x1 < x2 <= frame.shape[1])
            self.assertTrue(0 <= y1 < y2 <= frame.shape[0])

    def test_false_face_proposal_does_not_block_mask_recovery(self):
        path = ARCHIVE_ROOT / 'Dataset/withmask/with_mask_30_count_1.jpg'
        if not path.exists():
            self.skipTest('Local dataset unavailable')
        from utils import preprocess
        frame, gray = preprocess(read_image(path), 640, 'lbp')
        results = self.detector.detect(frame, gray)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, 'Eyes')
        self.assertEqual(results[0].mask, 'Mask')

    def test_headless_image_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            image = np.zeros((90, 120, 3), np.uint8)
            source = directory / 'with_mask_7_count_2.png'
            write_image(source, image)
            output = directory / 'result.png'
            with patch('cv2.imshow') as show, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(parse_args(['--source', str(source), '--headless', '--output', str(output)])), 0)
                show.assert_not_called()
            self.assertTrue(output.is_file())

    def test_unicode_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'Ảnh và video'
            directory.mkdir()
            source = directory / 'đầu_vào.avi'
            output = directory / 'kết_quả.avi'
            staging = VideoPaths()
            writer = cv2.VideoWriter(str(staging.output(source)), cv2.VideoWriter_fourcc(*'MJPG'), 10, (160,120))
            self.assertTrue(writer.isOpened())
            for _ in range(3):
                writer.write(np.zeros((120,160,3),np.uint8))
            writer.release()
            staging.close()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(parse_args(['--source',str(source),'--output',str(output),
                                                '--headless','--resize-width','160'])),0)
            staging = VideoPaths()
            capture = cv2.VideoCapture(staging.source(str(output)))
            try:
                count = 0
                while True:
                    ret, frame = capture.read()
                    if not ret:
                        break
                    count += 1
                    self.assertEqual(frame.shape[:2], (120,160))
                self.assertEqual(count,3)
            finally:
                capture.release()
                staging.close()


if __name__ == '__main__':
    unittest.main()
