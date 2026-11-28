import contextlib
import io
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from detectors import DetectorConfig, detect_faces, load_detector
from helper import ROOT, ARCHIVE_ROOT, read_image
from HOG.detector import ObjectDetector
from main import main, parse_args
from maskdetection import MaskDetector
from realtime import LiveMaskDetector
from utils import preprocess


class HOGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import dlib
        except ImportError:
            raise unittest.SkipTest('Install requirements.txt for real HOG tests')
        cls.dlib = dlib
        cls.detector = load_detector('hog',ROOT/'models/lbpcascade_frontalface.xml')

    def test_cli_defaults_and_threshold_validation(self):
        args = parse_args(['--method','hog'])
        self.assertEqual((args.method,args.upsample,args.hog_threshold),('hog',0,.15))
        for invalid in ('nan','inf','-inf'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--hog-threshold='+invalid])

    @unittest.skipUnless((ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg').is_file(),'Optional archived fixture unavailable')
    def test_real_hog_matches_native_webcam_example(self):
        frame,_ = preprocess(read_image(ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg'),640,'hog')
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        native = self.dlib.get_frontal_face_detector()
        expected = [(r.left(),r.top(),r.right()+1,r.bottom()+1) for r in native(rgb)]
        actual = detect_faces(gray,self.detector,'hog',DetectorConfig(hog_threshold=0),frame=frame)
        self.assertTrue(actual)
        self.assertEqual(actual,expected)

    def test_bgr_to_rgb_and_native_score_threshold(self):
        frame = np.zeros((120,140,3),np.uint8)
        frame[:,:,0] = 20; frame[:,:,2] = 180
        captured = []
        rectangle = self.dlib.rectangle(20,20,99,99)
        class Capture:
            def run(self,image,upsample,threshold):
                captured.append((image.copy(),upsample,threshold))
                return [rectangle],[.2],[0]
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(gray,Capture(),'hog',DetectorConfig(hog_threshold=.3),frame=frame)
        self.assertEqual(boxes,[])
        np.testing.assert_array_equal(captured[0][0],cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))

    @unittest.skipUnless((ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg').is_file(),'Optional archived fixture unavailable')
    def test_sample_predict_keeps_inclusive_coordinates(self):
        frame,_ = preprocess(read_image(ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg'),640,'hog')
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        rectangles = self.detector(rgb)
        self.assertEqual(self.detector.predict(rgb),[(r.left(),r.top(),r.right(),r.bottom()) for r in rectangles])

    def test_real_hog_rejects_flat_and_repeated_backgrounds(self):
        wall = np.full((240,320,3),145,np.uint8)
        pattern = wall.copy()
        for y in range(0,240,30):
            cv2.line(pattern,(0,y),(319,y),(45,45,45),2)
            for x in range((y//30%2)*30,320,60):
                cv2.line(pattern,(x,y),(x,y+30),(45,45,45),2)
        for frame in (wall,pattern):
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            self.assertEqual(detect_faces(gray,self.detector,'hog',DetectorConfig(),frame=frame),[])

    @unittest.skipUnless((ARCHIVE_ROOT/'HOG/thieves.svm').is_file(),'Optional archived fixture unavailable')
    def test_custom_svm_loads_from_vietnamese_directory(self):
        detector = ObjectDetector(loadPath=ARCHIVE_ROOT/'HOG/thieves.svm')
        rectangles,scores,indices = detector.run(np.zeros((200,200,3),np.uint8),0,0)
        self.assertEqual(len(rectangles),len(scores))
        self.assertEqual(len(rectangles),len(indices))
        with self.assertRaisesRegex(RuntimeError,'not found'):
            ObjectDetector(loadPath=ROOT/'HOG/missing.svm')

    @unittest.skipUnless((ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg').is_file(),'Optional archived fixture unavailable')
    def test_hog_is_used_on_first_live_scan_and_masks_remain_supported(self):
        analyzer = MaskDetector('hog',DetectorConfig())
        frame,_ = preprocess(read_image(ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg'),640,'hog')
        with patch.object(analyzer,'detect',wraps=analyzer.detect) as scan:
            results = LiveMaskDetector(analyzer).detect(frame)
            scan.assert_called_once()
        self.assertTrue(any(result.source == 'HOG' for result in results))
        masked,_ = preprocess(read_image(ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg'),640,'hog')
        results = LiveMaskDetector(analyzer).detect(masked)
        self.assertTrue(any(result.mask == 'Mask' for result in results))

    def test_hog_image_cli_and_video_roundtrip(self):
        if (ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg').is_file():
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--method','hog','--source',str(ARCHIVE_ROOT/'Dataset/withoutmask/without_mask_100_count_1.jpg'),
                                       '--headless']),0)
        with tempfile.TemporaryDirectory() as tmp:
            source,output = Path(tmp)/'source.avi',Path(tmp)/'output.avi'
            writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),12,(160,120))
            self.assertTrue(writer.isOpened())
            for _ in range(3): writer.write(np.zeros((120,160,3),np.uint8))
            writer.release()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--method','hog','--source',str(source),'--output',str(output),
                                       '--resize-width','160','--headless']),0)
            capture = cv2.VideoCapture(str(output))
            try:
                self.assertEqual(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)),3)
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()

    @unittest.skipUnless((ARCHIVE_ROOT/'HOG/opencv_webcam_face_detection.py').is_file(),'Optional archived fixture unavailable')
    def test_sample_launcher_is_safe_to_import_and_routes_to_hog(self):
        spec = importlib.util.spec_from_file_location('hog_sample',ARCHIVE_ROOT/'HOG/opencv_webcam_face_detection.py')
        module = importlib.util.module_from_spec(spec)
        with patch('cv2.VideoCapture') as capture:
            spec.loader.exec_module(module)
            capture.assert_not_called()
        with patch('main.main',return_value=0) as execute:
            self.assertEqual(module.main(['--headless','--max-frames','5']),0)
            self.assertEqual(execute.call_args.args[0][:4],['--method','hog','--source','0'])


if __name__ == '__main__': unittest.main()
