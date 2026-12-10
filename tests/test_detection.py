import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from detectors import DetectorConfig, detect_faces, load_detector
from main import parse_args, resolve_source, validate_output, create_writer, run, main
from maskdetection import FaceResult
from utils import FPSMeter, preprocess, draw_overlay

ROOT = Path(__file__).resolve().parents[1]

class DetectionTests(unittest.TestCase):
    def test_video_labels_follow_the_lower_edge_of_the_orange_boxes(self):
        image = np.zeros((160,320,3),np.uint8)
        boxes = [(12,28,60,90),(100,28,148,90),(260,100,314,159)]
        results = [FaceResult(box,(),mask,glasses,'HOG') for box,(mask,glasses) in zip(boxes,[
            ('No mask','No glasses?'),('Mask','Glasses?'),('No mask','Glasses?')])]
        with patch('cv2.putText') as text:
            draw_overlay(image,boxes,'hog',None,results,show_labels=True)
        labels = [(call.args[1],call.args[2]) for call in text.call_args_list]
        self.assertEqual([label for label,_ in labels],['normal','mask','glasses'])
        self.assertTrue(all(position[1]>boxes[i][3] for i,(_,position) in enumerate(labels[:2])))
        self.assertLess(labels[2][1][1],image.shape[0])

    def test_cli(self):
        args = parse_args([])
        self.assertEqual((args.source, args.method, args.resize_width), ('0','hog',640))
        self.assertEqual(resolve_source('12'),12)
        for argv in (['--method','cnn'], ['--method','lbp'], ['--resize-width','-1'], ['--upsample','-1'],
                     ['--min-size','0','30'], ['--min-neighbors','-1'],
                     ['--scale-factor','1'], ['--scale-factor','nan'], ['--scale-factor','inf'],
                     ['--dataset'], ['--report','result.csv'], ['--save-images','images'], ['--faces-only'],
                     ['--report-dir','result'], ['--compare']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                parse_args(argv)
            self.assertEqual(exc.exception.code,2)
        self.assertEqual(parse_args(['--resize-width','0','--upsample','0']).upsample,0)
        with self.assertRaises(RuntimeError): resolve_source('missing.mp4')

    def test_launch_routing(self):
        with patch('main.launch_app', return_value=0) as gui, patch('main.run', return_value=0) as execute:
            self.assertEqual(main([]), 0)
            gui.assert_called_once()
            execute.assert_not_called()
            main(['--method', 'hog'])
            self.assertEqual(execute.call_args.args[0].method, 'hog')
        args = parse_args([])
        self.assertEqual((args.scale_factor, args.min_neighbors, tuple(args.min_size)), (1.1, 4, (24,24)))

    def test_boxes(self):
        gray = np.zeros((20,20),np.uint8)
        detector = Mock()
        detector.detectMultiScale.return_value = [(-2,-1,8,8),(30,0,2,2),(0,0,0,5)]
        self.assertEqual(detect_faces(gray,detector,'lbp',DetectorConfig(min_size=(1,1))),[(0,0,6,7)])
        rectangle = Mock()
        rectangle.left.return_value=-1
        rectangle.top.return_value=0
        rectangle.right.return_value=19
        rectangle.bottom.return_value=19
        detector.return_value=[rectangle]
        self.assertEqual(detect_faces(gray,detector,'hog',DetectorConfig(min_size=(1,1))),[(0,0,20,20)])
        detector.return_value=[]
        self.assertEqual(detect_faces(gray,detector,'hog',DetectorConfig(min_size=(1,1))),[])

    def test_preprocess_overlay(self):
        frame = np.zeros((100,200,3),np.uint8)
        display,gray=preprocess(frame,100,'lbp')
        self.assertEqual(display.shape,(50,100,3))
        self.assertEqual(gray.shape,(50,100))
        self.assertEqual(preprocess(frame,0,'hog')[0].shape,frame.shape)
        boxes=[(1,1,10,10)]
        draw_overlay(display,boxes,'lbp',None)
        self.assertEqual(boxes,[(1,1,10,10)])

    def test_fps(self):
        clock=Mock(side_effect=[0,1,2,3])
        meter=FPSMeter(window=2,clock=clock)
        self.assertIsNone(meter.average)
        meter.update()
        self.assertIsNone(meter.fps)
        meter.update()
        self.assertEqual(meter.fps,1)
        meter.update()
        self.assertEqual(meter.average,1)

    def test_model_and_optional_dlib(self):
        path=ROOT/'models/lbpcascade_frontalface.xml'
        with patch.dict(sys.modules,{'dlib':None}):
            self.assertFalse(load_detector('lbp',path).empty())
            with self.assertRaisesRegex(RuntimeError,'Dlib'): load_detector('hog',path)
        with self.assertRaises(RuntimeError): load_detector('lbp',ROOT/'missing.xml')
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp)/'bad.xml'
            bad.write_text('broken',encoding='utf-8')
            with self.assertRaises((RuntimeError, SystemError)): load_detector('lbp',bad)

    def test_output_validation_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'out.avi'
            self.assertEqual(validate_output(output,0),output)
            with self.assertRaises(RuntimeError): validate_output(Path(tmp)/'bad.txt',0)
            output.touch()
            with self.assertRaises(RuntimeError): validate_output(output,0)
        capture=Mock()
        capture.get.return_value=float('nan')
        api=Mock()
        with contextlib.redirect_stderr(io.StringIO()):
            create_writer(api,Path('out.avi'),capture,np.zeros((20,30,3),np.uint8))
        self.assertEqual(api.VideoWriter.call_args.args[2:],(25.0,(30,20)))
        api.VideoWriter.return_value.isOpened.return_value=False
        with self.assertRaises(RuntimeError):
            create_writer(api,Path('out.avi'),capture,np.zeros((20,30,3),np.uint8))
        api.VideoWriter.return_value.release.assert_called_once()

    def test_lifecycle(self):
        for opened,reads,key,expected in (
            (False,[],0,1), (True,[(False,None)],0,1),
            (True,[(True,np.zeros((80,80,3),np.uint8))],ord('q'),0),
            (True,[(True,np.zeros((80,80,3),np.uint8))],27,0),
            (True,[(True,np.zeros((80,80,3),np.uint8)),(False,None)],0,1)):
            capture=Mock()
            capture.isOpened.return_value=opened
            capture.read.side_effect=reads
            with patch('cv2.VideoCapture',return_value=capture), patch('utils.PreviewWindow'), \
                 patch('main.open_webcam',return_value=(capture,None)), \
                 patch('cv2.waitKey',return_value=key), patch('cv2.destroyAllWindows') as destroy, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run(parse_args([])),expected)
            capture.release.assert_called_once()
            destroy.assert_called_once()

    def test_real_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.avi'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),12,(96,64))
            self.assertTrue(writer.isOpened())
            for _ in range(5): writer.write(np.zeros((64,96,3),np.uint8))
            writer.release()
            for extension in ('avi','mp4'):
                output=Path(tmp)/('result.'+extension)
                args=parse_args(['--source',str(source),'--resize-width','48','--output',str(output)])
                with patch('utils.PreviewWindow'), patch('cv2.waitKey',return_value=0), \
                     patch('cv2.destroyAllWindows'), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run(args),0)
                capture=cv2.VideoCapture(str(output))
                count=0
                while True:
                    ret,frame=capture.read()
                    if not ret: break
                    self.assertEqual(frame.shape[:2],(32,48))
                    count+=1
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS),12,delta=0.2)
                capture.release()
                self.assertEqual(count,5)

if __name__ == '__main__': unittest.main()
