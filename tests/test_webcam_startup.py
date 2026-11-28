import contextlib
import io
from threading import Event, current_thread, main_thread
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, Mock, patch

import cv2
import numpy as np

from main import open_webcam, parse_args, run
from realtime import WebcamDetector
from utils import draw_overlay, draw_webcam_stats


class WebcamStartupTests(unittest.TestCase):
    @staticmethod
    def capture(opened=True, readable=True):
        capture = Mock()
        capture.isOpened.return_value = opened
        properties = {cv2.CAP_PROP_FRAME_WIDTH:640,cv2.CAP_PROP_FRAME_HEIGHT:480,
                      cv2.CAP_PROP_FPS:30,cv2.CAP_PROP_BUFFERSIZE:0}
        capture.get.side_effect = lambda prop: properties.get(prop,0)
        capture.read.return_value = (readable,np.zeros((80,100,3),np.uint8) if readable else None)
        return capture

    def test_dshow_returns_prefetched_frame_without_reconfiguring_matching_mode(self):
        capture = self.capture()
        with patch('main.os',SimpleNamespace(name='nt')), \
             patch('cv2.VideoCapture',return_value=capture) as create:
            chosen,frame = open_webcam(0)
        create.assert_called_once_with(0,cv2.CAP_DSHOW)
        self.assertIs(chosen,capture)
        self.assertEqual(frame.shape,(80,100,3))
        capture.read.assert_called_once()
        capture.set.assert_not_called()
        capture.release.assert_not_called()

    def test_unreadable_backend_released_before_default_fallback(self):
        first,second = self.capture(readable=False),self.capture()
        with patch('main.os',SimpleNamespace(name='nt')), \
             patch('cv2.VideoCapture',side_effect=[first,second]) as create:
            chosen,_ = open_webcam(2)
        self.assertEqual([call.args for call in create.call_args_list],
                         [(2,cv2.CAP_DSHOW),(2,cv2.CAP_ANY)])
        self.assertIs(chosen,second)
        first.release.assert_called_once()
        second.release.assert_not_called()
        broken,working = self.capture(),self.capture()
        broken.read.side_effect = cv2.error('driver read failed')
        with patch('main.os',SimpleNamespace(name='nt')), \
             patch('cv2.VideoCapture',side_effect=[broken,working]):
            chosen,_ = open_webcam(0)
        self.assertIs(chosen,working)
        broken.release.assert_called_once()

    def test_failed_open_and_cancellation_release_camera(self):
        first,second = self.capture(opened=False),self.capture(readable=False)
        with patch('main.os',SimpleNamespace(name='nt')), \
             patch('cv2.VideoCapture',side_effect=[first,second]):
            with self.assertRaisesRegex(RuntimeError,'webcam'):
                open_webcam(0)
        first.release.assert_called_once()
        second.release.assert_called_once()
        interrupted = self.capture()
        interrupted.read.side_effect = KeyboardInterrupt
        with patch('cv2.VideoCapture',return_value=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                open_webcam(0)
        interrupted.release.assert_called_once()

    def test_lazy_model_load_leaves_preview_responsive_and_uses_latest_frame(self):
        started,release,analyzed = Event(),Event(),Event()
        seen = []
        class Analyzer:
            def detect(self,frame):
                seen.append(int(frame[0,0,0]))
                analyzed.set()
                return []
        def factory():
            started.set()
            if not release.wait(2):
                raise RuntimeError('Test loader not released')
            return Analyzer()
        now = [0.]
        worker = WebcamDetector(analyzer_factory=factory,method='hog',faces_only=True,
                                clock=lambda:now[0])
        try:
            self.assertEqual(worker.process(np.full((80,100,3),7,np.uint8)),[])
            self.assertTrue(started.wait(1))
            self.assertTrue(worker.stats()['loading'])
            self.assertIsNone(worker.stats()['analysis_ms'])
            for timestamp,value in ((.1,22),(.2,33)):
                now[0] = timestamp
                self.assertEqual(worker.process(np.full((80,100,3),value,np.uint8)),[])
            self.assertFalse(release.is_set())
            release.set()
            self.assertTrue(analyzed.wait(1))
        finally:
            release.set()
            worker.close()
        self.assertEqual(seen,[33])
        self.assertFalse(worker.stats()['loading'])
        self.assertGreaterEqual(worker.stats()['analysis_ms'],0)

    def test_loader_failure_surfaces_and_thread_stops(self):
        def factory():
            raise RuntimeError('model unavailable')
        worker = WebcamDetector(analyzer_factory=factory,method='lbp')
        try:
            worker.process(np.zeros((80,100,3),np.uint8))
            worker.thread.join(timeout=1)
            with self.assertRaisesRegex(RuntimeError,'model unavailable'):
                worker.process(np.zeros((80,100,3),np.uint8))
        finally:
            worker.close()
        self.assertFalse(worker.thread.is_alive())

    def test_first_camera_frame_is_displayed_before_model_load_finishes(self):
        for method in ('lbp','hog'):
            with self.subTest(method=method):
                release = Event()
                capture = self.capture()
                first = np.zeros((80,100,3),np.uint8)
                def factory(*args):
                    self.assertIsNot(current_thread(),main_thread())
                    if not release.wait(2):
                        raise RuntimeError('Preview did not appear')
                    return object()
                class Detector:
                    def __init__(self,*args): pass
                    def detect(self,frame): return []
                def show(*args):
                    self.assertFalse(release.is_set())
                    release.set()
                try:
                    with patch('main.open_webcam',return_value=(capture,first)), \
                         patch('maskdetection.MaskDetector',side_effect=factory), \
                         patch('realtime.LiveMaskDetector',Detector), \
                         patch.multiple(cv2, namedWindow=DEFAULT, resizeWindow=DEFAULT,
                                        getWindowProperty=Mock(return_value=1),
                                        getWindowImageRect=Mock(return_value=(0,0,100,80))), \
                         patch('cv2.imshow',side_effect=show) as display, \
                         patch('cv2.waitKey',return_value=0),patch('cv2.destroyAllWindows'), \
                         contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(run(parse_args(['--method',method,'--max-frames','1'])),0)
                    display.assert_called_once()
                    capture.read.assert_not_called()
                    capture.release.assert_called_once()
                finally:
                    release.set()

    def test_comparison_panel_is_compact_and_face_boxes_still_have_no_text(self):
        frame = np.full((480,640,3),140,np.uint8)
        with patch('cv2.putText',wraps=cv2.putText) as text:
            draw_overlay(frame,[(300,150,450,350)],'lbp',30)
            text.assert_not_called()
            draw_webcam_stats(frame,'lbp',28.5,2,56.2,.65)
            lines = [call.args[1] for call in text.call_args_list]
        self.assertEqual(len(lines),3)
        self.assertEqual(lines[0],'LBP | FPS: 28.5')
        self.assertIn('Analysis: 56.2 ms | Faces: 2',lines)
        self.assertIn('640x480 | Start: 0.65s',lines)
        self.assertTrue(np.all(frame[80:130] == 140))
        self.assertTrue(np.all(frame[:75,330:] == 140))

    def test_loading_metrics_do_not_invent_timing(self):
        with patch('cv2.putText') as text:
            draw_webcam_stats(np.zeros((120,240,3),np.uint8),'hog',None,0,loading=True)
        lines = [call.args[1] for call in text.call_args_list]
        self.assertEqual(lines[0],'HOG | FPS: --')
        self.assertIn('loading...',lines[1])
        self.assertNotIn('0.0 ms',lines[1])


if __name__ == '__main__':
    unittest.main()
