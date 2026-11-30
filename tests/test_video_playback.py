import contextlib
import io
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import DEFAULT, Mock, patch

import cv2
import numpy as np

from helper import VideoPaths
from main import parse_args,run
from maskdetection import FaceResult
from realtime import VideoDetector
from utils import VideoPlayback, draw_webcam_stats


class VideoPlaybackTests(unittest.TestCase):
    def test_pacing_and_skipping_follow_source_time(self):
        now = [0.]
        player = VideoPlayback(30,120,clock=lambda:now[0])
        capture = Mock()
        capture.read.return_value = (True,np.zeros((40,60,3),np.uint8))
        capture.grab.return_value = True
        self.assertTrue(player.read(capture)[0])
        self.assertEqual(player.delay_ms(),34)
        now[0] = .1
        self.assertTrue(player.read(capture)[0])
        self.assertEqual(capture.grab.call_count,2)
        self.assertEqual(player.skipped,2)
        self.assertEqual(player.frame_index,3)
        self.assertAlmostEqual(player.position_seconds,.1)
        self.assertEqual(player.total_seconds,4.)

    def test_normal_rate_does_not_skip_frames(self):
        now = [0.]
        player = VideoPlayback(25,100,clock=lambda:now[0])
        capture = Mock()
        capture.read.return_value = (True,np.zeros((40,60,3),np.uint8))
        for index in range(10):
            now[0] = index/25
            player.read(capture)
            self.assertEqual(player.frame_index,index)
        capture.grab.assert_not_called()

    def test_recording_and_headless_keep_every_frame_when_behind(self):
        for realtime,allow_drop in ((True,False),(False,True)):
            now = [0.]
            player = VideoPlayback(30,120,realtime=realtime,allow_drop=allow_drop,clock=lambda:now[0])
            capture = Mock()
            capture.read.return_value = (True,np.zeros((40,60,3),np.uint8))
            player.read(capture)
            now[0] = 3.
            player.read(capture)
            self.assertEqual(player.frame_index,1)
            self.assertEqual(player.delay_ms(),1)
            capture.grab.assert_not_called()

    def test_missing_metadata_and_eof_during_skip(self):
        for fps in (0,-1,float('nan'),float('inf')):
            player = VideoPlayback(fps,float('nan'))
            self.assertEqual(player.fps,25.)
            self.assertIsNone(player.total_seconds)
            self.assertEqual(player.delay_ms(),1)
        now = [0.]
        player = VideoPlayback(30,clock=lambda:now[0])
        capture = Mock()
        capture.read.return_value = (True,np.zeros((40,60,3),np.uint8))
        player.read(capture)
        now[0] = 1.
        capture.grab.return_value = False
        self.assertEqual(player.read(capture),(False,None))
        capture.read.assert_called_once()

    def test_offline_analysis_uses_media_sampling_and_tracks_all_frames(self):
        frame = np.random.default_rng(92).integers(0,255,(240,320,3),dtype=np.uint8)
        result = FaceResult((100,80,220,220),(),'Mask','Unknown','LBP')
        analyzer = Mock()
        analyzer.detect.return_value = [result]
        detector = VideoDetector(lambda:analyzer,'lbp',faces_only=True)
        for index in range(12):
            self.assertEqual(len(detector.process(frame,index/30)),1)
        self.assertEqual(analyzer.detect.call_count,3)
        self.assertEqual(detector.analyses,3)
        self.assertFalse(detector.stats()['loading'])

    def test_default_video_analysis_clock_is_media_time(self):
        seen = []
        class Detector:
            def __init__(self,analyzer,clock): self.clock=clock
            def detect(self,frame):
                seen.append(self.clock())
                return []
        with patch('realtime.LiveMaskDetector',Detector):
            detector = VideoDetector(lambda:object(),'hog')
            for t in (0.,.1,.2,.3,.4):
                detector.process(np.zeros((80,100,3),np.uint8),t)
        self.assertEqual(seen,[0.,.2,.4])

    def test_video_preview_does_not_wait_for_model_or_full_scan(self):
        started,release,analyzed = Event(),Event(),Event()
        levels = [80, 95, 110, 125, 140]
        frames = [np.full((120,160,3),level,np.uint8) for level in levels]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: 30. if prop==cv2.CAP_PROP_FPS else len(frames)
        capture.read.side_effect = [(True,frame) for frame in frames]
        samples = []
        def factory(*args):
            started.set()
            if not release.wait(2): raise RuntimeError('Preview blocked')
            return object()
        class Detector:
            def __init__(self,*args): pass
            def detect(self,frame):
                samples.append(int(frame[0,0,0]))
                analyzed.set()
                return []
        displayed = []
        def show(_, frame):
            displayed.append(int(frame[100,0,0]))
            if len(displayed)==1:
                self.assertFalse(started.is_set())
            if len(displayed)==len(levels):
                self.assertTrue(started.wait(1))
                self.assertFalse(analyzed.is_set())
                release.set()
                self.assertTrue(analyzed.wait(1))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source.avi'
            source.touch()
            try:
                with patch('cv2.VideoCapture',return_value=capture), \
                     patch('maskdetection.MaskDetector',side_effect=factory), \
                     patch('realtime.LiveMaskDetector',Detector), \
                     patch('realtime.VideoDetector',side_effect=AssertionError('Preview must use worker')), \
                     patch.multiple(cv2, namedWindow=DEFAULT, resizeWindow=DEFAULT,
                                    getWindowProperty=Mock(return_value=1),
                                    getWindowImageRect=Mock(return_value=(0,0,640,480))), \
                     patch('cv2.imshow',side_effect=show),patch('cv2.waitKey',return_value=0), \
                     patch('cv2.destroyAllWindows'),contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run(parse_args(['--source',str(source),'--max-frames','5'])),0)
            finally:
                release.set()
        self.assertEqual(displayed,levels)
        self.assertEqual(samples[0],levels[0])
        self.assertEqual(capture.read.call_count,5)
        capture.release.assert_called_once()

    def test_video_panel_uses_the_original_three_lines(self):
        with patch('cv2.putText') as text:
            draw_webcam_stats(np.zeros((480,640,3),np.uint8), 'hog', 29.7, 1, 42.5,
                              video_seconds=2.1, total_seconds=4., source_fps=30.)
        self.assertEqual([call.args[1] for call in text.call_args_list],
                         ['HOG | FPS: 29.7 (src 30.0)', 'Analysis: 42.5 ms | Faces: 1',
                          '640x480 | Video: 2.1/4.0s'])

    def test_headless_unicode_export_keeps_frame_count_fps_and_face_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'Video kiểm thử'
            directory.mkdir()
            source,output = directory/'đầu vào.avi',directory/'kết quả.mp4'
            paths = VideoPaths()
            writer = cv2.VideoWriter(str(paths.output(source)),cv2.VideoWriter_fourcc(*'MJPG'),12,(320,240))
            self.assertTrue(writer.isOpened())
            frame = np.random.default_rng(93).integers(40,200,(240,320,3),dtype=np.uint8)
            for _ in range(12): writer.write(frame)
            writer.release()
            paths.close()
            result = FaceResult((120,85,230,220),(),'Mask','Unknown','LBP')
            class Detector:
                def __init__(self,*args,**kwargs): pass
                def detect(self,frame): return [result]
            with patch('realtime.LiveMaskDetector',Detector), \
                 patch('maskdetection.MaskDetector',return_value=object()), \
                 patch('cv2.imshow') as display,contextlib.redirect_stdout(io.StringIO()):
                status = run(parse_args(['--source',str(source),'--output',str(output),
                    '--resize-width','320','--headless']))
            self.assertEqual(status,0)
            display.assert_not_called()
            paths = VideoPaths()
            capture = cv2.VideoCapture(paths.source(str(output)))
            try:
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS),12.,places=1)
                frames = []
                while True:
                    ok,image = capture.read()
                    if not ok: break
                    frames.append(image)
                self.assertEqual(len(frames),12)
                # Face annotation survives at the first and last output frames.
                for image in (frames[0],frames[-1]):
                    # LBP displays a 135px upright square centred on this
                    # 110x135px head; its left edge is x=108.
                    pixel = image[130,108].astype(int)
                    self.assertGreater(pixel[1],pixel[0]+50)
                    self.assertGreater(pixel[2],pixel[1]+50)
            finally:
                capture.release()
                paths.close()


if __name__ == '__main__': unittest.main()
