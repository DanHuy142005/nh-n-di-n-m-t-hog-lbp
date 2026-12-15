"""The studio keeps the original preview and exposes video analysis separately."""
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from unittest.mock import Mock, patch

from main import launch_app, parse_args


class AppInterfaceTests(unittest.TestCase):
    def test_retired_options_are_unavailable(self):
        args=parse_args([])
        self.assertFalse(hasattr(args,'faces_only'))
        self.assertFalse(hasattr(args,'dataset'))
        self.assertFalse(hasattr(args,'report'))
        self.assertFalse(hasattr(args,'save_images'))

    def test_picker_exposes_analysis_and_still_starts_hog_preview(self):
        import numpy as np
        import tkinter as tk
        from tkinter import ttk
        try:
            root=tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        root.withdraw()
        started = Event()

        def open_camera(args, *, frame_sink, stop_event, fps_sink, show_face_details, knn_debug_sink):
            frame = np.zeros((72,96,3),np.uint8)
            fps_sink(args.method,None,20.)
            frame_sink(frame,())
            frame_sink(frame,(object(),))
            started.set()
            return 0
        def descendants(widget):
            return [child for item in widget.winfo_children()
                    for child in [item,*descendants(item)]]
        def inspect():
            widgets=descendants(root)
            self.assertEqual({str(w.cget('text')) for w in widgets if isinstance(w,ttk.Checkbutton)},
                             {'Làm mờ mặt trong MP4'})
            buttons=[w for w in widgets if isinstance(w,ttk.Button)]
            captions = {str(w.cget('text')) for w in buttons}
            self.assertTrue({'Chọn file','Bắt đầu','Thoát','Lưu video kết quả…'} <= captions)
            self.assertTrue({'Mở lịch sử','Mở CSV / MP4','Chụp frame','So sánh HOG/LBP…'}.isdisjoint(captions))
            labels = {str(w.cget('text')) for w in widgets if isinstance(w,ttk.Label)}
            self.assertTrue({'Phương pháp','Thông tin video','Định dạng','Độ phân giải',
                             'FPS gốc','Thời lượng','Tổng frame','Frame đã xử lý','Thuật toán đang dùng'} <= labels)
            self.assertIn('HOG', labels)
            self.assertNotIn('HOG (Dlib)', labels)
            self.assertFalse(any(isinstance(w,ttk.Radiobutton) for w in widgets))
            studio_start = next(w for w in buttons if w.cget('text')=='Bắt đầu')
            studio_start.invoke()
            self.assertTrue(started.wait(1))
            until = time.monotonic()+1
            while studio_start.instate(['disabled']) and time.monotonic() < until:
                root.update()
                time.sleep(.005)
            values = {root.getvar(w.cget('textvariable')) for w in descendants(root)
                      if isinstance(w,(tk.Label,ttk.Label)) and w.cget('textvariable')}
            self.assertTrue({'Webcam','96 × 72','HOG','2','1','20.0','50.0'} <= values)
        try:
            with patch('tkinter.Tk',return_value=root), \
                 patch.object(root,'mainloop',side_effect=inspect), \
                 patch.object(root,'deiconify'),patch('main.run',side_effect=open_camera) as run:
                self.assertEqual(launch_app(),0)
                run.assert_called_once()
                args=run.call_args.args[0]
                self.assertEqual((args.source,args.method),('0','hog'))
                self.assertTrue(callable(run.call_args.kwargs['frame_sink']))
                self.assertFalse(run.call_args.kwargs['show_face_details'])
                self.assertFalse(hasattr(args,'faces_only'))
        finally:
            root.destroy()

    def test_hog_surface_and_stats_refresh_once_a_second(self):
        import tkinter as tk
        from studio import VideoStudio
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        studio = VideoStudio(root,None)
        try:
            root.update()
            self.assertEqual(tuple(studio.surfaces), ('hog',))
            single_surface = studio.surfaces['hog']
            left_panel = studio.tools_panel
            right_panel = studio.info_panel
            self.assertLessEqual(root.winfo_width(),1120)
            self.assertLess(left_panel.winfo_rootx(),single_surface.winfo_rootx())
            self.assertLess(single_surface.winfo_rootx(),right_panel.winfo_rootx())
            self.assertLessEqual(abs(left_panel.winfo_width()-right_panel.winfo_width()),1)
            self.assertIs(studio.play_button.master,studio.seek.master)
            with patch('studio.time.perf_counter',side_effect=[0.,.3,.7,1.]):
                studio._show_metrics((2,),(20.,))
                studio._show_metrics((3,),(10.,))
                studio._show_metrics((3,),(10.,))
                self.assertEqual([value.get() for value in studio.metrics],['3','20.0','50.0'])
                studio._show_metrics((4,),(10.,))
                self.assertEqual([value.get() for value in studio.metrics],['4','10.0','100.0'])
        finally:
            studio.close()

    def test_raw_video_can_play_pause_and_seek_without_running_recognition(self):
        import tkinter as tk
        import cv2
        import numpy as np
        from studio import VideoStudio
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')

        def wait_for(condition):
            until = time.monotonic()+3
            while not condition() and time.monotonic() < until:
                root.update()
                time.sleep(.005)
            self.assertTrue(condition())

        with TemporaryDirectory() as folder:
            video = Path(folder)/'video.avi'
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),12,(96,72))
            self.assertTrue(writer.isOpened())
            try:
                for frame in range(8):
                    writer.write(np.full((72,96,3),frame*20,np.uint8))
            finally:
                writer.release()
            preview = Mock(side_effect=AssertionError('Raw playback called recognition'))
            studio = VideoStudio(root,preview)
            try:
                with patch('studio.filedialog.askopenfilename',return_value=str(video)):
                    studio.browse()
                self.assertEqual(studio.frame,0)
                details = {key: value.get() for key,value in studio.video_fields.items()}
                self.assertTrue(details['format'].startswith('AVI'))
                self.assertEqual(details['resolution'],'96 × 72')
                self.assertEqual((details['fps'],details['duration'],details['total']),('12','00:00.7','8'))
                self.assertEqual((details['processed'],details['method']),('0','—'))
                studio.play_pause()
                wait_for(lambda:studio.frame>=1)
                studio.play_pause()
                self.assertFalse(studio.watching)
                studio.seek.set(6)
                wait_for(lambda:studio.frame==6)
                self.assertAlmostEqual(float(studio.surfaces['hog'].frame.mean()),120,delta=3)
                studio._finish_seek(0)
                studio.watching = True
                studio.deadline = 10.
                with patch('studio.time.perf_counter',return_value=10.26):
                    studio._tick()
                self.assertEqual(studio.frame,4)
                self.assertAlmostEqual(float(studio.surfaces['hog'].frame.mean()),80,delta=3)
                preview.assert_not_called()
            finally:
                studio.close()


    def test_studio_exports_only_mp4_and_keeps_face_counts_after_seeking(self):
        import tkinter as tk
        import cv2
        import numpy as np
        from face_classification import SVMDecision
        from maskdetection import FaceResult
        from studio import VideoStudio

        class FixedDetector:
            def __init__(self, factory, method, *, interval):
                self.method = method

            def reset_scene(self):
                pass

            def process(self, frame, seconds, sample):
                if seconds < .15:
                    return []
                return [FaceResult((70, 55, 370, 395), (), 'Unknown', 'Unknown', self.method.upper())]

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        root.withdraw()
        studio = VideoStudio(root, None)
        studio.knn_debug.set(True)

        def wait_for(condition):
            deadline = time.monotonic() + 5
            while not condition() and time.monotonic() < deadline:
                root.update()
                time.sleep(.005)
            self.assertTrue(condition())

        with ExitStack() as resources:
            folder = Path(resources.enter_context(TemporaryDirectory()))
            resources.callback(studio.close)
            source = folder / 'source.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 25, (96, 72))
            self.assertTrue(writer.isOpened())
            try:
                image = np.random.default_rng(12).integers(30, 220, (72, 96, 3), dtype=np.uint8)
                for _ in range(26):
                    writer.write(image)
            finally:
                writer.release()
            studio.source.set(str(source))
            classifier = Mock(method="HOG", family="SVM", preprocess={},
                              predict=Mock(return_value=[(SVMDecision(1, .5), SVMDecision(1, .5))]))
            inputs = {"glasses": np.zeros((48, 96), np.uint8), "mask": np.zeros((64, 96), np.uint8)}
            output = folder / 'output'
            output.mkdir()
            with patch('studio.filedialog.askdirectory', return_value=str(output)), \
                 patch('video_analysis.VideoDetector', FixedDetector), \
                 patch('video_analysis.load_face_classifier', return_value=classifier) as load, \
                 patch('face_classification.preprocess_rois', return_value=inputs), \
                 patch('cv2.putText', wraps=cv2.putText) as put_text, \
                 patch('video_analysis.sqlite3.connect', side_effect=AssertionError('Unexpected database')), \
                 patch('studio.messagebox.showerror') as showerror:
                studio.start()
                wait_for(lambda: studio.job is None)
                showerror.assert_not_called()
            load.assert_called_once_with('hog', 'svm')
            labels = {call.args[1] for call in put_text.call_args_list if call.args[4] == .55}
            self.assertIn("Mask + Glasses", labels)
            self.assertEqual(tuple(studio.knn_debug_surfaces), ('hog',))
            self.assertIsNotNone(studio.knn_debug_surfaces['hog'].frame)
            session, = output.iterdir()
            self.assertEqual({file.name for file in session.iterdir()}, {'hog.mp4'})
            self.assertFalse(studio.watching)
            self.assertEqual(studio._frame_count(), 26)
            self.assertEqual(studio.videos['hog'].get(cv2.CAP_PROP_FRAME_COUNT), 26)
            studio.seek.set(24)
            wait_for(lambda: studio.frame == 24)
            self.assertEqual(studio.metrics[0].get(), '1')


if __name__ == '__main__':
    unittest.main()
