from dataclasses import replace
from pathlib import Path
import os
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from maskdetection import FaceResult
from helper import VideoPaths
from video_analysis import TrackIds, analyze_video, open_history


class VideoAnalysisTests(unittest.TestCase):
    def test_native_id_reacquisition_keeps_session_id_without_a_duplicate(self):
        ids = TrackIds()
        first = FaceResult((50,50,130,130),(),"Unknown","Unknown","LBP",track_id=5)
        repaired = replace(first,box=(54,52,134,132),track_id=8)
        self.assertEqual(ids.update([first],0.)[0].track_id,1)
        self.assertEqual(ids.update([repaired],.08)[0].track_id,1)
        ghost = replace(first,box=(16,43,90,117),source="Tracked LBP")
        self.assertEqual([face.track_id for face in ids.update([ghost,repaired],.12)],[1])
        self.assertEqual(ids.total,1)

    @unittest.skipUnless(os.name == "nt", "Windows stages Unicode video paths")
    def test_comparison_keeps_two_unicode_inputs_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)/"Phân tích"
            directory.mkdir()
            hog, lbp = directory/"hog.mp4", directory/"lbp.mp4"
            hog.write_bytes(b"hog original")
            lbp.write_bytes(b"lbp original")
            paths = VideoPaths()
            try:
                first = Path(paths.source(str(hog)))
                second = Path(paths.source(str(lbp)))
                self.assertNotEqual(first,second)
                self.assertEqual(first.read_bytes(),b"hog original")
                self.assertEqual(second.read_bytes(),b"lbp original")
                self.assertEqual(hog.read_bytes(),b"hog original")
            finally:
                paths.close()

    def test_cut_starts_new_track_and_each_method_exports_unskipped_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"source.avi"
            output = Path(folder)/"export"
            writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),25,(96,72))
            self.assertTrue(writer.isOpened())
            try:
                noise = np.random.default_rng(19).integers(0,40,(72,96,3),dtype=np.uint8)
                for index in range(30):
                    writer.write(noise if index < 18 else noise + 150)
            finally:
                writer.release()

            resets = {"hog":0,"lbp":0}
            ready = Barrier(2,timeout=5)
            progress = []
            class FixedDetector:
                analyses = 0
                analysis_seconds = 0

                def __init__(self, factory, method, *, interval):
                    self.method = method

                def reset_scene(self):
                    resets[self.method] += 1

                def process(self, frame, seconds, sample):
                    if seconds == 0:
                        ready.wait()
                    return [FaceResult((25,12,60,59),(),"Mask","Glasses?",self.method.upper(),
                                       track_id=9,score=1.25,score_source=self.method.upper())]

            with patch("video_analysis.VideoDetector",FixedDetector):
                history = analyze_video(source,output,("hog","lbp"),width=96,crops=True,blur=True,
                                        progress=lambda method, image, index, *_: progress.append((method,index)))
            self.assertEqual(progress,[(method,index) for index in range(1,31) for method in ("hog","lbp")])
            for hog,lbp in zip(progress[::2],progress[1::2],strict=True):
                self.assertEqual((hog[0],lbp[0],hog[1]),("hog","lbp",lbp[1]))
            with open_history(history) as db:
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(),[])
                for run in db.execute("SELECT * FROM runs ORDER BY id"):
                    self.assertEqual((run["frames"],run["total_tracks"],run["max_faces"],run["blurred"]),(30,2,1,1))
                    timeline = db.execute(
                        "SELECT track_id,first_frame,last_frame FROM timeline WHERE run_id=? ORDER BY first_frame",
                        (run["id"],)).fetchall()
                    self.assertEqual([tuple(row) for row in timeline],[(1,0,17),(2,18,29)])
                    score = db.execute("SELECT score,score_detector FROM observations WHERE run_id=? LIMIT 1",
                                       (run["id"],)).fetchone()
                    self.assertEqual(tuple(score),(1.25,run["method"].upper()))
                    self.assertEqual(len(list((output/f"{run['method']}-faces").glob("*.jpg"))),2)
                    capture = cv2.VideoCapture(str(output/run["video"]))
                    try:
                        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT),30)
                        ok, frame = capture.read()
                        self.assertTrue(ok)
                        # The classification caption can sit inside the lower
                        # edge of short frames. Sample the clear interior.
                        self.assertLess(frame[23:34,32:52].std(),5)
                    finally:
                        capture.release()
            self.assertEqual(resets,{"hog":2,"lbp":2})
