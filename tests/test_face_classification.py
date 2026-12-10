import contextlib
from concurrent.futures import Future
import io
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from face_classification import KNNVote, SVMDecision, VideoFaceLabels
from main import parse_args, run
from maskdetection import FaceResult


def face(box, track_id=1):
    return FaceResult(box, (), "Unknown", "Unknown", "HOG", track_id=track_id)


def vote(glasses, mask, share=1., distance=.5):
    return KNNVote(glasses, share, distance), KNNVote(mask, share, distance)


def model_inputs(crop, _config):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return {"glasses": cv2.resize(gray, (96, 48)), "mask": cv2.resize(gray, (96, 64))}


def classifier_mock(*, method="HOG", family="KNN", **prediction):
    return Mock(preprocess={}, method=method, family=family, predict=Mock(**prediction))


def textured_frame(height, width):
    return np.random.default_rng(6).integers(30, 220, (height, width, 3), dtype=np.uint8)


class FaceClassificationTests(unittest.TestCase):
    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_batches_source_crops_and_skips_small_faces(self, prepare):
        classifier = classifier_mock(return_value=[vote(0, 0), vote(1, 1)])
        labeler = VideoFaceLabels(classifier)
        display = np.zeros((100, 100, 3), dtype=np.uint8)
        source = textured_frame(250, 173)
        faces = [face((5, 5, 33, 35)), face((40, 5, 63, 29), 2), face((70, 5, 80, 14), 3)]

        self.assertEqual(labeler.labels(display, faces, 0., source_frame=source),
                         ["Normal", "Mask + Glasses", None])
        np.testing.assert_array_equal(prepare.call_args_list[0].args[0], source[12:88, 8:58])
        np.testing.assert_array_equal(prepare.call_args_list[1].args[0], source[12:73, 69:109])
        labeler.labels(display, faces, .35, source_frame=source)
        self.assertEqual(labeler.labels(display, faces, .70, source_frame=source),
                         ["Normal", "Mask + Glasses", None])
        self.assertEqual(labeler.labels(display, faces[::-1], .80, source_frame=source),
                         [None, "Mask + Glasses", "Normal"])
        self.assertEqual(classifier.predict.call_count, 3)

    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_each_attribute_requires_three_votes_to_switch(self, _prepare):
        predictions = [vote(0, 0)]*2 + [vote(1, 0)] + [vote(1, 1)]*4
        classifier = classifier_mock(side_effect=[[prediction] for prediction in predictions])
        labeler = VideoFaceLabels(classifier)
        frame = textured_frame(80, 80)
        faces = [face((10, 10, 70, 70))]
        labels = ["Normal", "Normal", "Normal", "Normal", "Glasses", "Mask + Glasses", "Mask + Glasses"]
        for index, expected in enumerate(labels):
            self.assertEqual(labeler.labels(frame, faces, index * .35), [expected])
        classifier.predict.side_effect = None
        classifier.predict.return_value = [vote(0, 1)]
        self.assertEqual(labeler.labels(frame, faces, 3.5), ["Mask"])
        labeler.reset()
        classifier.predict.return_value = [vote(1, 0)]
        self.assertEqual(labeler.labels(frame, faces, 3.55), ["Glasses"])

    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_debug_shows_both_inputs_and_distance_does_not_hide_label(self, _prepare):
        classifier = classifier_mock(return_value=[vote(1, 1, share=.55, distance=2.)])
        debug = Mock()
        labeler = VideoFaceLabels(classifier, debug_sink=debug)
        frame = textured_frame(96, 96)
        roi = face((0, 0, 96, 96))
        with patch("cv2.putText", wraps=cv2.putText) as put_text:
            self.assertEqual(labeler.labels(frame, [roi], 0.), ["Mask + Glasses"])
        self.assertTrue(any("vote 55%" in call.args[1] and "mean d 2.000" in call.args[1]
                            for call in put_text.call_args_list))
        self.assertTrue(classifier.predict.call_args.kwargs["diagnostics"])
        inputs = model_inputs(frame, {})
        method, panel = debug.call_args.args
        self.assertEqual(method, "hog")
        np.testing.assert_array_equal(panel[50:98, 114:210], cv2.cvtColor(inputs["glasses"], cv2.COLOR_GRAY2BGR))
        np.testing.assert_array_equal(panel[50:114, 224:320], cv2.cvtColor(inputs["mask"], cv2.COLOR_GRAY2BGR))
        blurred = cv2.GaussianBlur(frame, (39, 39), 17)
        self.assertEqual(labeler.labels(blurred, [roi], .10), [None])
        self.assertEqual(labeler.labels(np.zeros_like(frame), [roi], .15), [None])
        clipped = face((-35, 0, 60, 96), 2)
        self.assertEqual(labeler.labels(frame, [clipped], .20), [None])
        self.assertEqual(classifier.predict.call_count, 1)

    def test_missing_model_leaves_only_boxes(self):
        frame = textured_frame(96, 96)
        self.assertEqual(VideoFaceLabels(None).labels(frame, [face((0, 0, 96, 96))], 0.), [None])

    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_svm_debug_displays_signed_scores(self, _prepare):
        classifier = classifier_mock(family="SVM", return_value=[(SVMDecision(0, -.125), SVMDecision(1, .25))])
        frame = textured_frame(96, 96)
        labeler = VideoFaceLabels(classifier, debug_sink=Mock())
        with patch("cv2.putText", wraps=cv2.putText) as put_text:
            self.assertEqual(labeler.labels(frame, [face((0, 0, 96, 96))], 0.), ["Mask"])
        lines = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("glasses: no  |  SVM score -0.125", lines)
        self.assertIn("mask: yes  |  SVM score +0.250", lines)
        self.assertFalse(any("vote" in line for line in lines))

    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_live_prediction_uses_a_snapshot_and_cannot_label_a_reused_track_id(self, prepare):
        worker = Mock(submit=Mock(side_effect=[Future(), Future()]))
        classifier = classifier_mock(side_effect=[[vote(1, 0)], [vote(0, 1)]])
        frame = textured_frame(100, 180)
        saved = frame.copy()
        first, second = face((10, 10, 70, 80)), face((100, 10, 160, 80))
        with patch("face_classification.ThreadPoolExecutor", return_value=worker):
            labels = VideoFaceLabels(classifier, async_predictions=True)
            self.addCleanup(labels.close)
            self.assertEqual(labels.labels(frame, [first], 0.), [None])
            frame[:] = 0  # Simulate a renderer modifying the original buffer.
            predict, batch = worker.submit.call_args.args
            labels.pending[1].set_result(predict(batch))
            np.testing.assert_array_equal(prepare.call_args.args[0], saved[10:80, 10:70])
            self.assertEqual(labels.labels(saved, [second], .10), [None])
            predict, batch = worker.submit.call_args.args
            labels.pending[1].set_result(predict(batch))
            self.assertEqual(labels.labels(saved, [second], .20), ["Mask"])

    @patch("face_classification.preprocess_rois", side_effect=model_inputs)
    def test_live_prediction_reaches_the_same_continuously_visible_track_after_a_slow_batch(self, _prepare):
        first, following = Future(), Future()
        worker = Mock(submit=Mock(side_effect=[first, following]))
        classifier = classifier_mock(return_value=[vote(0, 1)])
        frame = textured_frame(96, 96)
        faces = [face((0, 0, 96, 96))]
        with patch("face_classification.ThreadPoolExecutor", return_value=worker):
            labeler = VideoFaceLabels(classifier, async_predictions=True)
            self.addCleanup(labeler.close)
            self.assertEqual(labeler.labels(frame, faces, 0.), [None])
            predict, batch = worker.submit.call_args.args
            self.assertEqual(labeler.labels(frame, faces, .40), [None])
            first.set_result(predict(batch))
            self.assertEqual(labeler.labels(frame, faces, .85), ["Mask"])

    def test_embedded_webcam_overlay_defaults_to_svm(self):
        for method, label, bits in (("hog", "Mask + Glasses", (1, 1)), ("lbp", "Mask", (0, 1))):
            with self.subTest(method=method):
                frame = textured_frame(240, 320)
                capture = Mock()
                capture.isOpened.return_value = True
                clock = [0.]

                def read():
                    clock[0] += .35
                    return True, frame.copy()

                capture.read.side_effect = read
                webcam = Mock()
                webcam.process.return_value = [FaceResult((60, 44, 140, 135), (), "No mask", "No glasses?", "HOG")]
                webcam.stats.return_value = {"analysis_ms": None, "loading": False}
                webcam.analyses = 0
                webcam.analysis_seconds = 0.
                classifier = classifier_mock(method=method.upper(), family="SVM",
                                             return_value=[tuple(SVMDecision(bit) for bit in bits)])
                output = Mock()

                def immediately(task, *args):
                    future = Future()
                    future.set_result(task(*args))
                    return future

                with (
                    patch("main.open_webcam", return_value=(capture, frame)),
                    patch("realtime.WebcamDetector", return_value=webcam),
                    patch("face_classification.load_face_classifier", return_value=classifier) as load,
                    patch("face_classification.preprocess_rois", side_effect=model_inputs),
                    patch("face_classification.ThreadPoolExecutor", return_value=Mock(submit=immediately)),
                    patch("main.Thread", side_effect=lambda *, target, **_: Mock(start=target)),
                    patch("main.time.perf_counter", side_effect=lambda: clock[0]),
                    patch("cv2.putText", wraps=cv2.putText) as put_text,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    args = parse_args(["--source", "0", "--resize-width", "320", "--max-frames", "4"])
                    args.method = method  # Exercise the retained detector through the Python API.
                    self.assertEqual(run(args, frame_sink=output), 0)
                load.assert_called_once_with(method, "svm")
                labels = [call.args[1] for call in put_text.call_args_list]
                self.assertIn(label, labels)
                self.assertNotIn("normal", labels)
                self.assertEqual(output.call_args.args[1][0].box, (60, 44, 140, 135))
