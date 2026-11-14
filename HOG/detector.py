"""Dlib HOG adapter based on the supplied ObjectDetector example.

Without a model path, use Dlib's built-in frontal-face detector. A supplied
SVM remains an explicit custom object detector, with the original training API.
predict() keeps the example's inclusive rectangle coordinates; run() exposes
native Dlib rectangles/scores for the application's common face adapter.
"""
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np


class ObjectDetector(object):
    def __init__(self,options=None,loadPath=None):
        try:
            import dlib
        except ImportError as exc:
            raise RuntimeError("HOG requires Dlib. Install requirements.txt with the current Python interpreter.") from exc
        self._dlib = dlib
        #create detector options
        self.options = options
        if self.options is None:
            self.options = dlib.simple_object_detector_training_options()

        #load the trained detector (for testing)
        if loadPath is not None:
            path = Path(loadPath).expanduser().resolve()
            if not path.is_file():
                raise RuntimeError(f"HOG model not found: {path}")
            try:
                if os.name == "nt" and not str(path).isascii():
                    # Dlib's native Windows reader cannot open Vietnamese paths.
                    with tempfile.TemporaryDirectory(prefix="hog_model_") as tmp:
                        staged = Path(tmp) / "model.svm"
                        staged.write_bytes(path.read_bytes())
                        self._detector = dlib.simple_object_detector(str(staged))
                else:
                    self._detector = dlib.simple_object_detector(str(path))
            except (RuntimeError, OSError) as exc:
                raise RuntimeError(f"Cannot load HOG model: {path}") from exc
        else:
            self._detector = dlib.get_frontal_face_detector()

    def run(self, image, upsample=0, adjust_threshold=0.0):
        image = np.ascontiguousarray(image)
        if image.dtype != np.uint8 or image.ndim not in (2,3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("HOG expects a uint8 grayscale or RGB image")
        native_run = getattr(self._detector,"run",None)
        if native_run is not None:
            return native_run(image,upsample,adjust_threshold)
        return self._dlib.simple_object_detector.run_multiple(
            [self._detector],image,upsample,adjust_threshold)

    def __call__(self, image, upsample=0):
        return self.run(image,upsample)[0]

    def _prepare_annotations(self,annotations):
        annots = []
        for (x,y,xb,yb) in annotations:
            annots.append([self._dlib.rectangle(left=int(x),top=int(y),right=int(xb),bottom=int(yb))])
        return annots

    def _prepare_images(self,imagePaths):
        images = []
        for imPath in imagePaths:
            from helper import read_image
            image = read_image(imPath)
            image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            images.append(image)
        return images

    def fit(self, imagePaths, annotations, visualize=False, savePath=None):
        annotations = self._prepare_annotations(annotations)
        images = self._prepare_images(imagePaths)
        self._detector = self._dlib.train_simple_object_detector(images, annotations, self.options)

        #visualize HOG
        if visualize:
            win = self._dlib.image_window()
            win.set_image(self._detector)
            self._dlib.hit_enter_to_continue()

        #save detector to disk
        if savePath is not None:
            self._detector.save(savePath)

        return self

    def predict(self,image):
        boxes = self._detector(image)
        preds = []
        for box in boxes:
            (x,y,xb,yb) = [box.left(),box.top(),box.right(),box.bottom()]
            preds.append((x,y,xb,yb))
        return preds

    def detect(self,image,annotate=None):
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        preds = self.predict(image)
        image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
        for (x,y,xb,yb) in preds:

            #draw and annotate on image
            cv2.rectangle(image,(x,y),(xb,yb),(0,0,255),2)
            if annotate is not None and type(annotate)==str:
                cv2.putText(image,annotate,(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,1.0,(128,255,0),2)
        cv2.imshow("Detected",image)
        cv2.waitKey(0)
