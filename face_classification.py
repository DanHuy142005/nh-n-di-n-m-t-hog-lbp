"""Run the V2 attribute classifiers on crops from the existing face detector."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import logging
import math
from pathlib import Path
from threading import Lock, local

import cv2
import numpy as np

from helper import ROOT, load_cascade
from maskdetection import overlap


ATTRIBUTES = ("glasses", "mask")
CLASS_NAMES = ("normal", "glasses", "mask", "mask_glasses")
DISPLAY_NAMES = ("Normal", "Glasses", "Mask", "Mask + Glasses")
MIN_FACE_SIZE = 40
PREDICT_INTERVAL = .34
VOTE_WINDOW = 5
MIN_TRACK_VOTES = 3
TRACK_GAP = .70
logger = logging.getLogger(__name__)
_cascade_cache = local()
_model_locks = {method: Lock() for method in ("hog", "lbp")}
_experiment_lock = Lock()


def _roi_cascade(filename):
    # In comparison mode HOG and LBP may call detectMultiScale concurrently.
    cascades = getattr(_cascade_cache, "cascades", None)
    if cascades is None:
        cascades = _cascade_cache.cascades = {}
    if filename not in cascades:
        cascades[filename] = load_cascade(Path(cv2.data.haarcascades) / filename)
    return cascades[filename]


def _face_box(gray, filename):
    h, w = gray.shape
    minimum = max(24, round(.22 * min(h, w)))
    boxes = _roi_cascade(filename).detectMultiScale(gray, 1.10, 4, minSize=(minimum, minimum))
    candidates = []
    for x, y, bw, bh in boxes:
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        if .16 <= cx <= .84 and .14 <= cy <= .76:
            score = bw * bh / (1 + 3 * abs(cx - .5) + abs(cy - .44))
            candidates.append((score, (x, y, bw, bh)))
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else (0, 0, w, h)


def _eye_pair(gray, box, filename):
    x, y, w, h = box
    top, bottom = y + round(.08 * h), y + round(.62 * h)
    upper = gray[top:bottom, x:x+w]
    if not upper.size:
        return None
    minimum = max(10, round(.09 * w))
    maximum = max(minimum, round(.34 * w))
    boxes = _roi_cascade(filename).detectMultiScale(upper, 1.08, 3, minSize=(minimum, minimum),
                                                    maxSize=(maximum, maximum))
    eyes = sorted((float(x + ex + ew / 2), float(top + ey + eh / 2), float(ew))
                  for ex, ey, ew, eh in boxes)
    candidates = []
    for i, (lx, ly, lw) in enumerate(eyes):
        for rx, ry, rw in eyes[i + 1:]:
            gap = (rx - lx) / w
            mid_x, mid_y = ((lx + rx) / 2 - x) / w, ((ly + ry) / 2 - y) / h
            angle = abs(np.degrees(np.arctan2(ry - ly, rx - lx)))
            size_ratio = min(lw, rw) / max(lw, rw)
            if (.23 <= gap <= .70 and .32 <= mid_x <= .68 and .19 <= mid_y <= .53
                    and angle <= 27 and size_ratio >= .58):
                score = abs(gap - .44) + abs(mid_x - .50) + abs(mid_y - .37)
                score += angle / 120 + (1 - size_ratio) * .25
                candidates.append((score, ((lx, ly), (rx, ry))))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def _similarity_points(eyes):
    left, right = np.asarray(eyes, dtype=np.float32)
    dx, dy = right - left
    return np.asarray((left, right, left + (-dy, dx)), dtype=np.float32)


def preprocess_rois(image, config):
    """Use the face-roi cell of Face_Classification_KNN_V2.ipynb."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    size = config["canvas_size"]
    ratio = min(1., config["detect_max_side"] / max(h, w))
    work = cv2.resize(gray, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                      interpolation=cv2.INTER_AREA) if ratio < 1 else gray
    search = cv2.equalizeHist(work)
    box = _face_box(search, config["face_cascade"])
    eyes = None
    for cascade in config["eye_cascades"]:
        eyes = _eye_pair(search, box, cascade)
        if eyes is not None:
            break
    sx, sy = w / work.shape[1], h / work.shape[0]
    if eyes is not None:
        original_eyes = np.asarray(eyes) * (sx, sy)
        target_eyes = np.asarray(config["target_eyes"]) * size
        transform = cv2.getAffineTransform(_similarity_points(original_eyes), _similarity_points(target_eyes))
    else:
        x, y, bw, bh = box
        scale_x, scale_y = size / (bw * sx), size / (bh * sy)
        transform = np.array(((scale_x, 0, -x * sx * scale_x),
                              (0, scale_y, -y * sy * scale_y)), dtype=np.float32)
    aligned = cv2.warpAffine(gray, transform, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
    rois = {}
    clahe = cv2.createCLAHE(**config["clahe"])
    for attribute, bounds in config["boxes_xyxy"].items():
        x1, y1, x2, y2 = [round(fraction * size) for fraction in bounds]
        region = aligned[y1:y2, x1:x2]
        rh, rw = config["size_hw"][attribute]
        interpolation = cv2.INTER_AREA if rh <= region.shape[0] and rw <= region.shape[1] else cv2.INTER_LINEAR
        rois[attribute] = clahe.apply(cv2.resize(region, (rw, rh), interpolation=interpolation))
    return rois


def feature_vector(gray, method, params):
    """Use the notebook's descriptor and final L2 normalization."""
    from skimage.feature import hog, local_binary_pattern

    if method == "HOG":
        vector = np.asarray(hog(gray, **params, feature_vector=True, channel_axis=None), dtype=np.float32)
    else:
        if method != "LBP" or params["method"] != "uniform" or params["histogram_norm"] != "l1_sqrt":
            raise ValueError(f"Unsupported descriptor configuration: {method}")
        points, radius = params["points"], params["radius"]
        lbp_image = local_binary_pattern(gray, points, radius, method=params["method"]).astype(np.intp)
        rows, columns = params["grid"]
        if min(gray.shape[0] // rows, gray.shape[1] // columns) < 1:
            raise ValueError("LBP cells must contain at least one pixel")
        histograms = []
        for band in np.array_split(lbp_image, rows, axis=0):
            for tile in np.array_split(band, columns, axis=1):
                hist = np.bincount(tile.ravel(), minlength=points + 2).astype(np.float32)
                histograms.append(np.sqrt(hist / tile.size))
        vector = np.concatenate(histograms)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


@dataclass(frozen=True)
class KNNVote:
    present: int
    share: float | None = None
    distance: float | None = None


@dataclass(frozen=True)
class SVMDecision:
    present: int
    margin: float | None = None


@lru_cache(maxsize=3)
def _cascade_hash(filename):
    return hashlib.sha256((Path(cv2.data.haarcascades) / filename).read_bytes()).hexdigest()


def _preprocess_hashes(config):
    if (config["version"], config["color"], config["warp"], config["resize"]) != (
            "eye_pair_then_face_box_v1", "BGR_to_gray_uint8", "linear_reflect_101", "area_down_linear_up"):
        raise ValueError("Unsupported classification preprocessing")
    names = (config["face_cascade"], *config["eye_cascades"])
    return {name: _cascade_hash(name) for name in names}


def _validate_feature_size(model, config, method, attribute, params):
    example = np.zeros(config["size_hw"][attribute], dtype=np.uint8)
    if feature_vector(example, method, params).size != model.n_features_in_:
        raise ValueError(f"Unexpected feature vector length for {method} {attribute}")


class FaceClassifier:
    def predict(self, rois, *, diagnostics=False):
        batches = []
        for attribute in ATTRIBUTES:
            matrix = np.stack([feature_vector(sample[attribute], self.method, self.params[attribute])
                               for sample in rois])
            batches.append(self._attribute_votes(self.models[attribute], matrix, diagnostics))
        return list(zip(*batches, strict=True))


class FaceKNN(FaceClassifier):
    family = "KNN"

    def __init__(self, bundles, method):
        from sklearn.neighbors import KNeighborsClassifier

        self.method = method.upper()
        self.preprocess = bundles["glasses"]["preprocess"]
        config = self.preprocess
        self.models, self.params = {}, {}
        hashes = _preprocess_hashes(config)
        for attribute in ATTRIBUTES:
            bundle = bundles[attribute]
            model = bundle["model"]
            if (bundle["version"] != 2 or bundle["attribute"] != attribute
                    or bundle["feature_method"] != self.method or bundle["vector_normalization"] != "l2"
                    or tuple(bundle["combined_class_names"]) != CLASS_NAMES
                    or bundle["binary_labels"] != {0: "no", 1: "yes"}
                    or bundle["combination"] != "glasses + 2 * mask"
                    or bundle["preprocess"] != config or bundle["cascade_sha256"] != hashes
                    or not isinstance(model, KNeighborsClassifier) or not np.array_equal(model.classes_, (0, 1))
                    or model.n_neighbors != bundle["k"] or model.weights != "uniform"
                    or model.effective_metric_ != "euclidean" or model.algorithm != "brute"):
                raise ValueError(f"Incompatible V2 bundle for {self.method} {attribute}")
            params = bundle["feature_params"]
            _validate_feature_size(model, config, self.method, attribute, params)
            model.n_jobs = 1
            self.models[attribute], self.params[attribute] = model, params

    @staticmethod
    def _attribute_votes(model, matrix, diagnostics):
        # Exact Euclidean search over the fitted reference matrix. Keep the
        # notebook estimator's tie behavior near the Kth-neighbor boundary.
        k = model.n_neighbors
        distances, indices = cv2.batchDistance(matrix, model._fit_X, cv2.CV_32F,
                                                normType=cv2.NORM_L2, K=min(k + 1, model.n_samples_fit_))
        counts = model._y[indices[:, :k]].sum(axis=1)
        winners = (2 * counts > k).astype(np.intp)
        close = distances[:, k] - distances[:, k - 1] <= 1e-4 if distances.shape[1] > k else np.zeros(len(matrix), bool)
        if close.any():
            winners[close] = model.predict(matrix[close])
        if not diagnostics:
            return [KNNVote(int(winner)) for winner in winners]
        shares = np.maximum(counts, k - counts) / k
        means = distances[:, :k].mean(axis=1)
        if close.any():
            shares[close] = model.predict_proba(matrix[close]).max(axis=1)
            means[close] = model.kneighbors(matrix[close])[0].mean(axis=1)
        return [KNNVote(int(winner), float(share), float(distance))
                for winner, share, distance in zip(winners, shares, means, strict=True)]


class ExperimentClassifier(FaceClassifier):
    def __init__(self, bundle, method, family):
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC

        self.method, self.family = method.upper(), family.upper()
        self.preprocess = bundle["preprocess"]
        if (bundle["experiment"] != "real_test_knn_svm" or tuple(bundle["class_names"]) != CLASS_NAMES
                or bundle["binary_labels"] != {0: "no", 1: "yes"}
                or bundle["combination"] != "glasses + 2 * mask" or bundle["vector_normalization"] != "l2"
                or bundle["cascade_sha256"] != _preprocess_hashes(self.preprocess)):
            raise ValueError("Incompatible experiment preprocessing or labels")
        params = bundle["feature_params"][self.method]
        self.models, self.params = {}, {}
        for attribute in ATTRIBUTES:
            key = self.method, self.family, attribute
            model = bundle["models"][key]
            selected = bundle["selected"][key]
            estimator = {"SVM": SVC, "KNN": KNeighborsClassifier}[self.family]
            if (not isinstance(model, estimator) or not np.array_equal(model.classes_, (0, 1))
                    or any(model.get_params()[name] != value for name, value in selected.items())):
                raise ValueError(f"Incompatible estimator for {self.method}-{self.family} {attribute}")
            _validate_feature_size(model, self.preprocess, self.method, attribute, params)
            self.models[attribute], self.params[attribute] = model, params
        if self.family == "KNN":
            for model in self.models.values():
                model.n_jobs = 1

    def _attribute_votes(self, model, matrix, diagnostics):
        if self.family == "SVM":
            matrix = np.ascontiguousarray(matrix, dtype=np.float64)
            if not diagnostics:
                return [SVMDecision(int(value)) for value in model.predict(matrix)]
            # Reuse the binary decision to avoid a second kernel pass in Debug.
            scores = model.decision_function(matrix)
            predicted = (scores > 0).astype(np.intp)
            boundary = scores == 0
            if boundary.any():
                predicted[boundary] = model.predict(matrix[boundary])
            return [SVMDecision(int(value), float(score))
                    for value, score in zip(predicted, scores, strict=True)]
        if (model.weights == "uniform" and model.effective_metric_ == "euclidean"
                and model.algorithm == "brute" and model.n_neighbors % 2):
            return FaceKNN._attribute_votes(model, matrix, diagnostics)
        predicted = model.predict(matrix)
        if not diagnostics:
            return [KNNVote(int(value)) for value in predicted]
        shares = model.predict_proba(matrix)[np.arange(len(matrix)), predicted]
        distances = model.kneighbors(matrix)[0].mean(axis=1)
        return [KNNVote(int(value), float(share), float(distance))
                for value, share, distance in zip(predicted, shares, distances, strict=True)]


@lru_cache(maxsize=1)
def _experiment_bundle():
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning
    import warnings

    path = ROOT / "models" / "experiment" / "face_knn_svm_experiment.joblib"
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(path)
    expected = bundle["versions"]["scikit-learn"]
    if expected != sklearn.__version__:
        raise ValueError(f"Experiment requires scikit-learn {expected}; installed {sklearn.__version__}")
    return bundle


def load_face_classifier(method, family="svm"):
    # Comparison uses both pipelines. Read the shared bundle only once.
    with _experiment_lock:
        return _load_face_classifier(method, family)


@lru_cache(maxsize=4)
def _load_face_classifier(method, family):
    try:
        return ExperimentClassifier(_experiment_bundle(), method, family)
    except Exception as exc:
        logger.warning("%s-%s classification unavailable: %s", method.upper(), family.upper(), exc)
        return None


def load_face_knn(method):
    with _model_locks[method]:
        return _load_face_knn(method)


@lru_cache(maxsize=2)
def _load_face_knn(method):
    try:
        import joblib

        directory = ROOT / "models" / "v2"
        bundles = {attr: joblib.load(directory / f"face_{method}_knn_{attr}_v2.joblib") for attr in ATTRIBUTES}
        return FaceKNN(bundles, method)
    except Exception as exc:
        logger.warning("V2 labels unavailable for %s: %s", method.upper(), exc)
        return None


def _combined_label(bits):
    glasses, mask = bits
    return DISPLAY_NAMES[glasses + 2 * mask]


@dataclass(eq=False)
class _FaceLabel:
    box: tuple
    track_id: int | None
    seen_at: float
    predicted_at: float = -math.inf
    skipped_at: float = -math.inf
    bits: tuple[int, int] | None = None
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))

    def observe(self, bits, now):
        if now - self.predicted_at > TRACK_GAP:
            self.votes.clear()
            self.bits = None
        self.predicted_at = now
        self.votes.append(bits)
        if self.bits is None:
            self.bits = bits
        counts = [sum(values) for values in zip(*self.votes)]
        self.bits = tuple(1 if count >= MIN_TRACK_VOTES else 0 if len(self.votes) - count >= MIN_TRACK_VOTES
                          else old for count, old in zip(counts, self.bits))

    @property
    def label(self):
        return _combined_label(self.bits) if self.bits is not None else None


def _source_crop(source, box, sx, sy):
    x1, y1, x2, y2 = box
    x1, y1, x2, y2 = math.floor(x1*sx), math.floor(y1*sy), math.ceil(x2*sx), math.ceil(y2*sy)
    height, width = source.shape[:2]
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(width, x2), min(height, y2)
    crop = source[top:max(top, bottom), left:max(left, right)]
    h, w = crop.shape[:2]
    if min(h, w) < MIN_FACE_SIZE:
        return crop, "Face too small"
    if w*h < .80 * (x2-x1) * (y2-y1):
        return crop, "Face clipped by image edge"
    return crop, None


def _image_quality(crop):
    h, w = crop.shape[:2]
    interpolation = cv2.INTER_AREA if min(h, w) >= 96 else cv2.INTER_LINEAR
    preview = cv2.resize(crop, (96, 96), interpolation=interpolation)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    if not 12 <= gray.mean() <= 243 or gray.std() < 8:
        return "Poor exposure or contrast"
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 12:
        return "Too blurred"
    return None


def _match_track(face, previous, anonymous):
    if face.track_id is not None:
        return next((i for i, track in enumerate(previous) if track.track_id == face.track_id), None)
    matches = [i for i, track in enumerate(previous)
               if track.track_id is None and overlap(track.box, face.box) >= .65
               and sum(overlap(track.box, other.box) >= .65 for other in anonymous) == 1]
    return matches[0] if len(matches) == 1 else None


def _debug_image(method, samples, now, *, family):
    shown = samples[:8]
    columns = min(2, len(shown))
    card_width, card_height, header = 420, 165, 30
    canvas = np.full((header + math.ceil(len(shown)/columns)*card_height, columns*card_width, 3), 24, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_color = (233, 233, 233)
    cv2.putText(canvas, f"{method.upper()}-{family}  |  {now:.2f}s  |  {len(shown)}/{len(samples)} faces sampled",
                (8, 20), font, .55, line_color, 1, cv2.LINE_AA)
    for i, (track, crop, rois, votes, reason) in enumerate(shown):
        left, top = (i % columns)*card_width, header + (i // columns)*card_height
        h, w = crop.shape[:2]
        if h and w:
            scale = 96/max(h,w)
            raw = cv2.resize(crop, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
            rh, rw = raw.shape[:2]
            canvas[top+20:top+20+rh, left+8:left+8+rw] = raw
        if rois is not None:
            for x, attribute in zip((114, 224), ATTRIBUTES, strict=True):
                gray = rois[attribute]
                rh, rw = gray.shape
                if rh > 72 or rw > 96:
                    gray = cv2.resize(gray, (96, 72), interpolation=cv2.INTER_NEAREST)
                    rh, rw = gray.shape
                canvas[top+20:top+20+rh, left+x:left+x+rw] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        lines = [("Source crop", 8, 14), ("Glasses input", 114, 14), ("Mask input", 224, 14)]
        if votes is not None:
            for name, vote, y in zip(ATTRIBUTES, votes, (101, 119), strict=True):
                present = "yes" if vote.present else "no"
                score = (f"SVM score {vote.margin:+.3f}" if isinstance(vote, SVMDecision)
                         else f"vote {vote.share:.0%}  |  mean d {vote.distance:.3f}")
                lines.append((f"{name}: {present}  |  {score}", 114, y))
        track_id = track.track_id if track.track_id is not None else "-"
        status = reason if votes is None else "Raw: " + _combined_label(tuple(vote.present for vote in votes))
        lines.append((f"Track {track_id}  {w}x{h}  |  {status}", 8, 137))
        state = track.label if reason is None else "Box only"
        lines.append((f"Display: {state}  ({len(track.votes)} samples)", 8, 157))
        for line, x, y in lines:
            cv2.putText(canvas, line, (left+x, top+y), font, .46, line_color, 1, cv2.LINE_AA)
    return canvas


class VideoFaceLabels:
    """Sample native crops periodically and stabilize each track's two attributes."""

    def __init__(self, classifier, *, debug_sink=None, async_predictions=False):
        self.classifier = classifier
        self.tracks = []
        self.debug_sink = debug_sink
        self.worker = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-classification")
                       if async_predictions and classifier is not None else None)
        self.pending = None

    def reset(self):
        self.tracks.clear()

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(cancel_futures=True)

    def _predict(self, batch):
        rois = [preprocess_rois(crop, self.classifier.preprocess) for _, crop in batch]
        predictions = self.classifier.predict(rois, diagnostics=self.debug_sink is not None)
        return [(track, crop, regions, votes)
                for (track, crop), regions, votes in zip(batch, rois, predictions, strict=True)]

    def _update_votes(self, predictions, visible, sampled_at, debug_samples):
        for track, crop, rois, votes in predictions:
            if track in visible:
                track.observe(tuple(vote.present for vote in votes), sampled_at)
                if self.debug_sink is not None:
                    debug_samples.append((track, crop, rois, votes, None))

    def labels(self, frame, faces, now, *, source_frame=None):
        if self.classifier is None:
            return [None] * len(faces)
        source = frame if source_frame is None else source_frame
        sy, sx = source.shape[0]/frame.shape[0], source.shape[1]/frame.shape[1]
        previous = [track for track in self.tracks if 0 <= now - track.seen_at <= TRACK_GAP]
        visible, usable, debug_samples = [], {}, []
        anonymous = [face for face in faces if face.track_id is None]
        for face in faces:
            match = _match_track(face, previous, anonymous)
            track = previous.pop(match) if match is not None else _FaceLabel(face.box, face.track_id, now)
            if match is not None and overlap(track.box, face.box) < .20:
                track = _FaceLabel(face.box, face.track_id, now)
            track.box, track.seen_at = face.box, now
            crop, reason = _source_crop(source, face.box, sx, sy)
            reason = reason or _image_quality(crop)
            visible.append((track, reason))
            if reason:
                if self.debug_sink is not None and now - track.skipped_at >= PREDICT_INTERVAL:
                    debug_samples.append((track, crop, None, None, reason))
                    track.skipped_at = now
            else:
                usable[track] = crop

        try:
            if self.pending is not None and self.pending[1].done():
                sampled_at, future = self.pending
                self.pending = None
                predictions = future.result()
                # A slow batch can finish after the next scan. Only tracks
                # that still match a usable face can receive its result.
                if now >= sampled_at:
                    self._update_votes(predictions, usable, sampled_at, debug_samples)
            if self.pending is None:
                due = [(track, crop) for track, crop in usable.items()
                       if now - track.predicted_at >= PREDICT_INTERVAL]
                if due and self.worker is not None:
                    # The renderer may draw into the source array after this call.
                    batch = [(track, crop.copy()) for track, crop in due]
                    self.pending = (now, self.worker.submit(self._predict, batch))
                elif due:
                    self._update_votes(self._predict(due), usable, now, debug_samples)
        except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
            logger.warning("Classification disabled for this video: %s", exc)
            self.classifier = None
            self.reset()
            return [None] * len(faces)
        self.tracks = [track for track, _ in visible] + previous
        if debug_samples:
            self.debug_sink(self.classifier.method.lower(),
                            _debug_image(self.classifier.method, debug_samples, now, family=self.classifier.family))
        return [None if reason else track.label for track, reason in visible]
