"""Python equivalents of helper.h, including Unicode-safe OpenCV file I/O."""
from dataclasses import dataclass
from pathlib import Path
import re
import os
import shutil
import tempfile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
ARCHIVE_ROOT = ROOT / "ko sử dung"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_cascade(path, name="cascade"):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Missing {name} XML: {path}")
    try:
        storage = cv2.FileStorage(path.read_text(encoding="utf-8-sig"),
                                  cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            cascade = cv2.CascadeClassifier()
            cascade.read(storage.getFirstTopLevelNode())
        finally:
            storage.release()
        if cascade.empty():
            raise RuntimeError(f"Empty or invalid {name} XML: {path}")
        return cascade
    except (cv2.error, SystemError, UnicodeError) as exc:
        raise RuntimeError(f"Invalid {name} XML: {path}") from exc


def read_image(path):
    """imread cannot reliably open Vietnamese Windows paths; decode bytes instead."""
    path = Path(path)
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error) as exc:
        raise RuntimeError(f"Cannot read image: {path}") from exc
    if image is None or image.size == 0:
        raise RuntimeError(f"Invalid image: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


class VideoPaths:
    """Stage non-ASCII Windows video paths for OpenCV's FFmpeg backend.

    Input hard links avoid copying large videos on the same volume. Output is
    copied to its requested Unicode name only after the VideoWriter is released.
    Images/XML use byte APIs and do not need staging.
    """

    def __init__(self):
        self.temporary = None
        self.outputs = []
        self.input_count = 0

    def _directory(self):
        if self.temporary is None:
            self.temporary = tempfile.TemporaryDirectory(prefix="face_video_")
        directory = Path(self.temporary.name)
        if not str(directory).isascii():
            raise RuntimeError("OpenCV video staging requires an ASCII TEMP/TMP directory on Windows")
        return directory

    def source(self, value):
        if not isinstance(value, str) or os.name != "nt" or value.isascii():
            return value
        original = Path(value).resolve()
        self.input_count += 1
        staged = self._directory() / f"input-{self.input_count}{original.suffix}"
        try:
            os.link(original, staged)
        except OSError:
            shutil.copyfile(original, staged)
        return str(staged)

    def output(self, path):
        if os.name != "nt" or str(path).isascii():
            return path
        staged = self._directory() / f"output-{len(self.outputs)+1}{path.suffix}"
        self.outputs.append((staged, path))
        return staged

    def close(self):
        try:
            for staged, target in self.outputs:
                if staged.is_file():
                    with staged.open("rb") as source, target.open("xb") as destination:
                        shutil.copyfileobj(source, destination)
        finally:
            if self.temporary:
                self.temporary.cleanup()


@dataclass(frozen=True)
class DatasetImage:
    path: Path
    masked: bool | None
    image_id: str
    faces: int | None


def get_file_names(directory):
    """Read metadata only for reporting; detection never receives dataset labels."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise RuntimeError(f"Dataset directory not found: {directory}")
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = re.fullmatch(r"(with|without)_mask_(\d+)_count_(\d+)", path.stem, re.I)
        files.append(DatasetImage(path, match[1].lower() == "with" if match else None,
                                  match[2] if match else path.stem,
                                  int(match[3]) if match else None))
    if not files:
        raise RuntimeError(f"No images found in: {directory}")
    return files
