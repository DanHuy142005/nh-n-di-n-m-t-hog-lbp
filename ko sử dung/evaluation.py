"""Dataset/CSV equivalent of main.cpp; labels are used only after detection."""
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2

from detectors import detect_faces
from helper import get_file_names, read_image, write_image
from utils import preprocess, draw_overlay


@dataclass
class DatasetSummary:
    images: int = 0
    expected_faces: int = 0
    detected_faces: int = 0
    mask: int = 0
    no_mask: int = 0
    unknown: int = 0
    missed_faces: int = 0
    extra_detections: int = 0
    correct_count_images: int = 0
    classified: int = 0
    correct: int = 0
    errors: int = 0
    cancelled: bool = False


def run_dataset(args, detector, analyzer, config):
    files = get_file_names(args.dataset)
    report = args.report.expanduser().resolve() if args.report else None
    if report and (report.exists() or not report.parent.is_dir()):
        raise RuntimeError(f"CSV must be a new file in an existing directory: {report}")
    image_dir = args.save_images.expanduser().resolve() if args.save_images else None
    if image_dir:
        image_dir.mkdir(parents=True, exist_ok=True)
        for item in files:
            relative = item.path.relative_to(Path(args.dataset).expanduser().resolve())
            if (image_dir / relative.with_suffix('.png')).exists():
                raise RuntimeError(f"Annotated image already exists: {image_dir / relative.with_suffix('.png')}")
    summary = DatasetSummary()
    stream = report.open("x", newline="", encoding="utf-8-sig") if report else None
    try:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(("File", "File Type", "Image ID", "Ground Truth Faces",
                             "Detected Faces", "Missed Faces", "Extra Detections",
                             "Masked Faces", "Non-masked Faces", "Unknown Masks",
                             "Glasses Estimates", "No Glasses Estimates", "Unknown Glasses", "Error"))
        for index, item in enumerate(files, 1):
            if args.max_frames and summary.images >= args.max_frames:
                break
            error = ""
            results = []
            boxes = []
            frame = None
            try:
                frame, gray = preprocess(read_image(item.path), args.resize_width, args.method)
                if analyzer:
                    results = analyzer.detect(frame, gray)
                    boxes = [result.box for result in results]
                else:
                    boxes = detect_faces(gray, detector, args.method, config,frame=frame)
            except (RuntimeError, OSError, ValueError, cv2.error) as exc:
                error = str(exc)
                summary.errors += 1
                print(f"Skipped {item.path.name}: {exc}")
            masks = sum(result.mask == "Mask" for result in results)
            non_masks = sum(result.mask == "No mask" for result in results)
            unknown = len(boxes)-masks-non_masks
            missed = max(0, item.faces-len(boxes)) if item.faces is not None else 0
            extra = max(0, len(boxes)-item.faces) if item.faces is not None else 0
            summary.images += 1
            summary.expected_faces += item.faces or 0
            summary.detected_faces += len(boxes)
            summary.mask += masks
            summary.no_mask += non_masks
            summary.unknown += unknown
            summary.missed_faces += missed
            summary.extra_detections += extra
            if item.faces is not None and len(boxes) == item.faces and not error:
                summary.correct_count_images += 1
            # Classification can be attributed without face annotations only for
            # single-face images with exactly one detection. Even then this is
            # a diagnostic, not verified localisation accuracy.
            if item.faces == 1 and len(boxes) == 1 and item.masked is not None and masks+non_masks == 1:
                summary.classified += 1
                summary.correct += int(bool(masks) == item.masked)
            if writer:
                writer.writerow((str(item.path), "With Mask" if item.masked is True else
                    "Without Mask" if item.masked is False else "Unknown", item.image_id,
                    item.faces if item.faces is not None else "", len(boxes), missed, extra,
                    masks, non_masks, unknown,
                    sum(r.glasses == "Glasses?" for r in results),
                    sum(r.glasses == "No glasses?" for r in results),
                    sum(r.glasses == "Unknown" for r in results), error))
            if frame is not None and (image_dir or not args.headless):
                draw_overlay(frame, boxes, args.method, None, results if analyzer else None)
                if image_dir:
                    relative = item.path.relative_to(Path(args.dataset).expanduser().resolve())
                    target = image_dir / relative.with_suffix('.png')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_image(target, frame)
                if not args.headless:
                    cv2.imshow("Face Detection", frame)
                    if cv2.waitKey(100) & 0xFF in (ord('q'), 27):
                        summary.cancelled = True
                        break
            if index % 25 == 0:
                print(f"Dataset: {index}/{len(files)} images")
    finally:
        if stream:
            stream.close()
    print(f"Dataset images: {summary.images} | Expected faces: {summary.expected_faces} | Detected: {summary.detected_faces}")
    print(f"Mask: {summary.mask} | No mask: {summary.no_mask} | Unknown: {summary.unknown}")
    print(f"Count deficits: {summary.missed_faces} | Extra detections: {summary.extra_detections} | Images with expected count: {summary.correct_count_images}")
    print(f"Single-face classification diagnostic: {summary.correct}/{summary.classified} (excludes unknowns/missing/extra detections)")
    print("Counts cannot establish localisation accuracy; dataset has no face boxes or glasses labels.")
    if report:
        print(f"CSV: {report}")
    return summary
