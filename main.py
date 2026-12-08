"""Local LBP/HOG face detection with mask/glasses support for webcam and video."""
import argparse
from concurrent.futures import Future
import math
import os
from dataclasses import replace
from pathlib import Path
import sys
from threading import Thread
import time


def nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return result


def positive(value):
    result = nonnegative(value)
    if result == 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return result


def scale_factor(value):
    result = float(value)
    if not math.isfinite(result) or result <= 1:
        raise argparse.ArgumentTypeError("must be finite and > 1")
    return result


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("must be finite")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", default="0")
    parser.add_argument("--method", choices=("lbp", "hog"), default="lbp")
    parser.add_argument("--classifier", choices=("svm", "knn"), default="svm",
                        help="Accessory classifier from the experiment bundle (default: svm)")
    parser.add_argument("--resize-width", type=nonnegative, default=640)
    parser.add_argument("--scale-factor", type=scale_factor, default=1.1)
    parser.add_argument("--min-neighbors", type=nonnegative, default=4)
    parser.add_argument("--min-size", nargs=2, type=positive, default=(24,24), metavar=("W","H"))
    parser.add_argument("--upsample", type=nonnegative, default=0,
                        help="HOG image pyramid upsampling; 0 matches the webcam example")
    parser.add_argument("--hog-threshold", type=finite_float, default=.15,
                        help="Minimum native HOG score (higher reduces weak detections)")
    parser.add_argument("--frontal-only",action="store_true",
                        help="Disable extra LBP profile and rotated-face scans")
    parser.add_argument('--video-detect-width',type=nonnegative,default=960,
                        help='Independent video detection width; 0 keeps native resolution')
    parser.add_argument('--redetect-interval',type=finite_float,default=.6,
                        help='Video full-frame reacquisition interval in seconds')
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report-dir", type=Path, help="Write a video analysis session to an empty directory")
    parser.add_argument("--compare", action="store_true", help="Analyze the same video independently with HOG and LBP")
    parser.add_argument("--face-crops", action="store_true", help="Save the first face crop for each track")
    parser.add_argument("--blur", action="store_true", help="Blur detected faces in the exported analysis video")
    parser.add_argument("--headless", action="store_true", help="Process without opening an OpenCV window")
    parser.add_argument("--max-frames", type=positive, help="Stop after N video frames")
    args = parser.parse_args(argv)
    if args.redetect_interval <= 0:
        parser.error('--redetect-interval must be > 0')
    if (args.compare or args.face_crops or args.blur) and args.report_dir is None:
        parser.error('--compare, --face-crops and --blur require --report-dir')
    if args.report_dir is not None and (args.source.isdecimal() or args.output is not None):
        parser.error('--report-dir requires a video file and writes its own MP4 output')
    return args


def detector_config(args):
    from detectors import DetectorConfig
    return DetectorConfig(args.scale_factor,args.min_neighbors,tuple(args.min_size),
                          args.upsample,args.hog_threshold,not args.frontal_only,
                          video_detect_width=args.video_detect_width,
                          redetect_interval=args.redetect_interval)


def run_analysis(args):
    import sqlite3
    from threading import Event
    try:
        from video_analysis import analyze_video
        methods = ("hog","lbp") if args.compare else (args.method,)
        result = analyze_video(args.source,args.report_dir,methods,config=detector_config(args),
                               width=args.resize_width,crops=args.face_crops,blur=args.blur,
                               cancel=Event(),max_frames=args.max_frames,classifier_family=args.classifier)
        print(f"Analysis saved: {result}")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError,RuntimeError,ValueError,ImportError,sqlite3.Error) as exc:
        print(f"Analysis error: {exc}",file=sys.stderr)
        return 1


def resolve_source(value):
    if value.isascii() and value.isdecimal():
        return int(value)
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"Image/video not found: {path}")
    return str(path)


def validate_output(path, source):
    if path is None:
        return None
    path = path.expanduser().resolve()
    if isinstance(source, str) and path == Path(source).resolve():
        raise RuntimeError("Output must differ from input")
    if path.exists():
        raise RuntimeError(f"Output already exists: {path}")
    if path.suffix.lower() not in (".avi", ".mp4"):
        raise RuntimeError("Output extension must be .avi or .mp4")
    if not path.parent.is_dir():
        raise RuntimeError(f"Output directory not found: {path.parent}")
    return path


def create_writer(cv2, path, capture, frame):
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
        print("Warning: invalid source FPS; output uses 25 FPS", file=sys.stderr)
    codec = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps,
                             (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open video writer: {path}")
    return writer


def open_webcam(index):
    """Prefer DirectShow on Windows; retry the default backend if needed."""
    import cv2
    backends = (cv2.CAP_DSHOW,cv2.CAP_ANY) if os.name == 'nt' else (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(index,backend)
        try:
            if capture.isOpened():
                # Avoid resetting an already matching camera mode: each set()
                # may renegotiate the stream and delay its first image.
                for prop,value in ((cv2.CAP_PROP_FRAME_WIDTH,640),
                                   (cv2.CAP_PROP_FRAME_HEIGHT,480),
                                   (cv2.CAP_PROP_FPS,30)):
                    actual = capture.get(prop)
                    if math.isfinite(actual) and actual > 0 and abs(actual-value) > .5:
                        capture.set(prop,value)
                buffered = capture.get(cv2.CAP_PROP_BUFFERSIZE)
                if math.isfinite(buffered) and buffered > 1:
                    capture.set(cv2.CAP_PROP_BUFFERSIZE,1)
                ok,frame = capture.read()
                if ok and frame is not None and frame.size:
                    return capture,frame
        except cv2.error:
            # Some camera drivers raise instead of returning a failed read.
            # Release this backend and try the default one below.
            pass
        except BaseException:
            capture.release()
            raise
        capture.release()
    raise RuntimeError(f'Cannot open/read webcam: {index}')


def run(args, *, frame_sink=None, stop_event=None, fps_sink=None, show_face_details=True, knn_debug_sink=None):
    startup_at = time.perf_counter()
    try:
        import cv2
        from utils import (preprocess, draw_overlay, draw_webcam_stats, FPSMeter,
                           PreviewWindow, VideoPlayback, ProcessingFPS)
        from helper import IMAGE_EXTENSIONS, read_image, write_image, VideoPaths
        from maskdetection import MaskDetector
        from face_classification import VideoFaceLabels, load_face_classifier
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Install requirements.txt", file=sys.stderr)
        return 1
    capture = writer = meter = stream_detector = None
    video_paths = None
    faces = 0
    processing = 0.0
    status = 0
    first_frame_seconds = None
    playback = None
    preview = None
    labeler = None
    previous_cv_threads = None
    try:
        config = detector_config(args)
        source = resolve_source(args.source)
        is_camera = isinstance(source,int)
        is_image = isinstance(source,str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS
        is_video = isinstance(source,str) and not is_image
        if frame_sink is not None and is_image:
            raise ValueError("The embedded preview accepts webcam or video")
        if is_camera or is_video:
            # Decode, tracking and the detector run concurrently. Letting each
            # small OpenCV operation claim every core stalls the display thread.
            previous_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(min(2,max(1,previous_cv_threads)))
        if is_video:
            config = replace(config,video_mode=True,video_detect_width=args.video_detect_width,
                             redetect_interval=args.redetect_interval)
        if is_image:
            analyzer = MaskDetector(args.method,config)
            output = args.output.expanduser().resolve() if args.output else None
            if output and (output == Path(source) or output.exists() or
                           not output.parent.is_dir() or output.suffix.lower() not in IMAGE_EXTENSIONS):
                raise RuntimeError("Image output must be a new image path in an existing directory")
            raw_frame = read_image(source)
            frame, gray = preprocess(raw_frame, args.resize_width, args.method)
            results = analyzer.detect(frame, gray)
            boxes = [r.box for r in results]
            labels = []
            if results:
                labeler = VideoFaceLabels(load_face_classifier(args.method, args.classifier))
                labels = labeler.labels(frame, results, 0., source_frame=raw_frame)
            frame = draw_overlay(frame, boxes, args.method, None, results, face_labels=labels)
            print(f"Image faces: {len(boxes)}")
            for index, (result, label) in enumerate(zip(results, labels, strict=True), 1):
                print(f"  Face {index}: {result.source} | {result.box}" + (f" | {label}" if label else ""))
            if output:
                write_image(output, frame)
                print(f"Image output: {output}")
            if not args.headless:
                preview = PreviewWindow("Face Detection", frame)
                while preview.show(frame) and cv2.waitKey(50) < 0:
                    pass
            return 0
        output = validate_output(args.output, source)
        video_paths = VideoPaths()
        writer_output = video_paths.output(output) if output else None
        initial_frame = None
        if is_camera:
            capture,initial_frame = open_webcam(source)
        else:
            capture = cv2.VideoCapture(video_paths.source(source))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source: {args.source}")
        async_stream = is_camera or (is_video and not args.headless and output is None)
        if is_video:
            playback = VideoPlayback(capture.get(cv2.CAP_PROP_FPS),capture.get(cv2.CAP_PROP_FRAME_COUNT),
                                     realtime=not args.headless,allow_drop=output is None)
        if is_camera or is_video:
            from realtime import WebcamDetector, VideoDetector
            factory = lambda: MaskDetector(args.method,config)
            if async_stream and is_video and args.method == 'hog':
                # Dlib's native model loading blocks Python briefly even on
                # another thread. Complete it before showing the first frame.
                stream_detector = WebcamDetector(factory(), method=args.method)
            elif async_stream:
                stream_detector = WebcamDetector(analyzer_factory=factory,method=args.method,
                                                 keep_first_frame=is_video)
            else:
                stream_detector = VideoDetector(factory,args.method)
        meter = FPSMeter()
        processing_fps = ProcessingFPS() if fps_sink is not None else None
        classify_faces = not args.headless or output is not None or frame_sink is not None
        async_labels = async_stream and output is None
        pending_classifier = None
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if initial_frame is not None:
                ret,frame = True,initial_frame
                initial_frame = None
            else:
                ret, frame = playback.read(capture) if playback else capture.read()
            if not ret or frame is None or frame.size == 0:
                if meter.frames == 0:
                    raise RuntimeError(f"Cannot read first frame: {args.source}")
                if isinstance(source, int):
                    print("Warning: webcam frame lost", file=sys.stderr)
                    status = 1
                break
            start = time.perf_counter()
            detection_frame = None
            raw_frame = frame
            frame, gray = preprocess(frame,args.resize_width,args.method,fast=is_video,make_gray=False)
            if is_video:
                # Decode once. Resize detailed input only when an analysis is
                # actually consumed, not on every displayed UHD frame.
                raw_frame = raw_frame.copy() if raw_frame is frame else raw_frame
                width = min(raw_frame.shape[1],args.video_detect_width) if args.video_detect_width else raw_frame.shape[1]
                detection_frame = (lambda source=raw_frame,width=width:
                    cv2.resize(source,(width,round(source.shape[0]*width/source.shape[1])),interpolation=cv2.INTER_AREA)
                    if width != source.shape[1] else source)
            # Present the first image before submitting detection work.
            preview_only = async_stream and meter.frames == 0 and not args.headless
            first_video_sample = frame.copy() if preview_only and is_video else None
            if preview_only:
                results = []
            elif playback and not async_stream:
                results = stream_detector.process(frame,playback.position_seconds,detection_frame)
            else:
                results = (stream_detector.process(frame,detection_frame) if is_video
                           else stream_detector.process(frame))
            boxes = [r.box for r in results]
            face_labels = [None] * len(results)
            if classify_faces and results and labeler is None:
                if async_labels:
                    if pending_classifier is None:
                        pending_classifier = Future()

                        def prepare_classifier():
                            pending_classifier.set_result(load_face_classifier(args.method, args.classifier))

                        Thread(target=prepare_classifier, name="face-classifier-load", daemon=True).start()
                    if pending_classifier.done():
                        labeler = VideoFaceLabels(pending_classifier.result(), debug_sink=knn_debug_sink,
                                                  async_predictions=True)
                else:
                    labeler = VideoFaceLabels(load_face_classifier(args.method, args.classifier), debug_sink=knn_debug_sink)
            if labeler is not None:
                timestamp = playback.position_seconds if playback else start - startup_at
                face_labels = labeler.labels(frame, results, timestamp, source_frame=raw_frame)
            frame = draw_overlay(frame, boxes, args.method, meter.fps, results,
                                 show_labels=show_face_details, face_labels=face_labels)
            if not args.headless:
                stats = stream_detector.stats()
                displayed_fps = (processing_fps.value if processing_fps is not None else meter.fps or meter.average)
                draw_webcam_stats(frame,args.method,displayed_fps,len(boxes),
                    stats['analysis_ms'],first_frame_seconds,stats['loading'],
                    video_seconds=playback.position_seconds if playback else None,
                    total_seconds=playback.total_seconds if playback else None,
                    source_fps=playback.fps if playback else None)
            duration = time.perf_counter() - start
            if output is not None:
                if writer is None:
                    writer = create_writer(cv2, writer_output, capture, frame)
                writer.write(frame)
            key = 0
            if fps_sink is not None:
                fps_sink(args.method,playback.fps if playback else None,processing_fps.update(duration))
            if frame_sink is not None:
                frame_sink(frame, results)
                if first_video_sample is not None:
                    playback.started = playback.clock()
                    stream_detector.process(first_video_sample,detection_frame)
                if playback is not None:
                    delay = playback.delay_ms()/1000
                    if stop_event is None:
                        time.sleep(delay)
                    else:
                        stop_event.wait(delay)
            elif not args.headless:
                if preview is None:
                    preview = PreviewWindow("Face Detection", frame)
                if not preview.show(frame):
                    break
                if first_video_sample is not None:
                    # Start playback at the first displayed image. The worker
                    # keeps the clean first frame while playback advances.
                    playback.started = playback.clock()
                    stream_detector.process(first_video_sample,detection_frame)
                key = playback.wait_key() if playback else cv2.waitKey(1) & 0xFF
            if first_frame_seconds is None:
                first_frame_seconds = time.perf_counter()-startup_at
            processing += duration
            faces += len(boxes)
            meter.update()
            if key in (ord("q"), 27) or (args.max_frames and meter.frames >= args.max_frames):
                break
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        status = 1
    finally:
        if labeler is not None:
            labeler.close()
        if stream_detector:
            try:
                stream_detector.close()
            except RuntimeError as exc:
                print(f"Detector cleanup warning: {exc}",file=sys.stderr)
                status = 1
        for resource in (writer, capture):
            if resource is not None:
                try:
                    resource.release()
                except Exception as exc:
                    print(f"Cleanup warning: {exc}", file=sys.stderr)
                    status = 1
        if video_paths:
            try:
                video_paths.close()
            except OSError as exc:
                print(f"Video output error: {exc}", file=sys.stderr)
                status = 1
        if previous_cv_threads is not None:
            cv2.setNumThreads(previous_cv_threads)
        if frame_sink is None:
            try:
                cv2.destroyAllWindows()
            except cv2.error as exc:
                print(f"Window cleanup warning: {exc}", file=sys.stderr)
        count = meter.frames if meter else 0
        average = f"{meter.average:.2f}" if meter and meter.average is not None else "N/A"
        face_average = f"{faces/count:.2f}" if count else "N/A"
        milliseconds = f"{processing/count*1000:.2f}" if count else "N/A"
        print(f"Source: {args.source} | Method: {args.method}")
        if meter:
            if first_frame_seconds is not None:
                kind = 'webcam' if is_camera else 'video'
                print(f"First {kind} frame: {first_frame_seconds:.3f} s")
            if playback:
                print(f"Video FPS: {playback.fps:.2f} | Skipped preview frames: {playback.skipped}")
                print(f"Video detection: width={config.video_detect_width}, reacquire={config.redetect_interval:.2f}s, fine_upsample={max(1,config.upsample) if args.method == 'hog' else 0}")
            print(f"Config: resize={args.resize_width}, scale={args.scale_factor}, neighbors={args.min_neighbors}, min_size={args.min_size}, upsample={args.upsample}")
            print(f"Frames: {count} | Faces/frame: {face_average} | Average FPS: {average} | Processing ms/frame: {milliseconds}")
            if stream_detector:
                analyses = stream_detector.analyses
                scan_ms = stream_detector.analysis_seconds/max(1,analyses)*1000
                kind = 'Background' if async_stream else 'Sampled video'
                print(f"{kind} analyses: {analyses} | Analysis ms/update: {scan_ms:.2f}")
    return status


def launch_app():
    """Open Face Studio and keep the existing live preview available."""
    import contextlib
    import io
    import tkinter as tk
    from tkinter import messagebox
    from studio import VideoStudio

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Cannot open settings window: {exc}", file=sys.stderr)
        return 1

    def preview(source, method, *, frame_sink=None, stop_event=None, fps_sink=None, knn_debug_sink=None):
        if not source:
            messagebox.showerror("Thi?u ngu?n", "Nh?p ch? s? webcam ho?c ch?n ?nh/video.", parent=root)
            return
        args = parse_args(["--source",source,"--method",method])
        if frame_sink is not None:
            return run(args,frame_sink=frame_sink,stop_event=stop_event,fps_sink=fps_sink,
                       show_face_details=False,knn_debug_sink=knn_debug_sink)
        errors = io.StringIO()
        root.withdraw()
        try:
            with contextlib.redirect_stderr(errors):
                status = run(args)
        finally:
            root.deiconify()
        if errors.getvalue():
            print(errors.getvalue(), file=sys.stderr, end="")
        if status:
            messagebox.showerror("Kh?ng ch?y ???c", errors.getvalue() or
                "Kh?ng th? m? ngu?n ho?c detector.", parent=root)

    VideoStudio(root,preview)
    root.mainloop()
    return 0


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        args = parse_args(arguments)
        return run_analysis(args) if args.report_dir else run(args)
    try:
        return launch_app()
    except ImportError as exc:
        print(f"Missing GUI dependency: {exc}. Install requirements.txt and Python with Tcl/Tk.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
