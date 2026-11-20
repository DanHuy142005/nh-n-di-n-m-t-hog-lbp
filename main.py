"""Local LBP/HOG face detection with mask/glasses estimates, images and datasets."""
import argparse
import math
import os
from dataclasses import replace
from pathlib import Path
import sys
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
    root = Path(__file__).resolve().parent
    dataset = root / "Dataset"
    if not dataset.is_dir():
        dataset = root / "ko sử dung" / "Dataset"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--method", choices=("lbp", "hog"), default="lbp")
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
    parser.add_argument("--faces-only", action="store_true", help="Disable mask/glasses analysis and Haar/eye support")
    parser.add_argument("--headless", action="store_true", help="Process without opening an OpenCV window")
    parser.add_argument("--max-frames", type=positive, help="Stop after N video frames or dataset images")
    parser.add_argument("--dataset", nargs="?", type=Path,
                        const=dataset, help="Evaluate an image directory (default: ko sử dung/Dataset)")
    parser.add_argument("--report", type=Path, help="New CSV path for --dataset")
    parser.add_argument("--save-images", type=Path, help="Save annotated dataset images to this directory")
    args = parser.parse_args(argv)
    if args.redetect_interval <= 0:
        parser.error('--redetect-interval must be > 0')
    if (args.report or args.save_images) and args.dataset is None:
        parser.error("--report and --save-images require --dataset")
    if args.dataset is not None and args.output:
        parser.error("Use --report/--save-images for a dataset, rather than --output")
    return args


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


def run(args):
    startup_at = time.perf_counter()
    try:
        import cv2
        from detectors import DetectorConfig, load_detector, detect_faces
        from utils import preprocess, draw_overlay, draw_webcam_stats, FPSMeter, VideoPlayback
        from helper import IMAGE_EXTENSIONS, read_image, write_image, VideoPaths
        from maskdetection import MaskDetector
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
    previous_cv_threads = None
    try:
        config = DetectorConfig(args.scale_factor, args.min_neighbors, tuple(args.min_size),
                                args.upsample,args.hog_threshold,not args.frontal_only)
        source = resolve_source(args.source) if args.dataset is None else None
        is_camera = isinstance(source,int)
        is_image = isinstance(source,str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS
        is_video = isinstance(source,str) and not is_image
        if is_video:
            # Decode, tracking and the detector run concurrently. Letting each
            # small OpenCV operation claim every core stalls the display thread.
            previous_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(min(2,max(1,previous_cv_threads)))
            config = replace(config,video_mode=True,video_detect_width=args.video_detect_width,
                             redetect_interval=args.redetect_interval)
        analyzer = detector = None
        if not (is_camera or is_video):
            analyzer = None if args.faces_only else MaskDetector(args.method, config)
            detector = (analyzer.face if analyzer else load_detector(args.method,
                        Path(__file__).resolve().parent / "models" / "lbpcascade_frontalface.xml"))
        if args.dataset is not None:
            from evaluation import run_dataset
            summary = run_dataset(args, detector, analyzer, config)
            return 1 if summary.errors else 0
        if is_image:
            output = args.output.expanduser().resolve() if args.output else None
            if output and (output == Path(source) or output.exists() or
                           not output.parent.is_dir() or output.suffix.lower() not in IMAGE_EXTENSIONS):
                raise RuntimeError("Image output must be a new image path in an existing directory")
            frame, gray = preprocess(read_image(source), args.resize_width, args.method)
            results = analyzer.detect(frame, gray) if analyzer else None
            boxes = [r.box for r in results] if results is not None else detect_faces(gray, detector, args.method, config,frame=frame)
            frame = draw_overlay(frame, boxes, args.method, None, results)
            print(f"Image faces: {len(boxes)}")
            for index, result in enumerate(results or [], 1):
                print(f"  Face {index}: {result.mask} | {result.glasses} | {result.source} | {result.box}")
            if output:
                write_image(output, frame)
                print(f"Image output: {output}")
            if not args.headless:
                cv2.imshow("Face Detection", frame)
                cv2.waitKey(0)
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
            from realtime import WebcamDetector, FaceOnlyAnalyzer, VideoDetector
            # Preview loads models on the worker after the first image.
            # Offline export analyzes synchronously on selected media frames.
            factory = (lambda: FaceOnlyAnalyzer(args.method,config)) if args.faces_only else (
                       lambda: MaskDetector(args.method,config))
            if async_stream:
                stream_detector = WebcamDetector(analyzer_factory=factory,method=args.method,
                                                  faces_only=args.faces_only)
            else:
                stream_detector = VideoDetector(factory,args.method,args.faces_only)
        meter = FPSMeter()
        while True:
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
            # Present the first image before even submitting model work. This
            # also avoids native model imports briefly contending with the UI.
            preview_only = async_stream and meter.frames == 0 and not args.headless
            if preview_only:
                results = []
            elif playback and not async_stream:
                results = stream_detector.process(frame,playback.position_seconds,detection_frame)
            else:
                results = (stream_detector.process(frame,detection_frame) if is_video
                           else stream_detector.process(frame))
            boxes = [r.box for r in results] if results is not None else detect_faces(gray, detector, args.method, config,frame=frame)
            frame = draw_overlay(frame, boxes, args.method, meter.fps,
                                 None if args.faces_only else results)
            if is_camera or is_video:
                stats = stream_detector.stats()
                frame = draw_webcam_stats(frame,args.method,meter.fps or meter.average,
                    len(boxes),stats['analysis_ms'],first_frame_seconds,stats['loading'],
                    video_seconds=playback.position_seconds if playback else None,
                    total_seconds=playback.total_seconds if playback else None,
                    source_fps=playback.fps if playback else None)
            duration = time.perf_counter() - start
            if output is not None:
                if writer is None:
                    writer = create_writer(cv2, writer_output, capture, frame)
                writer.write(frame)
            key = 0
            if not args.headless:
                cv2.imshow("Face Detection", frame)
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
        try:
            cv2.destroyAllWindows()
        except cv2.error as exc:
            print(f"Window cleanup warning: {exc}", file=sys.stderr)
        count = meter.frames if meter else 0
        average = f"{meter.average:.2f}" if meter and meter.average is not None else "N/A"
        face_average = f"{faces/count:.2f}" if count else "N/A"
        milliseconds = f"{processing/count*1000:.2f}" if count else "N/A"
        if args.dataset is None:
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
    """Choose a detector and launch a local source without CLI arguments."""
    import contextlib
    import io
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from threading import Thread

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Cannot open settings window: {exc}", file=sys.stderr)
        return 1
    root.title("Phát hiện khuôn mặt · Khẩu trang · Kính")
    def warm_runtime():
        # Import CPU libraries while the source picker is open. Never open the
        # webcam before Start; run() still reports any dependency error normally.
        try:
            import cv2
            import realtime
        except ImportError:
            pass
    Thread(target=warm_runtime,name='runtime-imports',daemon=True).start()
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=20)
    panel.grid()
    method = tk.StringVar(value="lbp")
    source = tk.StringVar(value="0")
    analyze = tk.BooleanVar(value=True)
    ttk.Label(panel, text="Chọn phương pháp", font=("Segoe UI", 13, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0,12))
    ttk.Radiobutton(panel, text="LBP", variable=method, value="lbp").grid(row=1,column=0,sticky="w")
    ttk.Radiobutton(panel, text="HOG (Dlib)", variable=method, value="hog").grid(row=1,column=1,sticky="w")
    ttk.Label(panel, text="Webcam (0, 1...) hoặc đường dẫn ảnh/video:").grid(
        row=2,column=0,columnspan=3,sticky="w",pady=(12,4))
    ttk.Entry(panel, textvariable=source, width=42).grid(row=3,column=0,columnspan=2,sticky="ew")

    def browse():
        path = filedialog.askopenfilename(parent=root, title="Chọn ảnh hoặc video",
            filetypes=[("Ảnh và video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"), ("Tất cả", "*.*")])
        if path:
            source.set(path)

    ttk.Button(panel, text="Chọn file", command=browse).grid(row=3,column=2,padx=(8,0))
    ttk.Checkbutton(panel, text="Phân tích khẩu trang/kính + hỗ trợ Haar và cặp mắt",
                    variable=analyze).grid(row=4,column=0,columnspan=3,sticky="w",pady=(12,0))
    ttk.Label(panel, text="Khẩu trang: khung xanh; không khẩu trang: khung cam.\n"
              "Chưa xác định: khung vàng. Webcam/video có thông số góc trái.\n"
              "Nhấn q/Esc để quay lại; ảnh tĩnh: nhấn phím bất kỳ.").grid(
                  row=5,column=0,columnspan=3,sticky="w",pady=12)

    def start(dataset=False):
        value = source.get().strip()
        if not value and not dataset:
            messagebox.showerror("Thiếu nguồn", "Nhập chỉ số webcam hoặc chọn ảnh/video.", parent=root)
            return
        arguments = ["--source", value, "--method", method.get()]
        if not analyze.get():
            arguments.append("--faces-only")
        if dataset:
            from datetime import datetime
            directory = Path(__file__).resolve().parent / "artifacts"
            directory.mkdir(exist_ok=True)
            report = directory / f"dataset_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
            arguments.extend(["--dataset", "--report", str(report)])
        args = parse_args(arguments)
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
            messagebox.showerror("Không chạy được", errors.getvalue() or
                "Không thể mở nguồn hoặc detector. Kiểm tra môi trường cài đặt.", parent=root)
        elif dataset:
            messagebox.showinfo("Kết quả Dataset", f"Đã lưu các ảnh đã xử lý vào báo cáo:\n{report}", parent=root)

    ttk.Button(panel, text="Bắt đầu", command=start).grid(row=6,column=0,columnspan=2,sticky="ew")
    ttk.Button(panel, text="Thoát", command=root.destroy).grid(row=6,column=2,padx=(8,0))
    ttk.Button(panel, text="Kiểm tra Dataset → báo cáo CSV", command=lambda: start(True)).grid(
        row=7,column=0,columnspan=3,sticky="ew",pady=(10,0))
    root.mainloop()
    return 0


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        return run(parse_args(arguments))
    try:
        return launch_app()
    except ImportError as exc:
        print(f"Missing GUI dependency: {exc}. Install Python with Tcl/Tk support.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
