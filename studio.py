"""Dark desktop workspace for local video analysis and comparison."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from uuid import uuid4
import math
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2

from detectors import DetectorConfig
from helper import IMAGE_EXTENSIONS, VideoPaths, read_image
from video_analysis import analyze_video


BG = "#0c1518"
CARD = "#142125"
LINE = "#293a3d"
INK = "#ecf4f1"
MUTED = "#9eaeae"
ACCENT = "#84e2bc"
METRIC_TITLES = ("Số mặt trong frame", "FPS xử lý trung bình", "ms/frame")
METHOD_TITLES = {"lbp": "LBP", "hog": "HOG (Dlib)"}
VIDEO_FIELDS = (
    ("format", "Định dạng"),
    ("resolution", "Độ phân giải"),
    ("fps", "FPS gốc"),
    ("duration", "Thời lượng"),
    ("total", "Tổng frame"),
    ("processed", "Frame đã xử lý"),
    ("method", "Thuật toán đang dùng"),
)
ANALYSIS_CONFIG = DetectorConfig(scale_factor=1.16, video_detect_width=640, redetect_interval=.8)


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int
    codec: str

    @classmethod
    def read(cls, capture):
        def get(prop):
            value = capture.get(prop)
            return value if math.isfinite(value) and value > 0 else 0

        tag = int(get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((tag >> shift) & 255) for shift in (0, 8, 16, 24)).rstrip("\0")
        return cls(int(get(cv2.CAP_PROP_FRAME_WIDTH)), int(get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   get(cv2.CAP_PROP_FPS), int(get(cv2.CAP_PROP_FRAME_COUNT)),
                   codec if codec.isprintable() else "")


def video_time(seconds):
    minutes, tenths = divmod(round(max(0,seconds)*10),600)
    return f"{minutes:02d}:{tenths/10:04.1f}"


class VideoSurface(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, background="#080f11", highlightthickness=0, width=1, height=1)
        self.frame = None
        self.photo = None
        self.item = self.create_image(0, 0)
        self.bind("<Configure>", lambda _: self.paint())

    def show(self, frame=None):
        self.frame = frame
        self.paint()

    def paint(self):
        w, h = self.winfo_width(), self.winfo_height()
        self.coords(self.item, w//2, h//2)
        if self.frame is None or min(w, h) < 2:
            self.itemconfigure(self.item, image="")
            self.photo = None
            return
        ih, iw = self.frame.shape[:2]
        scale = min(w/iw, h/ih)
        size = (max(1, round(iw*scale)), max(1, round(ih*scale)))
        image = self.frame if size == (iw, ih) else cv2.resize(self.frame, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        payload = f"P6\n{size[0]} {size[1]}\n255\n".encode() + rgb.tobytes()
        self.photo = tk.PhotoImage(data=payload, format="PPM", master=self)
        self.itemconfigure(self.item, image=self.photo)


class VideoStudio:
    def __init__(self, root, preview):
        self.root, self.preview = root, preview
        self.source = tk.StringVar(master=root, value="0")
        self.method = tk.StringVar(master=root, value="lbp")
        self.blur = tk.BooleanVar(master=root, value=False)
        self.knn_debug = tk.BooleanVar(master=root, value=False)
        self.notice = tk.StringVar(master=root, value="Chọn video để phân tích hoặc mở webcam để xem trực tiếp.")
        self.metrics = [tk.StringVar(master=root, value="—") for _ in METRIC_TITLES]
        self.video_fields = {key: tk.StringVar(master=root, value="—") for key, _ in VIDEO_FIELDS}
        self.seek_position = tk.DoubleVar(master=root)
        self.play_time = tk.StringVar(master=root, value="— / —")
        self.seek_timer = None
        self.raw_video = None
        self.video_info = None
        self.info_source = None
        self.metrics_due = 0.
        self.videos = {}
        self.video_paths = VideoPaths()
        self.exported_videos = {}
        self.frame = -1
        self.next_video_frame = 0
        self.watching = False
        self.deadline = 0.
        self.play_timer = None
        self.job = None
        self.live_source = None
        self.cancel = Event()
        self.closing = False
        self.progress = Queue(maxsize=1)
        self.finished = Queue()
        self.knn_debug_window = None
        self.knn_debug_surfaces = {}
        self.knn_debug_frames = {}
        self.knn_debug_lock = Lock()
        self.actions = []
        self._layout()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self._escape)

    def _layout(self):
        r = self.root
        r.title("Face Studio")
        r.configure(bg=BG)
        r.minsize(900, 580)
        screen_width, screen_height = r.winfo_screenwidth(), r.winfo_screenheight()
        width = max(900, min(1120, round(screen_width*.9)))
        height = max(580, min(740, round(screen_height*.86)))
        x, y = max(0,(screen_width-width)//2), max(0,(screen_height-height-44)//2)
        r.geometry(f"{width}x{height}+{x}+{y}")
        r.columnconfigure(0, weight=1)
        r.rowconfigure(1, weight=1)
        style = ttk.Style(r)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BG, foreground=INK)
        style.configure("Card.TFrame", background=CARD)
        style.configure("Card.TLabel", background=CARD, foreground=INK)
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED)
        style.configure("TButton", padding=(11, 7), background="#1f3034", bordercolor=LINE, foreground=INK,
                        lightcolor="#1f3034", darkcolor="#1f3034")
        style.map("TButton", background=[("active", "#2b4145")], foreground=[("disabled", MUTED)])
        style.configure("Action.TButton", background=ACCENT, foreground="#102820", font=("Segoe UI Semibold", 10))
        style.map("Action.TButton", background=[("active", "#b0f1d7"), ("disabled", "#275046")])
        style.configure("TEntry", fieldbackground="#0c171b", foreground=INK, insertcolor=INK, bordercolor=LINE,
                        lightcolor=LINE, darkcolor=LINE, padding=8)
        for name in ("TRadiobutton", "TCheckbutton"):
            style.configure(name, background=CARD, foreground=INK, indicatorbackground="#223439",
                            indicatorforeground=ACCENT)
            style.map(name, background=[("active", CARD)], indicatorbackground=[("selected", ACCENT)])

        toolbar = ttk.Frame(r)
        toolbar.grid(row=0, column=0, sticky="ew", padx=18, pady=(10, 7))
        ttk.Label(toolbar, text="Face Studio", font=("Segoe UI Semibold", 20)).pack(side="left", padx=(0, 19))
        ttk.Label(toolbar, text="Nguồn").pack(side="left", padx=(0, 8))
        entry = ttk.Entry(toolbar, textvariable=self.source)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.actions.append(entry)
        self._button(toolbar, "Chọn file", self.browse).pack(side="left")
        self._button(toolbar, "Bắt đầu", self.start_preview).pack(side="left", padx=7)
        ttk.Button(toolbar, text="Thoát", command=self.close).pack(side="left")

        body = ttk.Frame(r)
        body.grid(row=1, column=0, sticky="nsew", padx=12)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, uniform="sidebar")
        body.columnconfigure(1, weight=1)
        body.columnconfigure(2, uniform="sidebar")

        self.tools_panel = ttk.Frame(body, style="Card.TFrame", padding=9)
        self.tools_panel.grid(row=0, column=0, sticky="nsew")
        ttk.Label(self.tools_panel, text="Phương pháp", style="Card.TLabel",
                  font=("Segoe UI Semibold", 15)).pack(anchor="w", pady=(0, 9))
        methods = ttk.Frame(self.tools_panel, style="Card.TFrame")
        methods.pack(fill="x", pady=(0, 12))
        for method, title in METHOD_TITLES.items():
            selector = ttk.Radiobutton(methods, text=title, value=method, variable=self.method)
            selector.pack(side="left", padx=(0, 8))
            self.actions.append(selector)
        ttk.Separator(self.tools_panel).pack(fill="x", pady=(0, 11))
        blur_toggle = ttk.Checkbutton(self.tools_panel, text="Làm mờ mặt trong MP4", variable=self.blur)
        blur_toggle.pack(anchor="w", pady=(0, 9))
        self.actions.append(blur_toggle)
        debug_toggle = ttk.Checkbutton(self.tools_panel, text="Debug Classification", variable=self.knn_debug)
        debug_toggle.pack(anchor="w", pady=(0, 9))
        self.actions.append(debug_toggle)
        self._button(self.tools_panel, "Lưu video kết quả…", lambda: self.start(False),
                     primary=True).pack(fill="x", pady=(0, 5))
        self._button(self.tools_panel, "So sánh HOG/LBP…", lambda: self.start(True)).pack(fill="x", pady=(0, 5))
        self.stop_button = ttk.Button(self.tools_panel, text="Dừng phân tích", command=self.cancel.set,
                                      state="disabled")
        self.stop_button.pack(fill="x")

        stage = ttk.Frame(body, style="Card.TFrame", padding=7)
        stage.grid(row=0, column=1, sticky="nsew", padx=7)
        stage.columnconfigure(0, weight=1)
        stage.rowconfigure(0, weight=1)
        self.video_grid = ttk.Frame(stage, style="Card.TFrame")
        self.video_grid.grid(row=0, column=0, sticky="nsew")
        self.surfaces = {}
        self._surfaces(("lbp",))

        transport = ttk.Frame(stage, style="Card.TFrame")
        transport.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        self.play_button = ttk.Button(transport, text="Phát kết quả", command=self.play_pause, state="disabled",
                                      width=12)
        self.play_button.pack(side="left", padx=(0, 7))
        self.seek = ttk.Scale(transport, from_=0, to=1, variable=self.seek_position,
                              command=self._seek, state="disabled")
        self.seek.pack(side="left", fill="x", expand=True)
        ttk.Label(transport, textvariable=self.play_time, style="Muted.TLabel").pack(side="right", padx=(7, 0))
        metrics = ttk.Frame(stage, style="Card.TFrame")
        metrics.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        for i, (title, value) in enumerate(zip(METRIC_TITLES,self.metrics)):
            metrics.columnconfigure(i, weight=1, uniform="metric")
            tile = tk.Frame(metrics, bg="#1c2c2f", padx=5, pady=3)
            tile.grid(row=0, column=i, sticky="ew", padx=2)
            tk.Label(tile, textvariable=value, bg="#1c2c2f", fg=ACCENT,
                     font=("Segoe UI Semibold", 28)).pack()
            tk.Label(tile, text=title, bg="#1c2c2f", fg=INK, font=("Segoe UI", 11)).pack()

        self.info_panel = ttk.Frame(body, style="Card.TFrame", padding=9)
        self.info_panel.grid(row=0, column=2, sticky="nsew")
        ttk.Label(self.info_panel, text="Thông tin video", style="Card.TLabel",
                  font=("Segoe UI Semibold", 15)).pack(anchor="w", pady=(0, 8))
        for key, title in VIDEO_FIELDS:
            ttk.Label(self.info_panel, text=title, style="Muted.TLabel").pack(anchor="w")
            ttk.Label(self.info_panel, textvariable=self.video_fields[key], style="Card.TLabel",
                      font=("Segoe UI", 12), width=19).pack(anchor="w", pady=(0, 6))
        ttk.Label(r, textvariable=self.notice, foreground=MUTED).grid(row=2, column=0, sticky="w", padx=18, pady=5)

    def _button(self, parent, caption, command, primary=False):
        widget = ttk.Button(parent, text=caption, command=command,
                            style="Action.TButton" if primary else "TButton")
        self.actions.append(widget)
        return widget

    def _surfaces(self, methods):
        for child in self.video_grid.winfo_children():
            child.destroy()
        self.video_grid.rowconfigure(0, weight=1)
        self.surfaces.clear()
        for i in range(2):
            self.video_grid.columnconfigure(i, weight=int(i < len(methods)),
                                            uniform="video" if len(methods) == 2 else "")
        for i, method in enumerate(methods):
            card = ttk.Frame(self.video_grid, style="Card.TFrame")
            spacing = ((0, 3) if i == 0 else (3, 0)) if len(methods) == 2 else 0
            card.grid(row=0, column=i, sticky="nsew", padx=spacing)
            ttk.Label(card, text=method.upper(), style="Muted.TLabel").pack(anchor="w", pady=(0, 3))
            surface = VideoSurface(card)
            surface.pack(fill="both", expand=True)
            self.surfaces[method] = surface

    def _show_video_info(self, file_format, info=None, *, frame=None, fps=None):
        width = height = frames = 0
        if info is not None:
            if info.codec:
                file_format = f"{file_format} · {info.codec}" if file_format else info.codec
            width, height, fps, frames = info.width, info.height, info.fps, info.frames
        elif frame is not None:
            height, width = frame.shape[:2]
        self.video_fields["format"].set(file_format or "—")
        self.video_fields["resolution"].set(f"{width} × {height}" if width and height else "—")
        self.video_fields["fps"].set(f"{fps:g}" if fps else "—")
        self.video_fields["duration"].set(video_time(frames/fps) if frames and fps else "—")
        self.video_fields["total"].set(f"{frames:,}" if frames else "—")

    def _read_video_info(self, source):
        source = source.resolve()
        if source != self.info_source:
            self.info_source, self.video_info = source, None
            try:
                with ExitStack() as resources:
                    paths = VideoPaths()
                    resources.callback(paths.close)
                    capture = cv2.VideoCapture(paths.source(str(source)))
                    resources.callback(capture.release)
                    if capture.isOpened():
                        self.video_info = VideoInfo.read(capture)
            except (OSError, RuntimeError, ValueError, cv2.error):
                pass
        self._show_video_info(source.suffix.lstrip(".").upper(), self.video_info)

    def _show_metrics(self, counts, processing_rates):
        face_count = " / ".join(str(count) for count in counts) or "—"
        if self.metrics[0].get() != face_count:
            self.metrics[0].set(face_count)
        now = time.perf_counter()
        if now < self.metrics_due:
            return
        self.metrics_due = now+1
        fps = " / ".join(f"{rate:.1f}" if rate and rate > 0 else "—" for rate in processing_rates)
        milliseconds = " / ".join(f"{1000/rate:.1f}" if rate and rate > 0 else "—" for rate in processing_rates)
        self.metrics[1].set(fps or "—")
        self.metrics[2].set(milliseconds or "—")

    def browse(self):
        value = filedialog.askopenfilename(parent=self.root, title="Chọn nguồn",
            filetypes=[("Ảnh và video", "*.mp4 *.avi *.mov *.mkv *.webm *.jpg *.jpeg *.png *.bmp *.webp"),
                       ("Tất cả", "*.*")])
        if not value:
            return
        self.source.set(value)
        self._close_playback()
        self._close_knn_debug()
        method = self.method.get()
        self._surfaces((method,))
        try:
            path = Path(value)
            file_format = path.suffix.lstrip(".").upper()
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                frame = read_image(path)
                self.surfaces[method].show(frame)
                self._show_video_info(file_format, frame=frame)
            else:
                self.raw_video = cv2.VideoCapture(self.video_paths.source(str(path)))
                if not self.raw_video.isOpened():
                    raise RuntimeError("Không mở được video.")
                self.info_source, self.video_info = path.resolve(), VideoInfo.read(self.raw_video)
                if not self.render_frame(0):
                    raise RuntimeError("Không đọc được hình đầu của video.")
                self._show_video_info(file_format, self.video_info)
                self._enable_playback()
            self.video_fields["processed"].set("0")
            self.notice.set(path.name)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            self._close_playback()
            self.notice.set(str(exc))

    def start(self, compare):
        source = Path(self.source.get().strip()).expanduser()
        if not source.is_file() or source.suffix.lower() in IMAGE_EXTENSIONS:
            messagebox.showerror("Nguồn phân tích", "Chọn một file video trước.", parent=self.root)
            return
        parent = filedialog.askdirectory(parent=self.root, title="Chọn nơi lưu video kết quả")
        if not parent:
            return
        try:
            output = Path(parent) / f"face-session-{uuid4().hex[:12]}"
            output.mkdir()
        except OSError as exc:
            messagebox.showerror("Thư mục kết quả", str(exc), parent=self.root)
            return
        self._close_playback()
        methods = ("hog", "lbp") if compare else (self.method.get(),)
        self._surfaces(methods)
        self.video_fields["method"].set(" / ".join(METHOD_TITLES[method] for method in methods))
        self.video_fields["processed"].set("0")
        self._read_video_info(source)
        blur = self.blur.get()
        knn_debug_sink = self._open_knn_debug(methods)
        updates = []
        rates = {}

        def fps_sink(method, source_fps, processing_fps):
            rates[method] = (source_fps,processing_fps)

        def progress(method, frame, index, total, scene, count, _peak, _tracks, _faces):
            updates.append((method,frame,index,total,scene,count,*rates.get(method,(None,None))))
            if len(updates) == len(methods):
                self._publish(tuple(updates))
                updates.clear()

        def work():
            try:
                result = analyze_video(source, output, methods, config=ANALYSIS_CONFIG, blur=blur,
                                       cancel=self.cancel, progress=progress, scan_interval=.36,
                                       fps_sink=fps_sink, show_face_details=False, reports=False,
                                       knn_debug_sink=knn_debug_sink)
                self.finished.put((result, None))
            except Exception as exc:
                self.finished.put((None, str(exc)))

        self._start_job(work, "Đang mở video…", "Dừng phân tích")

    def start_preview(self):
        source, method = self.source.get().strip(), self.method.get()
        camera = source.isascii() and source.isdecimal()
        path = Path(source).expanduser()
        video = path.is_file() and path.suffix.lower() not in IMAGE_EXTENSIONS
        if not (camera or video):
            self._stop_playback()
            self._close_knn_debug()
            self.preview(source, method)
            return
        self._close_playback()
        self._surfaces((method,))
        self.live_source = f"Webcam {source}" if camera else path.name
        self.video_fields["method"].set(METHOD_TITLES[method])
        self.video_fields["processed"].set("0")
        if video:
            self._read_video_info(path)
        else:
            self._show_video_info("Webcam")
        knn_debug_sink = self._open_knn_debug((method,))
        rates = (None,None)
        processed = 0

        def fps_sink(_method, source_fps, processing_fps):
            nonlocal rates
            rates = (source_fps,processing_fps)

        def frame_sink(frame, faces):
            nonlocal processed
            processed += 1
            self._publish(((method,frame,processed,0,0,len(faces),*rates),))

        def work():
            try:
                status = self.preview(source, method, frame_sink=frame_sink, stop_event=self.cancel,
                                      fps_sink=fps_sink, knn_debug_sink=knn_debug_sink)
                error = "Không thể đọc nguồn. Kiểm tra file video hoặc webcam đang chọn." if status else None
            except Exception as exc:
                error = str(exc)
            self.finished.put((None, error))

        self._start_job(work, f"Đang mở {self.live_source}…", "Dừng webcam" if camera else "Dừng video")

    def _publish(self, updates):
        try:
            self.progress.get_nowait()
        except Empty:
            pass
        self.progress.put_nowait(updates)

    def _start_job(self, target, status, stop_label):
        try:
            self.progress.get_nowait()
        except Empty:
            pass
        self.cancel.clear()
        self.notice.set(status)
        for control in self.actions:
            control.state(["disabled"])
        self.stop_button.configure(text=stop_label, state="normal")
        self.job = Thread(target=target, name="studio-source")
        self.job.start()
        self.root.after(15, self._poll)

    def _escape(self, event):
        if self.live_source is not None:
            self.cancel.set()

    def _show_progress(self, updates):
        counts, rates = [], []
        for method, frame, index, total, scene, count, source_fps, processing_fps in updates:
            self.surfaces[method].show(frame)
            counts.append(count)
            rates.append(processing_fps)
        self._show_metrics(counts, rates)
        self.video_fields["processed"].set(f"{index:,}")
        method_names = " / ".join(update[0].upper() for update in updates)
        if self.live_source is not None:
            if self.video_fields["resolution"].get() == "—":
                self._show_video_info(self.video_fields["format"].get(), frame=frame, fps=source_fps)
            self.notice.set(f"{self.live_source} · {method_names}")
        else:
            if total and self.video_fields["total"].get() == "—":
                self.video_fields["total"].set(f"{total:,}")
            self.notice.set(f"{method_names} · Frame {index}/{total or '?'} · Cảnh {scene}")

    def _poll(self):
        self._show_knn_debug()
        try:
            self._show_progress(self.progress.get_nowait())
        except Empty:
            pass
        try:
            result, error = self.finished.get_nowait()
        except Empty:
            self.root.after(15, self._poll)
            return
        self.job = None
        preview_ended = self.live_source is not None
        if preview_ended and not self.progress.empty():
            self._show_progress(self.progress.get_nowait())
        self.live_source = None
        if self.closing:
            self.close()
            return
        self.stop_button.configure(text="Dừng phân tích", state="disabled")
        for control in self.actions:
            control.state(["!disabled"])
        if error:
            title = "Xem trực tiếp" if preview_ended else "Phân tích video"
            self.notice.set(f"{title} gặp lỗi.")
            messagebox.showerror(title, error, parent=self.root)
        elif result is not None:
            self._load_export(result)
        elif preview_ended:
            self.notice.set("Đã dừng xem trực tiếp." if self.cancel.is_set() else "Đã phát xong video.")

    def _open_knn_debug(self, methods):
        self._close_knn_debug()
        if not self.knn_debug.get():
            return None
        window = tk.Toplevel(self.root)
        window.title("Debug Classification")
        window.geometry("875x710")
        window.protocol("WM_DELETE_WINDOW", self._close_knn_debug)
        self.knn_debug_window = window
        tabs = ttk.Notebook(window)
        tabs.pack(fill="both", expand=True)
        for method in methods:
            surface = VideoSurface(tabs)
            tabs.add(surface, text=METHOD_TITLES[method])
            self.knn_debug_surfaces[method] = surface
        return self._queue_knn_debug

    def _queue_knn_debug(self, method, frame):
        with self.knn_debug_lock:
            if self.knn_debug_window is not None:
                self.knn_debug_frames[method] = frame

    def _show_knn_debug(self):
        with self.knn_debug_lock:
            pending, self.knn_debug_frames = self.knn_debug_frames, {}
        for method, frame in pending.items():
            self.knn_debug_surfaces[method].show(frame)

    def _close_knn_debug(self):
        with self.knn_debug_lock:
            window, self.knn_debug_window = self.knn_debug_window, None
            self.knn_debug_frames.clear()
        if window is not None:
            self.knn_debug_surfaces.clear()
            window.destroy()

    def _close_playback(self):
        self._stop_playback()
        if self.seek_timer is not None:
            self.root.after_cancel(self.seek_timer)
            self.seek_timer = None
        if self.raw_video is not None:
            self.raw_video.release()
            self.raw_video = None
        for capture in self.videos.values():
            capture.release()
        self.videos.clear()
        self.video_paths.close()
        self.video_paths = VideoPaths()
        self.exported_videos.clear()
        self.frame = -1
        self.next_video_frame = 0
        self.play_button.state(["disabled"])
        self.seek.state(["disabled"])
        self.seek_position.set(0)
        self.play_time.set("— / —")
        for variable in (*self.metrics, *self.video_fields.values()):
            variable.set("—")
        self.metrics_due = 0.

    def _load_export(self, result):
        self._close_playback()
        try:
            self.exported_videos = {video.method: video for video in result.videos}
            if result.videos:
                self.source.set(str(result.source))
                if tuple(self.surfaces) != tuple(self.exported_videos):
                    self._surfaces(tuple(self.exported_videos))
                self._read_video_info(result.source)
                self.video_fields["method"].set(" / ".join(METHOD_TITLES[method] for method in self.exported_videos))
                frames = min(len(video.face_counts) for video in result.videos)
                self.video_fields["processed"].set(f"{frames:,}")
            for video in result.videos:
                capture = cv2.VideoCapture(self.video_paths.source(str(video.path)))
                if capture.isOpened():
                    self.videos[video.method] = capture
                else:
                    capture.release()
            if self.videos and len(self.videos) == len(result.videos) and self.render_frame(0):
                self.notice.set(f"Đã lưu video kết quả trong {result.folder.name}.")
                self._enable_playback()
                if len(result.videos) == 2 and result.complete:
                    self.play_pause()
            else:
                self.notice.set("Phiên đã lưu chưa có video kết quả để phát.")
        except Exception as exc:
            self._close_playback()
            messagebox.showerror("Kết quả phân tích", str(exc), parent=self.root)

    def _frame_count(self):
        if self.raw_video is not None:
            return self.video_info.frames
        return min((len(self.exported_videos[method].face_counts) for method in self.videos), default=0)

    def _playback_fps(self):
        if self.raw_video is not None:
            return self.video_info.fps or 25.
        return next(iter(self.exported_videos.values())).fps

    def _enable_playback(self):
        total = self._frame_count()
        self.play_button.configure(text="Phát video" if self.raw_video is not None else "Phát kết quả")
        self.play_button.state(["!disabled"])
        self.seek.configure(to=max(1,total-1),state="normal" if total > 1 else "disabled")

    def _seek(self, value):
        total = self._frame_count()
        if self.job is not None or total <= 1:
            return
        self._stop_playback()
        if self.seek_timer is not None:
            self.root.after_cancel(self.seek_timer)
        index = min(total-1,max(0,round(float(value))))
        self.seek_timer = self.root.after(45, self._finish_seek, index)

    def _finish_seek(self, index):
        self.seek_timer = None
        if not self.render_frame(index) and self.frame >= 0:
            self.seek_position.set(self.frame)

    def render_frame(self, index, *, playing=False):
        total = self._frame_count()
        if index < 0 or (total and index >= total):
            return False
        raw = self.raw_video is not None
        videos = {next(iter(self.surfaces)): self.raw_video} if raw else self.videos
        decoded = {}
        for method, capture in videos.items():
            if index != self.next_video_frame:
                if playing and self.next_video_frame is not None and 0 < index-self.next_video_frame <= 12:
                    positioned = all(capture.grab() for _ in range(index-self.next_video_frame))
                else:
                    positioned = capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                if not positioned:
                    self.next_video_frame = None
                    return False
            ok, frame = capture.read()
            if not ok:
                self.next_video_frame = None
                return False
            decoded[method] = frame
        if not decoded:
            return False
        self.next_video_frame = index + 1
        counts, rates = [], []
        for method, frame in decoded.items():
            self.surfaces[method].show(frame)
            if not raw:
                video = self.exported_videos[method]
                counts.append(video.face_counts[index])
                rates.append(video.analysis_fps)
        self._show_metrics(counts, rates)
        self.frame = index
        fps = self._playback_fps()
        self.seek_position.set(index)
        self.play_time.set(f"{video_time(index/fps)} / " + (video_time(total/fps) if total else "—"))
        return True

    def play_pause(self):
        if self.watching:
            self._stop_playback()
        elif self.raw_video is not None or self.videos:
            if self.seek_timer is not None:
                self.root.after_cancel(self.seek_timer)
                self._finish_seek(round(self.seek_position.get()))
            total = self._frame_count()
            if (self.frame < 0 or (total and self.frame+1 >= total)) and not self.render_frame(0):
                return
            self.watching = True
            self.play_button.configure(text="Tạm dừng")
            self.deadline = time.perf_counter()
            self._schedule_tick()

    def _schedule_tick(self):
        self.deadline += 1 / self._playback_fps()
        delay = max(1, round((self.deadline-time.perf_counter())*1000))
        self.play_timer = self.root.after(delay, self._tick)

    def _tick(self):
        self.play_timer = None
        if not self.watching:
            return
        fps = self._playback_fps()
        late_frames = 0
        total = self._frame_count()
        if total:
            late_frames = max(0, int((time.perf_counter()-self.deadline)*fps))
            late_frames = min(late_frames,max(0,total-self.frame-2))
        target = self.frame+1+late_frames
        if self.render_frame(target, playing=True):
            self.deadline += late_frames/fps
            self._schedule_tick()
        else:
            self._stop_playback()

    def _stop_playback(self):
        self.watching = False
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        self.play_button.configure(text="Phát video" if self.raw_video is not None else "Phát kết quả")

    def close(self):
        if self.job is not None:
            self.closing = True
            self.cancel.set()
            self.notice.set("Đang đóng nguồn xem…" if self.live_source is not None
                            else "Đang lưu phần video đã phân tích…")
            return
        self._close_playback()
        self._close_knn_debug()
        self.root.destroy()
