"""Entry point for the packaged (PyInstaller) build of Face Studio."""
import os
import sys
from pathlib import Path


def _redirect_output():
    # Windowed builds have no console: sys.stdout/stderr are None.
    # Send them to a log next to the user's data so errors are not lost.
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FaceStudio"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = open(log_dir / "app.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def _report_fatal(exc):
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Face Studio", f"Lỗi khởi động:\n{exc}\n\nXem %LOCALAPPDATA%\\FaceStudio\\app.log")
        root.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    _redirect_output()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        import main
        sys.exit(main.main())
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        _report_fatal(exc)
        sys.exit(1)
