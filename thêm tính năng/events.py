"""Detection event logging: CSV audit trail of appearance changes."""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class EventLogger:
    """Appends detection events to a CSV file.

    Columns: ISO timestamp, event name, current face count, and the
    track IDs involved (semicolon-separated, empty without tracking).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._handle = open(self.path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        if is_new:
            self._writer.writerow(["timestamp", "event", "face_count", "track_ids"])

    def log(self, event: str, face_count: int,
            track_ids: list[int] | None = None) -> None:
        self._writer.writerow([
            datetime.now().isoformat(timespec="milliseconds"),
            event,
            face_count,
            ";".join(str(i) for i in (track_ids or [])),
        ])
        self._handle.flush()
        logger.debug("Event: %s (faces=%d)", event, face_count)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
