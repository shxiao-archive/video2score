"""Background task queue: runs transcription and export jobs sequentially (CPU-heavy) while the UI polls progress."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from video2score.jobs import Cancelled

log = logging.getLogger("video2score")

# Progress stages emitted by run.run (message prefixes) mapped to overall progress positions based on measured median durations (excluding download):
# frame scanning ~60%, cleaning ~20%, TAB reading ~12%. Frame scanning interpolates its percentage between 5% and 62%.
_STAGES = (
    ("取视频", 0.02),
    ("逐帧找小节", 0.05),
    ("读小节号", 0.62),
    ("清洗", 0.63),
    ("排版", 0.84),
    ("读 TAB 和节奏", 0.85),
    ("导出", 0.97),
)
_FRAMES = re.compile(r"^\s*(\d+)%")
_PERCENT = re.compile(r"(\d+)%")
_COUNT = re.compile(r"(\d+)/(\d+)")


@dataclass
class Task:
    kind: str  # convert, export, reread, relayout (re-engrave PDF after rename), or update
    label: str  # Display label in the UI: URL, filename, or job title
    work: Callable[["Task"], str | None]  # Actual task body; returns the job ID
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    state: str = "queued"  # queued, running, done, failed, cancelled
    stage: str = "排队中"
    progress: float = 0.0
    job: str | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    phase_started_at: float | None = None
    phase_name: str | None = None
    eta_seconds: float | None = None
    clock: tuple[float, float] | None = None  # Start (timestamp, progress) of the current stage; ETA extrapolates from current stage speed
    finish: float | None = None  # Estimated completion timestamp
    cancel: threading.Event = field(default_factory=threading.Event)

    def say(self, text: str) -> None:
        """Progress callback for run.run: records stage and progress, and interrupts here if cancellation was requested."""
        if self.cancel.is_set():
            raise Cancelled("已取消")
        text = text.strip()
        log.info("[%s] %s", self.id, text)
        now = time.time()
        match = _FRAMES.match(text)
        if match:
            low, high = _STAGES[1][1], _STAGES[2][1]
            self.progress = low + (high - low) * int(match.group(1)) / 100
            self._update_eta(now)
            return
        for index, (name, start) in enumerate(_STAGES):
            if text.startswith(name):
                if self.phase_name != name:
                    self.phase_started_at = now
                    self.phase_name = name
                    if name != "取视频":
                        self.clock = (now, start)
                self.stage = text.replace("……", " ").strip()
                # For stages carrying a percentage ("... 35%") or fraction ("... 20/102..."), interpolate between this stage start and the next.
                percent, count = _PERCENT.search(text), _COUNT.search(text)
                done = int(percent[1]) / 100 if percent else int(count[1]) / int(count[2]) if count and int(count[2]) else 0.0
                end = _STAGES[index + 1][1] if index + 1 < len(_STAGES) else 1.0
                self.progress = max(self.progress, start + (end - start) * done)
                self._update_eta(now)
                return

    def _update_eta(self, now: float) -> None:
        # Extrapolate from current-stage speed: frame scanning vs. cleaning ratios vary widely per song, and download speed depends only on network bandwidth.
        # Keep the previous finish estimate while the current stage has not yet made measurable progress (just started or short stage without sub-progress).
        if self.clock is not None and self.progress > self.clock[1]:
            began, base = self.clock
            self.finish = now + (now - began) * (1.0 - self.progress) / (self.progress - base)
        self.eta_seconds = max(0.0, self.finish - now) if self.finish is not None and self.progress > 0.20 else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "state": self.state,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "job": self.job,
            "error": self.error,
            "elapsed_seconds": round(max(0.0, time.time() - self.started_at), 1) if self.started_at else None,
            "phase_seconds": round(max(0.0, time.time() - self.phase_started_at), 1) if self.phase_started_at else None,
            "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
        }


class Worker:
    """Single background worker thread executing submitted tasks in FIFO order. Keeps task state in memory only; job data lives on disk."""

    def __init__(self) -> None:
        self._queue: deque[Task] = deque()
        self._tasks: dict[str, Task] = {}
        self._lock = threading.Condition()
        self._thread = threading.Thread(target=self._loop, name="worker", daemon=True)
        self._thread.start()

    def submit(self, task: Task) -> Task:
        with self._lock:
            self._tasks[task.id] = task
            self._queue.append(task)
            self._lock.notify()
        return task

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state not in ("queued", "running"):
                return False
            task.cancel.set()
            if task.state == "queued":
                self._queue.remove(task)
                task.state, task.stage, task.ended_at = "cancelled", "已取消", time.time()
            return True

    def tasks(self) -> list[dict]:
        """Recent tasks (newest first): queued, running, or finished within the past hour."""
        now = time.time()
        with self._lock:
            items = [task for task in self._tasks.values() if task.state in ("queued", "running") or now - (task.ended_at or now) < 3600]
        return [task.to_dict() for task in sorted(items, key=lambda task: task.created, reverse=True)]

    def busy(self) -> bool:
        with self._lock:
            return any(task.state in ("queued", "running") for task in self._tasks.values())

    def _loop(self) -> None:
        while True:
            with self._lock:
                while not self._queue:
                    self._lock.wait()
                task = self._queue.popleft()
                task.state, task.stage = "running", "开始"
                task.started_at = task.phase_started_at = time.time()
            try:
                task.job = task.work(task)
                task.ended_at = time.time()
                task.state, task.stage, task.progress = "done", "完成", 1.0
            except Cancelled:
                task.state, task.stage, task.ended_at = "cancelled", "已取消", time.time()
            except Exception as exc:  # Failure in one task must not stop subsequent tasks
                log.exception("任务 %s 出错", task.id)
                task.state, task.stage, task.error, task.ended_at = "failed", "出错", str(exc), time.time()
