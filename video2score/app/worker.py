"""后台排队执行：转谱、补导出，一个接一个跑（都很吃 CPU），界面轮询进度。"""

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

# run.run 报的阶段（进度文字开头）和它在整条进度里占的位置，按实测各阶段耗时（不算下载）的中位数分：
# 逐帧找小节约占六成、清洗两成、读 TAB 一成多。逐帧找小节那段按它报的百分比在 5%~62% 之间走。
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
    kind: str  # convert（转谱）、export（补导出）、reread（重新识别）、relayout（改名后重排 PDF）、update（更新）
    label: str  # 界面上显示的名字：链接、文件名或作业名
    work: Callable[["Task"], str | None]  # 真正干活的；返回作业 id
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    state: str = "queued"  # queued、running、done、failed、cancelled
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
    clock: tuple[float, float] | None = None  # 本阶段开始时的时间和进度：剩余时间按本阶段的速度估
    finish: float | None = None  # 估的完成时刻
    cancel: threading.Event = field(default_factory=threading.Event)

    def say(self, text: str) -> None:
        """run.run 的 progress 回调：记下阶段和进度；要取消时在这里打断。"""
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
                # 阶段里带百分比（"取视频…… 35%"）或计数（"清洗 20/102……"）的：在这一段和下一段的起点之间走。
                percent, count = _PERCENT.search(text), _COUNT.search(text)
                done = int(percent[1]) / 100 if percent else int(count[1]) / int(count[2]) if count and int(count[2]) else 0.0
                end = _STAGES[index + 1][1] if index + 1 < len(_STAGES) else 1.0
                self.progress = max(self.progress, start + (end - start) * done)
                self._update_eta(now)
                return

    def _update_eta(self, now: float) -> None:
        # 按本阶段的速度估：各首逐帧找小节和清洗的耗时比例差得多，下载快慢只看网速，都不能拿来外推。
        # 本阶段还没走出进度（刚开始，或不报进度的短阶段）时沿用上一次估的完成时刻。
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
    """一个后台线程，按提交顺序执行任务。只在内存里记任务；作业本身都在作业目录里。"""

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
        """最近的任务（新的在前）：排队的、在跑的，以及一小时内结束的。"""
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
            except Exception as exc:  # 一个任务出错不影响后面的
                log.exception("任务 %s 出错", task.id)
                task.state, task.stage, task.error, task.ended_at = "failed", "出错", str(exc), time.time()
