"""Local web UI server (standard library only).

`python -m video2score app` or double-clicking the packaged video2score binary starts a server on 127.0.0.1 and opens the browser.
- Listens only on localhost; generates a random per-launch token required by all API routes (embedded in the page) and validates the Host header so external pages cannot access the local port.
- Queues transcription, export, re-recognition, and re-engraving jobs in the background worker; jobs, uploaded videos, trash, and logs live in the data directory defined by `paths`.
"""

from __future__ import annotations

import argparse
import base64
import filecmp
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import socket
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from video2score import __version__, paths
from video2score.app import library
from video2score.app.worker import Task, Worker
from video2score.jobs import Cancelled
from video2score.jobs import EXPORT_FORMATS, check_formats

log = logging.getLogger("video2score")

PREFERRED_PORT = 17865
_UPLOAD_CHUNK = 1 << 20


class App:
    def __init__(self, port: int | None = None) -> None:
        self.token = secrets.token_urlsafe(24)
        self.worker = Worker()
        self.server = ThreadingHTTPServer(("127.0.0.1", _free_port(port)), Handler)
        self.server.daemon_threads = True
        self.server.app = self  # type: ignore[attr-defined]
        self.port = self.server.server_address[1]
        self.update: dict[str, Any] | None = None  # Result of update.latest() when a newer GitHub release is available
        self.updating = False
        if paths.FROZEN and not paths.translocated():
            threading.Thread(target=self._check_update, name="update-check", daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def serve(self) -> None:
        self.server.serve_forever()

    def stop(self) -> None:
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _check_update(self) -> None:
        from video2score.app import update

        update.tidy(keep="*.part")  # Leftovers from prior update; keep partial downloads for resume
        try:
            self.update = update.latest()
        except Exception as exc:  # Offline or blocked network should not impede normal use
            log.info("查新版本没成功：%s", exc)

    def check_update(self) -> dict[str, Any]:
        """Triggered by "Check for Updates" in the UI: checks immediately, raises on network failure, and cleans up partial downloads if already up to date."""
        from video2score.app import update

        if self.updating:
            raise ValueError("已经在更新了。")
        try:
            self.update = update.latest()
        except Exception as exc:
            log.info("查新版本没成功：%s", exc)
            raise ValueError(f"没连上 GitHub：{exc}") from exc
        if self.update is None:
            update.tidy()
        return {"update": self.update, "can_update": self.can_update}

    @property
    def can_update(self) -> bool:
        """Only packaged builds can self-update; source installs should pull the latest code directly."""
        return paths.FROZEN and not paths.translocated()

    # ------------------------------------------------------------ State

    def state(self) -> dict[str, Any]:
        from video2score.engrave import find_browser
        from video2score.login import logged_in

        return {
            "version": __version__,
            "logged_in": logged_in(),
            "browser": find_browser() is not None,
            "node": paths.node() is not None,
            "translocated": paths.translocated(),
            "app_root": str(paths.APP_ROOT),
            "data_dir": str(paths.DATA_DIR),
            "tasks": self.worker.tasks(),
            "update": self.update,
            "updating": self.updating,
            "can_update": self.can_update,
        }

    # ------------------------------------------------------------ Tasks

    def convert(self, source: str, link: str | None, exports: list[str], label: str | None = None, instrument: str | None = None, replaces: str | None = None) -> Task:
        """Transcribe a score: run recognition (bitmap PDF + MusicXML) then export selected formats; export failures are recorded without failing the job.
        replaces: previous job ID during a retry, moved to trash once the new job succeeds."""
        from video2score.run import Options, run

        source = source.strip()
        if not source:
            raise ValueError("请粘贴视频链接，或拖入一个视频文件。")
        wanted = self._exports(exports)
        if instrument not in (None, "bass", "guitar"):
            raise ValueError("乐器只能选贝斯或吉他。")

        def work(task: Task) -> str:
            job = run(source, Options(link=link or None, instrument=instrument), progress=task.say)
            task.job = job.name
            # Downloaded video is only needed during frame capture; delete it once measure images are saved (CLI and benchmarks keep it).
            cache = library.cache_dir(job, _manifest(job))
            if cache is not None:
                shutil.rmtree(cache, ignore_errors=True)
            if replaces:
                try:
                    library.remove(replaces)
                except OSError as exc:  # Already deleted by user or file is open: leave old job intact without affecting the new one
                    log.info("旧作业 %s 没移走：%s", replaces, exc)
            self._export(task, job, wanted)
            return job.name

        task = Task("convert", label or source, work)
        task.job = replaces  # Retry: track under old job ID until done so duplicate retry clicks are blocked by check_idle
        return self._submit(task)

    def export(self, job_id: str, exports: list[str]) -> Task:
        job = library.job_dir(job_id)
        wanted = self._exports(exports)
        if not wanted:
            raise ValueError("请选择要导出的格式。")

        def work(task: Task) -> str:
            self._export(task, job, wanted, strict=True)
            return job.name

        task = Task("export", library.summary(job, _manifest(job))["title"], work)
        task.job = job.name
        return self._submit(task)

    def reread(self, job_id: str) -> Task:
        """Re-recognize: re-read TAB and rhythm from saved measure images, rewrite MusicXML, and re-export existing artifacts (keeping previous Guitar Pro files renamed)."""
        from video2score.jobs import save_manifest
        from video2score.run import video_of, write_tab_score

        job = library.job_dir(job_id)
        manifest = _manifest(job)
        problem = library.reread_problem(job, manifest)
        if problem:
            raise ValueError(problem)
        self.check_idle(job_id)

        def work(task: Task) -> str:
            def say(text: str) -> None:
                task.say(text)
                count = re.search(r"(\d+)/(\d+)", text)  # Measure progress fraction reported by read_job (e.g. "12/80")
                if count and int(count[2]):
                    task.progress = 0.9 * int(count[1]) / int(count[2])

            manifest = _manifest(job)
            video_of(manifest)
            say("读 TAB 和节奏……")
            write_tab_score(job, manifest, progress=say)
            save_manifest(job, manifest)
            artifacts = manifest.get("artifacts") or {}
            task.cancel.clear()  # MusicXML is already rewritten: cancelling now would leave new score mismatched with stale exports, so finish exporting
            self._export(task, job, [item for item in EXPORT_FORMATS if artifacts.get("engraved_pdf" if item == "pdf" else item)])
            return job.name

        task = Task("reread", library.summary(job, manifest)["title"], work)
        task.job = job.name
        return self._submit(task)

    def retry(self, job_id: str, exports: list[str]) -> Task:
        """Retry a failed or interrupted job using its original source; moves the old job to trash on success."""
        job = library.job_dir(job_id)
        manifest = _manifest(job)
        if manifest.get("status") not in ("failed", "running"):
            raise ValueError("只有失败或没跑完的谱能重试。")
        if manifest.get("status") == "running" and manifest.get("pid") == os.getpid():
            raise ValueError("这首正在转。")
        self.check_idle(job_id)
        source = manifest["source"]
        if source["type"] == "local" and not Path(source["ref"]).is_file():
            raise ValueError("原来的视频文件已经不在了，请重新拖进来转。")
        # For local videos, an optional original video URL is stored in video metadata; for online videos, the source ref is the URL itself.
        link = (source.get("video") or {}).get("link") if source["type"] == "local" else None
        title = library.summary(job, manifest)["title"]
        return self.convert(source["ref"], link, exports, title, manifest.get("instrument"), replaces=job_id)

    def rename(self, job_id: str, title: str, artist: str) -> dict[str, Any]:
        """Rename title and artist; re-layout bitmap PDF and engraved PDF headers in the background. Guitar Pro files are not auto-re-exported (each export keeps a backup) and will use the new title on manual export."""
        self.check_idle(job_id)
        if self.updating:
            raise ValueError("正在更新，新版本打开后再改。")
        data = library.rename(job_id, title, artist)
        job = library.job_dir(job_id)
        manifest = _manifest(job)
        redraw = not manifest.get("vector") and (job / "measures.json").is_file()
        engraved = bool((manifest.get("artifacts") or {}).get("engraved_pdf"))
        if redraw or engraved:

            def work(task: Task) -> str:
                from video2score.run import rewrite_pdf

                if redraw:
                    task.say("排版……")
                    rewrite_pdf(job)
                if engraved:
                    self._export(task, job, ["pdf"])
                return job.name

            task = Task("relayout", data["title"], work)
            task.job = job.name
            self._submit(task)
        return data

    def set_tempo(self, job_id: str, tempo: Any) -> Task:
        """Save a manual tempo override and re-recognize/re-export existing outputs (used when printed tempo is missing or estimated)."""
        self.check_idle(job_id)
        if self.updating:
            raise ValueError("正在更新，新版本打开后再改。")
        try:
            value = int(tempo)
        except (TypeError, ValueError) as exc:
            raise ValueError("速度请填 20 到 320 之间的整数。") from exc
        if isinstance(tempo, bool):
            raise ValueError("速度请填 20 到 320 之间的整数。")
        library.set_tempo_override(job_id, value)
        return self.reread(job_id)

    def clear_cache(self) -> int:
        busy = {task["job"] for task in self.worker.tasks() if task["state"] in ("queued", "running") and task["job"]}
        return library.clear_cache(busy)

    def check_idle(self, job_id: str) -> None:
        if any(task["job"] == job_id and task["state"] in ("queued", "running") for task in self.worker.tasks()):
            raise ValueError("这首还有任务在做，等它做完再来。")

    def _submit(self, task: Task) -> Task:
        if self.updating:
            raise ValueError("正在更新，新版本打开后再做。")
        return self.worker.submit(task)

    def install_update(self) -> Task:
        """Download the new release, hand off file replacement to the new binary, and exit (the new version relaunches itself)."""
        from video2score.app import update

        if not self.can_update:
            raise ValueError("从源码运行的不能自动更新，请拉取新代码。")
        if self.update is None:
            raise ValueError("没有可用的新版本。")
        if self.updating:
            raise ValueError("已经在更新了。")
        if self.worker.busy():
            raise ValueError("还有任务在做，等做完再更新。")
        info = self.update

        def work(task: Task) -> None:
            def progress(fraction: float) -> None:
                if task.cancel.is_set():
                    raise Cancelled("已取消")
                task.stage, task.progress = f"下载新版本 {round(fraction * 100)}%", fraction * 0.9

            try:
                root = update.download(info, progress)
                task.stage, task.progress = "安装新版本，程序会自动重新打开", 0.95
                update.hand_over(root)
            except BaseException:
                self.updating = False
                raise
            log.info("交给 %s 更新，退出", info["version"])
            self.stop()

        self.updating = True
        return self.worker.submit(Task("update", f"更新到 v{info['version']}", work))

    def _exports(self, exports: list[str]) -> list[str]:
        check_formats(exports)
        return [item for item in EXPORT_FORMATS if item in exports]

    @staticmethod
    def _export(task: Task, job: Path, wanted: list[str], strict: bool = False) -> None:
        from video2score.jobs import save_manifest
        from video2score.run import export_score

        if not wanted:
            return
        manifest = _manifest(job)
        if not (job / "score.musicxml").is_file():
            task.error = manifest.get("error") or "这首只认出了五线谱（没有 TAB），还不能导出 MusicXML 和 Guitar Pro 文件。"
            return
        task.say("导出 " + "、".join(wanted) + "……")
        try:
            export_score(job, manifest, wanted)
        except Exception as exc:
            manifest["export_error"] = f"导出没完成：{exc}"
            if strict:
                raise
            task.error = manifest["export_error"]
        finally:
            save_manifest(job, manifest)

    def upload(self, name: str, size: int, stream) -> Path:
        """Save a dropped video or PDF to uploads/ for local transcription. Identical files reuse the existing copy; same name with different content gets a numeric suffix."""
        name = re.sub(r'[\\/:*?"<>|\r\n]+', "_", Path(name).name).strip() or "video.mp4"
        paths.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        part = paths.UPLOADS_DIR / f"{secrets.token_hex(8)}.part"
        try:
            left = size
            with part.open("wb") as handle:
                while left > 0:
                    chunk = stream.read(min(_UPLOAD_CHUNK, left))
                    if not chunk:
                        break
                    handle.write(chunk)
                    left -= len(chunk)
            if left:
                raise ValueError("上传没有完成，请重试。")
            target = paths.UPLOADS_DIR / name
            stem, suffix, index = target.stem, target.suffix, 1
            while target.exists():
                if target.stat().st_size == size and filecmp.cmp(part, target, shallow=False):
                    return target
                target = paths.UPLOADS_DIR / f"{stem}-{index}{suffix}"
                index += 1
            part.replace(target)
            return target
        finally:
            part.unlink(missing_ok=True)


def _manifest(job: Path) -> dict[str, Any]:
    from video2score.jobs import load_manifest

    return load_manifest(job)


def _free_port(port: int | None) -> int:
    for candidate in ([port] if port else [PREFERRED_PORT, 0]):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
                return probe.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError(f"端口 {port} 已被占用。")


class Handler(BaseHTTPRequestHandler):
    server_version = "video2score"

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 -- keep base class parameter name
        log.debug("%s %s", self.address_string(), format % args)

    # ------------------------------------------------------------ Entry points

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        self.query = {key: values[-1] for key, values in parse_qs(url.query).items()}
        if self.headers.get("Host") not in (f"127.0.0.1:{self.app.port}", f"localhost:{self.app.port}"):
            return self._error(HTTPStatus.FORBIDDEN, "只接受本机访问。")
        try:
            if method == "GET" and url.path in ("/", "/index.html"):
                return self._index()
            if method == "GET" and url.path.startswith("/static/"):
                return self._static(url.path[len("/static/") :])
            if not url.path.startswith("/api/"):
                return self._error(HTTPStatus.NOT_FOUND, "没有这个页面。")
            if not secrets.compare_digest(self.headers.get("X-Token") or self.query.get("t", ""), self.app.token):
                return self._error(HTTPStatus.FORBIDDEN, "令牌不对，请从 video2score 打开的页面操作。")
            route = getattr(self, f"_{method.lower()}_" + url.path[len("/api/") :].split("/")[0], None)
            if route is None:
                return self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")
            route([part for part in url.path[len("/api/") :].split("/")[1:] if part])
        except FileNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc) or "找不到。")
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            log.exception("处理 %s %s 出错", method, url.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    # ------------------------------------------------------------ Pages

    def _index(self) -> None:
        page = (paths.WEB / "index.html").read_text(encoding="utf-8")
        page = page.replace("__TOKEN__", self.app.token).replace("__VERSION__", __version__)
        self._send(page.encode("utf-8"), "text/html; charset=utf-8", cache=False)

    def _static(self, name: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not (paths.WEB / name).is_file():
            return self._error(HTTPStatus.NOT_FOUND, "没有这个文件。")
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if kind.startswith("text/") or kind.endswith("javascript"):
            kind += "; charset=utf-8"
        self._send((paths.WEB / name).read_bytes(), kind, cache=False)

    # ------------------------------------------------------------ API endpoints

    def _get_state(self, _parts: list[str]) -> None:
        self._json(self.app.state())

    def _get_jobs(self, parts: list[str]) -> None:
        if not parts:
            return self._json(library.list_jobs())
        if len(parts) == 1:
            return self._json(library.detail(parts[0]))
        # /api/jobs/<id>/file?path=...&key=...&download=1
        if parts[1] == "file":
            path = library.job_file(parts[0], self.query.get("path", ""))
            name = library.download_name(parts[0], self.query["key"]) if self.query.get("key") else path.name
            return self._file(path, name, attachment=self.query.get("download") == "1")
        self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")

    def _post_convert(self, _parts: list[str]) -> None:
        body = self._body()
        task = self.app.convert(str(body.get("source") or ""), body.get("link"), list(body.get("exports") or []), body.get("label"), body.get("instrument") or None)
        self._json(task.to_dict())

    def _post_upload(self, _parts: list[str]) -> None:
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0:
            raise ValueError("没有收到文件。")
        path = self.app.upload(self.query.get("name", "video.mp4"), size, self.rfile)
        self._json({"path": str(path), "name": path.name})

    def _post_jobs(self, parts: list[str]) -> None:
        if len(parts) != 2:
            return self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")
        job_id, action = parts
        if action == "export":
            return self._json(self.app.export(job_id, list(self._body().get("exports") or [])).to_dict())
        if action == "reread":
            return self._json(self.app.reread(job_id).to_dict())
        if action == "retry":
            return self._json(self.app.retry(job_id, list(self._body().get("exports") or [])).to_dict())
        if action == "rename":
            body = self._body()
            return self._json(self.app.rename(job_id, str(body.get("title") or ""), str(body.get("artist") or "")))
        if action == "review":
            body = self._body()
            return self._json(library.set_reviewed(job_id, str(body.get("key") or ""), bool(body.get("checked"))))
        if action == "tempo":
            body = self._body()
            return self._json(self.app.set_tempo(job_id, body.get("tempo")).to_dict())
        if action == "open":
            library.open_folder(job_id)
            return self._json({"ok": True})
        if action == "remove":
            self.app.check_idle(job_id)
            # Queued tasks may still need this uploaded video: keep it if the worker is busy and only move the job.
            target = library.remove(job_id, move_upload=not self.app.worker.busy())
            return self._json({"ok": True, "trash": str(target)})
        self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")

    def _post_trash(self, parts: list[str]) -> None:
        if parts != ["empty"]:
            return self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")
        self._json({"freed": library.empty_trash()})

    def _post_cache(self, parts: list[str]) -> None:
        if parts != ["clear"]:
            return self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")
        self._json({"moved": self.app.clear_cache()})

    def _post_tasks(self, parts: list[str]) -> None:
        if len(parts) == 2 and parts[1] == "cancel":
            return self._json({"ok": self.app.worker.cancel(parts[0])})
        self._error(HTTPStatus.NOT_FOUND, "没有这个接口。")

    def _post_login(self, _parts: list[str]) -> None:
        from video2score.login import login_qr

        png, key = login_qr()
        self._json({"key": key, "qr": "data:image/png;base64," + base64.b64encode(png).decode("ascii")})

    def _get_login(self, _parts: list[str]) -> None:
        from video2score.login import poll_once

        try:
            self._json({"status": poll_once(self.query.get("key", ""))})
        except Exception as exc:
            self._json({"status": "error", "error": str(exc)})

    def _post_logout(self, _parts: list[str]) -> None:
        from video2score.login import logout

        logout()
        self._json({"ok": True})

    def _post_update(self, parts: list[str]) -> None:
        if parts == ["check"]:
            return self._json(self.app.check_update())
        self._json(self.app.install_update().to_dict())

    def _post_quit(self, _parts: list[str]) -> None:
        self._json({"ok": True})
        log.info("界面上点了退出")
        self.app.stop()

    # ------------------------------------------------------------ Responses

    def _body(self) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length") or 0)
        if not size:
            return {}
        data = json.loads(self.rfile.read(size).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求格式不对。")
        return data

    def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status, cache=False)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _file(self, path: Path, name: str, attachment: bool) -> None:
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        disposition = "attachment" if attachment else "inline"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", f"{disposition}; filename*=UTF-8''{quote(name)}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile)

    def _send(self, data: bytes, kind: str, status: HTTPStatus = HTTPStatus.OK, cache: bool = True) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")  # Prevent other pages from framing the UI for clickjacking
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def setup_logging() -> None:
    paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [RotatingFileHandler(paths.LOGS_DIR / "app.log", maxBytes=1 << 20, backupCount=3, encoding="utf-8")]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def main(argv: list[str] | None = None) -> int:
    # On non-UTF-8 consoles/pipes (e.g., English Windows locales), printing non-ASCII text can fail: force UTF-8 with replacement.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="video2score", description="视频转谱：本机网页界面")
    parser.add_argument("--port", type=int, default=None, help=f"端口，默认 {PREFERRED_PORT}（被占用时随便找一个空的）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--selftest", action="store_true", help="自检：起服务、调接口、转一段合成视频、导出一份小谱，然后退出")
    parser.add_argument("--apply-update", nargs=2, metavar=("DIR", "PID"), help=argparse.SUPPRESS)  # Internal flag used by the new binary during auto-update
    # macOS Finder may pass system arguments like -psn_... when launching a .app bundle; ignore unknown flags.
    args, _unknown = parser.parse_known_args(argv)
    if args.apply_update:
        from video2score.app import update

        target = Path(args.apply_update[0])
        (target / "data" / "logs").mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", filename=target / "data" / "logs" / "update.log", encoding="utf-8", force=True)
        update.apply(target, int(args.apply_update[1]))
        return 0
    setup_logging()
    if args.selftest:
        from video2score.app.selftest import selftest

        return selftest()
    app = App(args.port)
    log.info("video2score %s：%s（数据在 %s）", __version__, app.url, paths.DATA_DIR)
    if paths.FROZEN and sys.stderr is not None:
        print(f"\n  视频转谱已启动：{app.url}\n  关掉这个窗口或在页面上点\"退出\"就会停止。\n", file=sys.stderr, flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(app.url,)).start()
    try:
        app.serve()
    except KeyboardInterrupt:
        pass
    return 0
