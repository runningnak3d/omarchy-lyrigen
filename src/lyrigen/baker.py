"""Baker: the full pipeline orchestration + background job queue.

bake(artist, title, album, source, text) ->
    acquire audio -> (optional) separate vocals -> whisper word timings
    -> align known text if given, else segment -> enhanced LRC -> cache.

The daemon wraps this with a one-worker queue (transcription is
CPU-bound; serialize, dedupe by cache key).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from lyrigen.acquire import AcquireError, resolve
from lyrigen.cache import LyricsCache, cache_key
from lyrigen.config import Config
from lyrigen.engine import (
    Word,
    audio_duration,
    make_engine,
    separate_vocals,
)
from lyrigen.lrc import format_lrc, plain_text_from_lrc
from lyrigen.segment import insert_gap_lines, words_to_lines
from lyrigen.align import align_to_text


def _parse_duration(text: str) -> float | None:
    """yt-dlp --get-duration output: '213', '3:33', or '1:03:33'."""
    text = (text or "").strip().splitlines()[0].strip() if text else ""
    if not text:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if 1 <= len(parts) <= 3 and all(p.strip().isdigit() for p in parts):
        secs = 0
        for p in parts:
            secs = secs * 60 + int(p)
        return float(secs)
    return None


@dataclass
class BakeJob:
    key: str
    artist: str = ""
    title: str = ""
    album: str = ""
    source: str = ""              # file path / URL
    text: str | None = None       # known lyrics for forced alignment

    @property
    def label(self) -> str:
        return self.title or self.key


@dataclass
class BakeResult:
    job: BakeJob
    ok: bool
    lrc: str = ""
    error: str = ""
    seconds: float = 0.0
    word_count: int = 0


@dataclass
class _QueueState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending: deque[BakeJob] = field(default_factory=deque)
    queued_keys: set[str] = field(default_factory=set)
    running: BakeJob | None = None
    done_keys: set[str] = field(default_factory=set)   # since daemon start
    last_error: dict[str, str] = field(default_factory=dict)


class _AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every redirect hop against the artwork allowlist — the
    initial URL check alone is bypassable by a 302 to anywhere."""

    def __init__(self, checker):
        super().__init__()
        self._checker = checker

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self._checker(newurl):
            raise urllib.error.URLError(
                f"redirect to disallowed destination: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Baker:
    # artwork destinations the image proxy will serve (https only)
    IMAGE_HOSTS = (
        "ytimg.com", "ggpht.com", "googleusercontent.com", "mozusercontent.com"
    )
    IMAGE_MAX_BYTES = 512 * 1024
    IMAGE_TIMEOUT = 10.0
    _image_cache: dict[str, tuple[bytes, str]] = {}
    _image_lock = threading.Lock()
    _IMAGE_CACHE_LIMIT = 64
    # bounded worker pool: a stalled CDN shouldn't be able to occupy
    # every handler thread with lingering fetch workers
    _image_semaphore = threading.BoundedSemaphore(4)
    _image_inflight: set[str] = set()

    def image_allowed(self, url: str) -> bool:
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return False
        if parsed.scheme != "https" or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        return any(host == h or host.endswith("." + h) for h in self.IMAGE_HOSTS)

    def fetch_image(self, url: str) -> tuple[bytes | None, str]:
        """Bounded artwork fetch: allowlisted https hosts — validated on
        the initial URL AND every redirect hop — a TRUE total deadline
        enforced across connection, redirects, headers, and body, a
        bounded worker pool (max 4 concurrent fetches; a stalled CDN
        cannot occupy the daemon with lingering workers), connection
        cancellation on deadline (the worker closes its socket so a
        blocked connect/read is released rather than left running),
        512KB response cap, image/* content-type only, small in-memory
        cache. Returns (bytes, content_type) or (None, '')."""
        if not self.image_allowed(url):
            return None, ""
        with self._image_lock:
            if url in self._image_cache:
                return self._image_cache[url]
            if url in self._image_inflight:
                return None, ""          # already being fetched
            self._image_inflight.add(url)
        result: list = [None, ""]
        cancel: list = [None]            # live socket, for deadline close

        def worker() -> None:
            try:
                opener = urllib.request.build_opener(
                    _AllowlistRedirectHandler(self.image_allowed))
                req = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) lyrigen/0.2"})
                deadline = time.monotonic() + self.IMAGE_TIMEOUT
                with opener.open(req, timeout=5.0) as r:
                    # capture the live socket so the deadline path can
                    # force-close it, releasing a blocked connect/read
                    try:
                        cancel[0] = r.fp.raw._sock
                    except (AttributeError, OSError):
                        pass
                    ctype = r.headers.get("Content-Type", "")
                    if not ctype.startswith("image/"):
                        return
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return
                        # shrink the socket timeout as the deadline
                        # approaches so a blocking read cannot outlive it
                        try:
                            r.fp.raw._sock.settimeout(max(0.1, min(5.0, remaining)))
                        except (AttributeError, OSError):
                            pass
                        chunk = r.read(16 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.IMAGE_MAX_BYTES:
                            return
                        chunks.append(chunk)
                    result[0], result[1] = b"".join(chunks), ctype
            except (OSError, ValueError):
                pass
            finally:
                with self._image_lock:
                    self._image_inflight.discard(url)

        # worker pool bound: at most 4 fetch workers at once; a caller
        # that can't acquire a slot returns empty rather than queueing
        # yet another lingering thread
        if not self._image_semaphore.acquire(timeout=0.5):
            with self._image_lock:
                self._image_inflight.discard(url)
            return None, ""
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        # the join IS the total deadline: it covers connection,
        # redirects, headers, and body — not just the gaps between reads
        t.join(self.IMAGE_TIMEOUT)
        if t.is_alive():
            # cancel: force-close the worker's socket so a blocked
            # connect or read is released NOW rather than lingering
            sock = cancel[0]
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self._image_semaphore.release()
            return None, ""
        self._image_semaphore.release()
        if result[0] is None:
            return None, ""
        data, ctype = result
        entry = (data, ctype)
        with self._image_lock:
            self._image_cache[url] = entry
            if len(self._image_cache) > self._IMAGE_CACHE_LIMIT:
                for key in list(self._image_cache)[:len(self._image_cache) - self._IMAGE_CACHE_LIMIT]:
                    del self._image_cache[key]
        return entry

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cache = LyricsCache(cfg)
        self._engine: object | None = None
        self.state = _QueueState()
        self._worker: threading.Thread | None = None
        self.on_result: list = []   # callbacks(BakeResult), run in worker
        self._durations: dict[str, float] = {}   # url -> seconds

    def search_media(self, query: str, limit: int = 3) -> list[dict]:
        """YouTube search via yt-dlp metadata (no download).
        For the panel's search box: type a song, play it in the browser."""
        try:
            proc = subprocess.run(
                [self.cfg.yt_dlp, f"ytsearch{limit}:{query}",
                 "--skip-download", "--no-playlist", "--no-warnings", "-q",
                 "--print", "%(id)s\t%(title)s\t%(duration_string)s"],
                capture_output=True, text=True, timeout=90,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        out: list[dict] = []
        for line in (proc.stdout or "").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].strip():
                out.append({
                    "id": parts[0].strip(),
                    "title": parts[1].strip(),
                    "duration": parts[2].strip() if len(parts) > 2 else "",
                })
        return out

    def media_duration(self, url: str) -> float | None:
        """Media duration via yt-dlp metadata (no download), cached.
        For the panels: Firefox withholds mpris:length while playing."""
        if url in self._durations:
            return self._durations[url]
        try:
            proc = subprocess.run(
                [self.cfg.yt_dlp, "--get-duration", "--no-playlist", "-q", url],
                capture_output=True, text=True, timeout=90,
            )
            dur = _parse_duration(proc.stdout.strip() if proc.returncode == 0 else "")
            if dur is not None:
                self._durations[url] = dur
                return dur
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None

    # ---------------- Synchronous pipeline ----------------

    def bake(self, job: BakeJob, word_level: bool = True, cache_result: bool = True) -> BakeResult:
        started = time.time()
        temp_dirs: list[Path] = []
        try:
            audio, is_temp = resolve(job.source, self.cfg)
            if is_temp:
                temp_dirs.append(Path(audio).parent)
            if self.cfg.separate:
                separated = separate_vocals(audio, self.cfg)
                if separated:
                    # demucs layout: <tmpdir>/htdemucs/<stem>/vocals.wav —
                    # the temp root is three levels above the stem file
                    temp_dirs.append(Path(separated).parents[2])
                    audio = separated

            # NOTE: no initial_prompt from known lyrics — priming makes
            # whisper absorb the prompt words and skip transcribing them,
            # which breaks alignment far worse than it helps. The token
            # aligner handles missing/mismatched words on its own.
            words = self.engine().transcribe(audio)
            if not words:
                return BakeResult(job, False, error="no speech detected",
                                  seconds=time.time() - started)

            # Coverage guard: a transcription that only heard a sliver of
            # the song (VAD strays, interior voids, decode hiccups) must
            # NOT be cached as a ready LRC — it would stick forever. Fail
            # instead so the next play retries. End-reach alone misses
            # interior voids (a stray end word "covers" everything), so
            # voiced density is checked too.
            duration = audio_duration(audio)
            reached = max((w.end for w in words), default=0.0)
            voiced = sum(max(0.0, w.end - w.start) for w in words)
            if duration > 90 and (
                reached < max(30.0, 0.35 * duration)
                or voiced < 0.15 * duration
            ):
                return BakeResult(
                    job, False,
                    error=f"coverage too low: heard {reached:.0f}s of {duration:.0f}s",
                    seconds=time.time() - started,
                )

            lines = None
            if job.text:
                text_lines = [
                    ln for ln in (job.text or "").splitlines() if ln.strip()
                ]
                lines = align_to_text(words, text_lines, self.cfg)
            if lines is None:
                lines = words_to_lines(words, self.cfg)
            lines = insert_gap_lines(lines, self.cfg)

            length = max((w.end for w in words), default=0.0)
            lrc = format_lrc(
                lines,
                title=job.title,
                artist=job.artist,
                album=job.album,
                length=length,
                word_level=word_level,
            )
            if cache_result:
                self.cache.put(job.key, lrc)
            return BakeResult(
                job, True, lrc=lrc,
                seconds=time.time() - started,
                word_count=len(words),
            )
        except (AcquireError, OSError, RuntimeError, ValueError) as exc:
            return BakeResult(job, False, error=str(exc),
                              seconds=time.time() - started)
        finally:
            # The downloaded audio is disposable: keep only the LRC.
            # (User-provided local files are never touched — resolve()
            # only marks its own downloads as temp.)
            for td in temp_dirs:
                shutil.rmtree(td, ignore_errors=True)

    def engine(self):
        if self._engine is None:
            self._engine = make_engine(self.cfg)
        return self._engine

    # ---------------- Background queue ----------------

    def enqueue(self, job: BakeJob) -> str:
        """Returns: 'ready' | 'queued' | 'pending' | 'full'."""
        if self.cache.has(job.key):
            return "ready"
        with self.state.lock:
            if job.key in self.state.queued_keys:
                return "pending"
            if self.state.running and self.state.running.key == job.key:
                return "pending"
            if len(self.state.pending) >= self.cfg.max_queue:
                return "full"
            self.state.pending.append(job)
            self.state.queued_keys.add(job.key)
        self._ensure_worker()
        return "queued"

    def status(self, key: str) -> str:
        """'ready' | 'pending' | 'unknown'."""
        if self.cache.has(key):
            return "ready"
        with self.state.lock:
            if (key in self.state.queued_keys
                    or (self.state.running and self.state.running.key == key)):
                return "pending"
        return "unknown"

    def snapshot(self) -> dict:
        with self.state.lock:
            return {
                "running": self.state.running.label if self.state.running else None,
                "queued": [j.label for j in self.state.pending],
                "cached": len(self.cache.all_keys()),
                "last_error": dict(self.state.last_error),
            }

    def _ensure_worker(self) -> None:
        with self.state.lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._work, name="lyrigen-worker", daemon=True
            )
            self._worker.start()

    def _work(self) -> None:
        while True:
            with self.state.lock:
                self.state.running = (
                    self.state.pending.popleft()
                    if self.state.pending else None
                )
                if self.state.running is None:
                    return
                job = self.state.running
            result = self.bake(job)
            with self.state.lock:
                self.state.queued_keys.discard(job.key)
                if not result.ok:
                    self.state.last_error[job.key] = result.error
                self.state.running = None
            for cb in list(self.on_result):
                try:
                    cb(result)
                except Exception as exc:  # noqa: BLE001 - callbacks are guests
                    print(f"[lyrigen] result callback failed: {exc}")


def _prompt(text: str | None) -> str | None:
    """Kept for future engine experiments; currently unused (see bake)."""
    if not text:
        return None
    cleaned = plain_text_from_lrc(text) if text.lstrip().startswith("[") else text
    words = cleaned.split()
    return " ".join(words[:64]) or None
