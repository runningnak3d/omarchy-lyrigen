"""Local HTTP daemon: the plugin's lyrics backend.

Endpoints (all JSON unless noted):
  GET  /api/lyrics?artist=&title=&album=   -> {status: ready|pending, lrc?}
                                               404 {status: unknown}
  POST /api/queue    {artist,title,album,fileUrl,transcriptText}
                                          -> 202 {status: queued|pending|ready|full}
  POST /api/transcribe {fileUrl, transcriptText?, isWordLevel?, format?}
                                          -> 200 text/plain (Karadeo-shaped,
                                             synchronous, no cache writes)
  GET  /api/status                        -> queue/cache snapshot
  GET  /api/health                        -> {ok: true}
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lyrigen.baker import Baker, BakeJob
from lyrigen.cache import cache_key
from lyrigen.config import Config
from lyrigen.lrc import plain_text_from_lrc

MAX_BODY = 2 * 1024 * 1024  # 2 MB of transcriptText is plenty


class LyrigenHandler(BaseHTTPRequestHandler):
    server_version = "lyrigen/0.1"

    # injected by serve():
    baker: Baker
    cfg: Config

    # ---- plumbing ----

    def log_message(self, fmt: str, *args) -> None:  # quiet default
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str, ctype: str) -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            raise ValueError("bad body length")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    # ---- routes ----

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"ok": True})
        elif parsed.path == "/api/status":
            self._send_json(200, self.baker.snapshot())
        elif parsed.path == "/api/search":
            q = urllib.parse.parse_qs(parsed.query)
            query = (q.get("q") or [""])[0].strip()
            if not query:
                self._send_json(400, {"error": "q required"})
                return
            results = self.baker.search_media(query)
            if not results:
                self._send_json(404, {"error": "no results"})
            else:
                self._send_json(200, {"results": results})
        elif parsed.path == "/api/duration":
            q = urllib.parse.parse_qs(parsed.query)
            url = (q.get("url") or [""])[0]
            if not url or not url.startswith(("http://", "https://")):
                self._send_json(400, {"error": "url required"})
                return
            dur = self.baker.media_duration(url)
            if dur is None or dur <= 0:
                self._send_json(404, {"error": "no duration"})
            else:
                self._send_json(200, {"duration": dur})
        elif parsed.path == "/api/lyrics":
            q = urllib.parse.parse_qs(parsed.query)
            artist = (q.get("artist") or [""])[0]
            title = (q.get("title") or [""])[0]
            album = (q.get("album") or [""])[0]
            key = cache_key(artist, title, album)
            state = self.baker.status(key)
            if state == "ready":
                self._send_json(200, {
                    "status": "ready",
                    "lrc": self.baker.cache.get(key),
                })
            elif state == "pending":
                self._send_json(200, {"status": "pending"})
            else:
                self._send_json(404, {"status": "unknown"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            data = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"bad request: {exc}"})
            return

        if parsed.path == "/api/queue":
            self._handle_queue(data)
        elif parsed.path == "/api/play":
            self._handle_play(data)
        elif parsed.path == "/api/transcribe":
            self._handle_transcribe(data)
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_queue(self, data: dict) -> None:
        artist = str(data.get("artist") or "")
        title = str(data.get("title") or "")
        album = str(data.get("album") or "")
        file_url = str(data.get("fileUrl") or "")
        transcript = data.get("transcriptText")

        if not title:
            self._send_json(400, {"error": "title required"})
            return
        if not file_url:
            self._send_json(400, {"error": "fileUrl required (no audio source)"})
            return
        if isinstance(transcript, str):
            transcript = plain_text_from_lrc(transcript) if transcript.lstrip().startswith("[") else transcript
            if not transcript.strip():
                transcript = None

        job = BakeJob(
            key=cache_key(artist, title, album),
            artist=artist, title=title, album=album,
            source=file_url, text=transcript,
        )
        state = self.baker.enqueue(job)
        code = 202 if state == "queued" else 200
        self._send_json(code, {"status": state})

    def _handle_play(self, data: dict) -> None:
        """Play a URL. Routing order honors cfg.player:
        mpv (built-in player, no browser/account) -> browser (Marionette
        tab-reuse) -> new-tab (caller xdg-opens)."""
        url = str(data.get("url") or "")
        title = str(data.get("title") or "")
        artist = str(data.get("artist") or "")
        if not url.startswith(("http://", "https://")):
            self._send_json(400, {"error": "url required"})
            return

        if self.cfg.player == "mpv":
            try:
                # starting the built-in player pauses whatever else is
                # playing — new music means the old music stops
                try:
                    subprocess.run(
                        ["playerctl", "-a", "pause"],
                        capture_output=True, timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
                self.get_player().play(url, title=title, artist=artist)
                self._send_json(200, {"ok": True, "method": "player"})
                return
            except Exception as exc:  # noqa: BLE001 — fall through
                print(f"[lyrigen] mpv player failed ({exc}) — trying browser")

        from lyrigen import browser

        try:
            previous = browser.navigate_tab(url)
            if previous is not None:
                self._send_json(200, {"ok": True, "method": "tab",
                                      "previous": previous})
                return
            self._send_json(200, {"ok": True, "method": "new-tab"})
        except Exception as exc:  # noqa: BLE001 — marionette down/broken
            self._send_json(200, {"ok": True, "method": "new-tab",
                                  "reason": str(exc)[:150]})

    _player = None

    def get_player(self):
        if self._player is None:
            from lyrigen.player import MpvPlayer

            self._player = MpvPlayer(self.cfg)
        return self._player

    def _handle_transcribe(self, data: dict) -> None:
        file_url = str(data.get("fileUrl") or "")
        transcript = data.get("transcriptText")
        fmt = str(data.get("format") or "lrc").lower()
        word_level = bool(data.get("isWordLevel", True))

        if not file_url:
            self._send_json(400, {"error": "fileUrl required"})
            return
        if fmt not in ("lrc", "txt"):
            self._send_json(400, {"error": f"unsupported format: {fmt}"})

        # Synchronous, stateless (Karadeo-shaped). Run outside the queue.
        job = BakeJob(key=f"adhoc|{file_url}", source=file_url,
                      text=transcript if isinstance(transcript, str) else None)
        result = self.baker.bake(job, word_level=word_level, cache_result=False)
        if not result.ok:
            self._send_json(500, {"error": result.error or "transcription failed"})
            return
        if fmt == "txt":
            self._send_text(200, plain_text_from_lrc(result.lrc),
                            "text/plain; charset=utf-8")
        else:
            self._send_text(200, result.lrc, "text/plain; charset=utf-8")


def serve(cfg: Config) -> None:
    baker = Baker(cfg)

    class Handler(LyrigenHandler):
        pass

    Handler.baker = baker
    Handler.cfg = cfg
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    print(f"[lyrigen] listening on http://{cfg.host}:{cfg.port} "
          f"(model={cfg.model} cache={cfg.cache_dir})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
