"""The built-in YouTube player: an idle mpv instance driven over its
JSON IPC socket, running as its own systemd user unit so music survives
daemon restarts.

No account touches any of this: mpv resolves each URL through yt-dlp
unauthenticated (bestaudio only), and MPRIS comes from the system
mpv-mpris plugin — the whole bar plugin stack follows it unchanged.

Radio continuation: YouTube's RD mixes are session-locked and mirror
APIs are dead, so when the queue runs out the daemon seeds a yt-dlp
search from the last track's artist/channel and keeps the music rolling.
"""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

from lyrigen.config import Config


class PlayerError(RuntimeError):
    pass


class MpvPlayer:
    """One persistent IPC connection + a reader thread that dispatches
    command replies (by request_id) and property-change events."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sock_path = Path(cfg.mpv_socket_path).expanduser()
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._pending: dict[int, list] = {}   # request_id -> [event, reply]
        self._req = 0
        self.current: dict | None = None      # last loaded {id,title,artist}
        self._history: list[str] = []
        self._load_history()

    # ---------------- lifecycle ----------------

    def ensure(self) -> bool:
        """Connect, starting the systemd unit if the socket is absent."""
        if self._sock is not None:
            return True
        try:
            self._connect()
            return True
        except (OSError, PlayerError):
            pass
        try:
            subprocess.run(
                ["systemctl", "--user", "start", "lyrigen-player"],
                capture_output=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        for _ in range(20):
            time.sleep(0.25)
            try:
                self._connect()
                return True
            except (OSError, PlayerError):
                continue
        return False

    def _connect(self) -> None:
        if not self.sock_path.exists():
            raise PlayerError(f"no socket at {self.sock_path}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.connect(str(self.sock_path))
        self._sock = sock
        self._reader = threading.Thread(
            target=self._read_loop, name="lyrigen-mpv", daemon=True
        )
        self._reader.start()
        # NOTE: mpv's IPC uses DASH-form property names (idle-active);
        # underscore forms return "property not found" from get_property.
        self._observe("idle-active")

    def close(self) -> None:
        with self._lock:
            sock, self._sock = self._sock, None
        if sock:
            try:
                sock.close()
            except OSError:
                pass

    # ---------------- wire protocol ----------------

    def _read_loop(self) -> None:
        buf = b""
        sock = self._sock
        while sock is not None:
            try:
                chunk = sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                self._dispatch(msg)
        self.close()

    def _dispatch(self, msg: dict) -> None:
        rid = msg.get("request_id")
        if rid in self._pending:
            self._pending[rid][1] = msg
            self._pending[rid][0].set()
            return
        if msg.get("event") == "property-change":
            if msg.get("name") == "idle-active" and msg.get("data") is True:
                threading.Thread(
                    target=self._radio_continue, daemon=True
                ).start()

    def command(self, name: str, *args, timeout: float = 8.0) -> dict:
        if self._sock is None:
            raise PlayerError("not connected")
        with self._lock:
            self._req += 1
            rid = self._req
        done = threading.Event()
        self._pending[rid] = [done, None]
        msg = {"command": [name, *args], "request_id": rid, "async": False}
        try:
            with self._lock:
                if self._sock is None:
                    raise PlayerError("connection lost")
                self._sock.sendall(
                    (json.dumps(msg) + "\n").encode())
        except OSError as exc:
            self._pending.pop(rid, None)
            self.close()
            raise PlayerError(f"socket write failed: {exc}") from exc
        if not done.wait(timeout):
            self._pending.pop(rid, None)
            raise PlayerError(f"timeout waiting for {name}")
        reply = self._pending.pop(rid)[1] or {}
        if reply.get("error") not in (None, "success"):
            raise PlayerError(f"{name}: {reply.get('error')}")
        return reply.get("data")

    def _observe(self, prop: str) -> None:
        try:
            with self._lock:
                self._req += 1
                rid = self._req
            self._sock.sendall((json.dumps({
                "command": ["observe_property", rid, prop],
                "request_id": rid,
            }) + "\n").encode())
        except OSError:
            pass

    # ---------------- playback ----------------

    def play(self, url: str, title: str = "", artist: str = "",
             append: bool = False) -> None:
        if not self.ensure():
            raise PlayerError("mpv player unit unavailable")
        mode = "append-play" if append else "replace"
        self.command("loadfile", url, mode)
        vid = url.rsplit("=", 1)[-1].split("&", 1)[0]
        if not append:
            self.current = {"id": vid, "title": title, "artist": artist}
            self._remember(vid)
        self._save_history()

    def stop(self) -> None:
        self.command("playlist_clear")
        self.command("stop")

    # ---------------- radio continuation ----------------

    def _radio_continue(self) -> None:
        """Playlist ran dry: seed a search from the last track and
        keep the music rolling."""
        if not self.cfg.radio or not self.current:
            return
        seed = self.current.get("artist") or self.current.get("title") or ""
        if not seed:
            return
        try:
            results = _search_related(seed, self._history)
        except Exception:  # noqa: BLE001 — radio is best-effort
            return
        if not results:
            return
        for r in results:
            url = f"https://www.youtube.com/watch?v={r['id']}"
            try:
                self.command("loadfile", url, "append-play")
                self._remember(r["id"])
            except PlayerError:
                return
        self.current = results[0]
        self._save_history()

    def _remember(self, vid: str) -> None:
        if vid not in self._history:
            self._history.append(vid)
            if len(self._history) > 200:
                self._history = self._history[-200:]

    def _history_path(self) -> Path:
        return Path(self.cfg.cache_dir).parent / "lyrigen" / "played.json"

    def _load_history(self) -> None:
        path = self._history_path()
        try:
            self._history = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._history = []

    def _save_history(self) -> None:
        path = self._history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._history[-200:]), encoding="utf-8")


def _search_related(seed: str, exclude: list[str]) -> list[dict]:
    """yt-dlp search seeded by the last track's artist; skips recently
    played videos."""
    proc = subprocess.run(
        ["yt-dlp", f"ytsearch4:{seed}", "--skip-download", "--no-playlist",
         "--no-warnings", "-q", "--print", "%(id)s\t%(title)s"],
        capture_output=True, text=True, timeout=90,
    )
    out = []
    for line in (proc.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip():
            vid, title = parts[0].strip(), parts[1].strip()
            if vid in exclude:
                continue
            artist = ""
            if " - " in title:
                artist, title = title.split(" - ", 1)
                artist, title = artist.strip(), title.strip()
            out.append({"id": vid, "title": title, "artist": artist})
            if len(out) >= 2:
                break
    return out
