"""The player: an idle mpv instance driven over its JSON IPC socket
(its own systemd user unit — music survives daemon restarts), with the
SQLite library as the QUEUE OWNER. mpv mirrors the DB queue; play
events flow back into the library; the queue auto-fills from the
current context (station or artist) so the music keeps rolling.

No account touches any of this: mpv resolves each URL through yt-dlp
unauthenticated. MPRIS comes from the system mpv-mpris plugin, so the
whole bar stack follows this player unchanged.

mpv IPC notes (hard-won): get_property needs DASH-form property names
(playlist-count — underscore forms return "property not found"); the
greeting is a length-prefixed raw object; command replies are matched
by request_id.
"""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

from lyrigen.config import Config
from lyrigen.library import Library
from lyrigen import sources

_UNIT = "lyrigen-player"
_AUDIO_FMT = "bestaudio/best"
_VIDEO_FMT = "bestvideo*+bestaudio/best"


class PlayerError(RuntimeError):
    pass


class MpvPlayer:
    """One persistent IPC connection + a reader thread that dispatches
    command replies (by request_id) and property-change events."""

    def __init__(self, cfg: Config, library: Library):
        self.cfg = cfg
        self.library = library
        self.sock_path = Path(cfg.mpv_socket_path).expanduser()
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._pending: dict[int, list] = {}   # request_id -> [event, reply]
        self._req = 0
        self._current_track: dict | None = None
        self._syncing = False

    # ---------------- lifecycle ----------------

    def ensure(self) -> bool:
        if self._sock is not None:
            return True
        try:
            self._connect()
            return True
        except (OSError, PlayerError):
            pass
        try:
            subprocess.run(
                ["systemctl", "--user", "start", _UNIT],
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
        self._observe("idle-active")
        self._observe("playlist-playing-pos")
        self._rehydrate()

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
        while self._sock is not None:
            try:
                chunk = self._sock.recv(65536)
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
        if msg.get("event") != "property-change":
            return
        name = msg.get("name")
        if name == "idle-active" and msg.get("data") is True:
            threading.Thread(target=self._auto_fill, daemon=True).start()
        elif name == "playlist-playing-pos":
            pos = msg.get("data")
            if isinstance(pos, int) and pos >= 0:
                threading.Thread(
                    target=self._on_track_start, args=(pos,), daemon=True
                ).start()

    def command(self, name: str, *args, timeout: float = 8.0):
        if self._sock is None:
            raise PlayerError("not connected")
        with self._lock:
            self._req += 1
            rid = self._req
        done = threading.Event()
        self._pending[rid] = [done, None]
        msg = {"command": [name, *args], "request_id": rid}
        try:
            with self._lock:
                if self._sock is None:
                    raise PlayerError("connection lost")
                self._sock.sendall((json.dumps(msg) + "\n").encode())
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

    # ---------------- queue <-> mpv sync ----------------

    def _urls(self, track_ids: list[str]) -> list[str]:
        return [f"https://www.youtube.com/watch?v={t}" for t in track_ids]

    def _rehydrate(self) -> None:
        """On (re)connect: mirror the DB queue into the idle player."""
        ids = self.library.queue()
        if not ids:
            return
        try:
            if self.command("get_property", "playlist-count") == 0:
                self._syncing = True
                for url in self._urls(ids):
                    self.command("loadfile", url, "append-play")
                self._syncing = False
        except PlayerError:
            self._syncing = False

    def sync(self) -> None:
        """Full rebuild of mpv's playlist from the DB queue (used after
        structural queue edits when the player is idle/stopped)."""
        if not self.ensure():
            raise PlayerError("player unit unavailable")
        ids = self.library.queue()
        self._syncing = True
        try:
            self.command("stop")
            self.command("playlist_clear")
            for url in self._urls(ids):
                self.command("loadfile", url, "append-play")
            if ids:
                self.command("playlist_play_index", 0)
        finally:
            self._syncing = False

    def _on_track_start(self, pos: int) -> None:
        """mpv advanced to queue position pos: record the play, remember
        the track, trigger its bake, maybe auto-fill."""
        if self._syncing:
            return
        ids = self.library.queue()
        if pos >= len(ids):
            return
        track_id = ids[pos]
        track = self.library.track(track_id) or {"id": track_id}
        self._current_track = track
        try:
            self.library.record_play(track_id)
        except Exception:  # noqa: BLE001 — never break playback
            pass
        # link an existing metadata-keyed LRC to this track id
        try:
            from lyrigen.cache import cache_key
            if not self.library.bake_for(track_id):
                key = cache_key(track.get("artist") or "",
                                track.get("title") or "", "")
                if (Path(self.cfg.cache_dir) / f"{key}.lrc").exists():
                    self.library.bake_record(track_id, key)
        except Exception:  # noqa: BLE001
            pass
        remaining = len(ids) - pos - 1
        if remaining < 2:
            self._auto_fill()

    # ---------------- public API ----------------

    def play_tracks(self, tracks: list[dict], append: bool = False) -> None:
        """Play (replace) or append tracks: [{id, title, artist, ...}]."""
        if not tracks:
            return
        for t in tracks:
            self.library.upsert_track(t)
        if append:
            self.library.queue_append([t["id"] for t in tracks])
            if self.ensure():
                was_idle = self.command("get_property", "idle-active")
                for t in tracks:
                    self.command("loadfile",
                                  f"https://www.youtube.com/watch?v={t['id']}",
                                  "append-play")
                if was_idle:
                    self.command("playlist_play_index", 0)
        else:
            self.library.queue_set([t["id"] for t in tracks])
            first = tracks[0]
            self.library.set_fill_context({
                "type": "artist",
                "id": first["id"],
                "title": first.get("title", ""),
                "artist": first.get("artist", ""),
            })
            if self.ensure():
                self._set_video_format()
                self.command("loadfile",
                             f"https://www.youtube.com/watch?v={first['id']}",
                             "replace")
                for t in tracks[1:]:
                    self.command("loadfile",
                                 f"https://www.youtube.com/watch?v={t['id']}",
                                 "append-play")

    def play_station(self, station: dict, tracks: list[dict]) -> None:
        """Start a station session: queue = station tracks, context set."""
        self.play_tracks(tracks)
        # set AFTER play_tracks — its replace path writes an artist
        # context; the station context must win
        self.library.set_fill_context({"type": "station", "id": station["id"],
                                       "title": station.get("title", "")})
        self.library.station_tracks_set(station["id"], [t["id"] for t in tracks])

    def queue_remove(self, position: int) -> None:
        ids = self.library.queue()
        if 0 <= position < len(ids):
            self.library.queue_remove(position)
            try:
                self.command("playlist_remove", position)
            except PlayerError:
                pass

    def queue_move(self, position: int, new_position: int) -> None:
        self.library.queue_move(position, new_position)
        try:
            # mpv playlist_move: from, to (to can exceed length = append)
            self.command("playlist_move", position, new_position)
        except PlayerError:
            pass

    def queue_clear(self) -> None:
        self.library.queue_clear()
        self.library.set_fill_context({})
        try:
            self.command("playlist_clear")
            self.command("stop")
        except PlayerError:
            pass

    def set_video(self, on: bool) -> None:
        self.library.set_meta("video_mode", "1" if on else "0")
        self._set_video_format()

    def video_on(self) -> bool:
        return self.library.get_meta("video_mode", "0") == "1"

    def volume(self) -> float:
        try:
            if self.ensure():
                return float(self.command("get_property", "volume") or 100)
        except PlayerError:
            pass
        return -1

    def set_volume(self, level: float) -> float:
        level = max(0.0, min(100.0, level))
        try:
            if self.ensure():
                self.command("set_property", "volume", level)
                return level
        except PlayerError:
            pass
        return -1

    def _set_video_format(self) -> None:
        fmt = self.video_on() and _VIDEO_FMT or _AUDIO_FMT
        try:
            self.command("set_property", "ytdl-format", fmt)
        except PlayerError:
            pass

    def current(self) -> dict | None:
        try:
            pos = self.command("get_property", "playlist-playing-pos")
        except PlayerError:
            pos = None
        track = self._current_track
        if isinstance(pos, int) and pos >= 0:
            ids = self.library.queue()
            if pos < len(ids):
                t = self.library.track(ids[pos])
                if t:
                    track = t
        return track

    # ---------------- auto-fill (the radio) ----------------

    def _auto_fill(self) -> None:
        """Queue ran dry (or is about to): extend from the fill context."""
        if self._syncing or not self.cfg.radio:
            return
        ctx = self.library.fill_context()
        tracks: list[dict] = []
        if ctx.get("type") == "station":
            station_id = ctx.get("id", "")
            known = self.library.station_tracks(station_id)
            played = {r["track_id"] for r in self.library._query(
                "SELECT DISTINCT track_id FROM plays ORDER BY id DESC LIMIT 60"
            )}
            fresh = [t for t in known if t not in played]
            if fresh:
                tracks = self.library.tracks(fresh[:3])
            if not tracks:
                # station exhausted: re-resolve and rotate
                try:
                    resolved = sources.station_tracks(self.cfg, station_id)
                    if resolved:
                        self.library.station_tracks_set(
                            station_id, [t["id"] for t in resolved])
                        tracks = resolved[:3]
                except Exception:  # noqa: BLE001 — radio is best-effort
                    pass
        if not tracks:
            # artist-context (or no context): seed from the last track
            track = self._current_track or {}
            seed = track.get("artist") or track.get("title") or ""
            if seed:
                try:
                    results = sources.search(self.cfg, seed, limit=6)
                    played = set(self.library.queue())
                    tracks = [t for t in results
                              if t["id"] not in played][:3]
                except Exception:  # noqa: BLE001
                    pass
        if not tracks:
            return
        for t in tracks:
            self.library.upsert_track(t)
        self.library.queue_append([t["id"] for t in tracks])
        if self.ensure():
            was_idle = self.command("get_property", "idle-active")
            for t in tracks:
                self.command("loadfile",
                             f"https://www.youtube.com/watch?v={t['id']}",
                             "append-play")
            if was_idle:
                self.command("playlist_play_index", 0)

    def stop(self) -> None:
        self.command("playlist_clear")
        self.command("stop")
