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
        # last known queue position of the playing track — None once mpv
        # goes idle. A non-None value at socket EOF means mpv died while
        # music was playing (video window closed) → recover.
        self._last_pos: int | None = None
        # resume target for the rehydrate that follows a recover
        self._resume_idx: int | None = None
        self._filling = False   # auto-fill mutex — concurrent events race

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
        died_playing = False
        while self._sock is not None:
            try:
                chunk = self._sock.recv(65536)
            except OSError:
                died_playing = self._last_pos is not None
                break
            if not chunk:
                died_playing = self._last_pos is not None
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
        if died_playing:
            # The user closed the video window: mpv exits cleanly (code
            # 0), so the unit's Restart=on-failure does NOT fire. Recover
            # the queue instead of going silent.
            threading.Thread(target=self._recover, daemon=True).start()

    def _recover(self) -> None:
        """mpv died while music was playing. Restart the unit and resume
        the queue at the track that was on — _rehydrate honors
        _resume_idx so the queue replays from there, not from the top."""
        ids = self.library.queue()
        pos = self._last_pos
        self._last_pos = None
        if pos is None or not ids:
            return
        # set BEFORE any wait — a concurrent ensure() (UI poll) may reach
        # _rehydrate first and must find the resume target in place
        self._resume_idx = max(0, min(pos, len(ids) - 1))
        try:
            time.sleep(1.0)   # let systemd settle after the clean exit
            self.ensure()
            # The fresh mpv starts with the unit's audio default, so the
            # live state is audio-only no matter what the meta says — and
            # closing the video window MEANS "video off". Persist that
            # intent so the pill, the meta and the format agree.
            if self.video_on():
                self.set_video(False)
        except Exception:  # noqa: BLE001 — never leave the flag wedged
            self._resume_idx = None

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
            self._last_pos = None   # natural stop — no recovery wanted
            threading.Thread(target=self._auto_fill, daemon=True).start()
        elif name == "playlist-playing-pos":
            pos = msg.get("data")
            if isinstance(pos, int) and pos >= 0:
                self._last_pos = pos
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
        """On (re)connect: mirror the DB queue into the idle player, and
        clear mpv when the DB queue is empty (the two can diverge after
        external queue clears or daemon restarts)."""
        ids = self.library.queue()
        try:
            mpv_count = self.command("get_property", "playlist-count") or 0
            if not ids:
                if mpv_count > 0:
                    # DB queue empty but mpv still playing stale tracks
                    self._syncing = True
                    self.command("playlist_clear")
                    self.command("stop")
                    self._syncing = False
                return
            if mpv_count == 0:
                resume = self._resume_idx
                self._resume_idx = None
                self._syncing = True
                for url in self._urls(ids):
                    # resume: rebuild the full queue silently (order must
                    # stay aligned with the DB queue), jump after
                    self.command("loadfile", url,
                                 "append" if resume is not None
                                 else "append-play")
                self._syncing = False
                if resume is not None and resume < len(ids):
                    self.command("playlist_play_index", resume)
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

    def queue_add(self, tracks: list[dict]) -> None:
        """Append to the queue WITHOUT starting playback (the phone
        app's add-to-queue): library queue grows, mpv playlist grows
        with plain 'append' — an idle player stays idle."""
        if not tracks:
            return
        for t in tracks:
            self.library.upsert_track(t)
        self.library.queue_append([t["id"] for t in tracks])
        if self.ensure():
            for t in tracks:
                self.command("loadfile",
                             f"https://www.youtube.com/watch?v={t['id']}",
                             "append")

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

    def jump_to(self, position: int) -> None:
        """Jump playback to the given queue position (click-to-play in
        the queue view)."""
        ids = self.library.queue()
        if 0 <= position < len(ids):
            try:
                self.command("playlist_play_index", position)
            except PlayerError:
                pass

    def set_video(self, on: bool) -> None:
        self.library.set_meta("video_mode", "1" if on else "0")
        self._set_video_format()
        # ytdl-format only affects the NEXT load — the currently playing
        # stream needs its own handling or the toggle does nothing live
        self._apply_video_live(on)

    def _apply_video_live(self, on: bool) -> None:
        """Apply the video toggle to the current playback. A video-format
        load has a real video track: flip mpv's `vid` property — the
        window closes/reopens instantly, audio never hiccups. An
        audio-only load has no video stream to un-hide: turning video ON
        must reload the file (yt-dlp re-resolves with the video format
        already set above), resuming at the current position."""
        try:
            if not self.ensure():
                return
            has_video = any(
                t.get("type") == "video" and not t.get("albumart")
                for t in (self.command("get_property", "track-list") or []))
            if not has_video:
                if not on:
                    return   # already audio-only — nothing to close
                path = self.command("get_property", "path")
                if not path:
                    return   # idle — next load picks up the format
                pos = self.command("get_property", "playback-time") or 0
                # mpv 0.38+: loadfile url <flags> <index=-1> <options>
                self.command("loadfile", path, "replace", -1,
                             {"start": str(int(pos))})
                return
            self.command("set_property", "vid", "auto" if on else "no")
        except PlayerError:
            pass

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
        """Queue ran dry (or is about to): extend from the fill context.
        Radio behavior: dedup by normalized title (no live/remaster
        repeats), and diversify — the artist context pulls from OTHER
        top artists, stations, and genre seeds, not just the current
        artist on repeat. Guarded by a mutex — concurrent track-start
        events can race and double-fill."""
        if self._syncing or not self.cfg.radio or self._filling:
            return
        self._filling = True
        try:
            self._auto_fill_inner()
        finally:
            self._filling = False

    def _auto_fill_inner(self) -> None:
        if self._syncing or not self.cfg.radio:
            return
        # empty fill-context = user cleared the queue (queue_clear
        # resets the context). Don't auto-fill from nothing — the
        # idle event after a clear was filling the queue with
        # "similar" tracks before the user's next search landed.
        ctx = self.library.fill_context()
        if not ctx:
            return

        # what's already in the queue + recently played — normalized
        # titles, so live versions and remasters of the same song dedup
        queue_tracks = self.library.queue_tracks()
        recent = self.library._query(
            "SELECT DISTINCT track_id FROM plays ORDER BY id DESC LIMIT 80")
        known_ids = set(self.library.queue())
        known_ids.update(r["track_id"] for r in recent)
        existing_norms: set[str] = set()
        for t in queue_tracks + self.library.tracks(
                [r["track_id"] for r in recent]):
            existing_norms.add(sources.normalize_title(
                t.get("title") or t.get("id", "")))

        ctx = self.library.fill_context()
        tracks: list[dict] = []

        # 1. station context: keep serving station tracks
        if ctx.get("type") == "station":
            station_id = ctx.get("id", "")
            station_norms = self.library.station_tracks(station_id)
            fresh = [tid for tid in station_norms if tid not in known_ids]
            if fresh:
                candidates = self.library.tracks(fresh[:8])
                tracks = self._filter_unique(candidates, existing_norms)[:3]
            if not tracks:
                try:
                    resolved = sources.station_tracks(self.cfg, station_id)
                    if resolved:
                        self.library.station_tracks_set(
                            station_id, [t["id"] for t in resolved])
                        candidates = [t for t in resolved
                                      if t["id"] not in known_ids]
                        tracks = self._filter_unique(
                            candidates, existing_norms)[:3]
                except Exception:  # noqa: BLE001
                    pass

        # 2. artist context: DIVERSIFIED — pull from other top artists
        #    and stations, not just the current artist on repeat
        if not tracks:
            tracks = self._diversified_fill(ctx, existing_norms, known_ids)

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

    def _filter_unique(self, candidates: list[dict],
                       existing_norms: set[str]) -> list[dict]:
        """Keep only candidates whose normalized title isn't a duplicate."""
        seen: set[str] = set()
        out = []
        for t in candidates:
            norm = sources.normalize_title(t.get("title") or t.get("id", ""))
            if sources.is_title_duplicate(norm, existing_norms):
                continue
            if norm in seen:
                continue
            seen.add(norm)
            out.append(t)
        return out

    def _diversified_fill(self, ctx: dict, existing_norms: set[str],
                          known_ids: set[str]) -> list[dict]:
        """The artist-context radio: genre-aware discovery, same pipeline
        as the search's 'similar songs' pane:
        1. co-listening: artists played near the current artist
        2. genre search: YouTube's '{artist} similar' (other artists)
        3. vibe-matching station
        4. top artists rotation (broad diversity)
        5. current artist (last resort, title-deduped)
        All filtered through title dedup; seed artist excluded from
        non-last-resort sources."""
        current_artist = (ctx.get("artist") or
                          (self._current_track or {}).get("artist") or "")

        def try_add(candidates: list[dict], source: str) -> list[dict]:
            out = []
            for t in candidates:
                norm = sources.normalize_title(t.get("title", ""))
                title_lower = (t.get("title", "") or "").lower()
                artist_lower = (t.get("artist", "") or "").lower()
                seed_lower = current_artist.lower()
                if (t["id"] not in known_ids
                        and artist_lower != seed_lower
                        # also reject compilations and covers whose TITLE
                        # mentions the seed artist ("Best Of", "Greatest
                        # Hits", live albums by the same artist)
                        and (not seed_lower or seed_lower not in title_lower)
                        and not sources.is_title_duplicate(norm, existing_norms)):
                    existing_norms.add(norm)
                    t["fill_source"] = source
                    out.append(t)
            return out

        # 1. co-listening: take ONE track from each of up to 2 different
        #    co-listened artists (variety, not artist-piles)
        collected: list[dict] = []
        co_artists = self.library.co_listening_artists(current_artist)
        for co in co_artists[:2]:
            if len(collected) >= 2:
                break
            try:
                found = sources.search(self.cfg, f"{co} songs", limit=4)
                tracks = try_add(found[:3], f"co-listen: {co}")
                if tracks:
                    collected.extend(tracks[:1])   # one per co-artist
            except Exception:  # noqa: BLE001
                continue

        # 2. genre search: one more track from a different vein
        if len(collected) < 3 and current_artist:
            try:
                found = sources.search(self.cfg,
                                       f"{current_artist} similar", limit=8)
                tracks = try_add(found, f"similar: {current_artist}")
                if tracks:
                    collected.extend(tracks[:1])   # one from genre-mates
            except Exception:  # noqa: BLE001
                pass

        # 3. vibe-matching station: one more from the station well
        if len(collected) < 3:
            try:
                cats = self.library.suggest_categories(current_artist)
                stations = [s for s in self.library.stations()
                            if s.get("category") in cats]
                if stations:
                    fill_count = int(self.library.get_meta("fill_count", "0"))
                    station = stations[fill_count % len(stations)]
                    resolved = sources.station_tracks(self.cfg, station["id"])
                    tracks = try_add(resolved[:6], station["title"])
                    if tracks:
                        collected.extend(tracks[:1])
                        # switch to station context for future fills
                        self.library.set_fill_context(
                            {"type": "station", "id": station["id"],
                             "title": station["title"]})
            except Exception:  # noqa: BLE001
                pass

        if collected:
            return collected

        # 4. top artists rotation (broad diversity)
        top = [a["artist"] for a in self.library.top_artists(limit=10)
               if a["artist"] and a["artist"] != current_artist]
        if top:
            fill_count = int(self.library.get_meta("fill_count", "0"))
            self.library.set_meta("fill_count", str(fill_count + 1))
            pick = top[fill_count % len(top)]
            try:
                found = sources.search(self.cfg, f"{pick} songs", limit=4)
                tracks = try_add(found[:2], f"top: {pick}")
                if tracks:
                    return tracks
            except Exception:  # noqa: BLE001
                pass

        # 5. last resort: current artist (title-deduped)
        if current_artist:
            try:
                found = sources.search(
                    self.cfg, f"{current_artist} songs", limit=6)
                return self._filter_unique(
                    [t for t in found if t["id"] not in known_ids],
                    existing_norms)[:2]
            except Exception:  # noqa: BLE001
                pass
        return []

    def stop(self) -> None:
        self.command("playlist_clear")
        self.command("stop")
