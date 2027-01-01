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
import os
import random
import socket
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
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
            except TimeoutError:
                # idle, not dead: mpv sends nothing while playback is
                # quiet, and with the player window closed there is no
                # poll traffic at all. The 10s recv timeout fires on
                # every quiet stretch — treating it as death made the
                # recovery close the VIDEO WINDOW ~10s after the
                # player closed (recovery defaults video off).
                continue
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
        print("[lyrigen] mpv died while playing — recovering the queue")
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
        if name == "loadfile":
            try:
                print(f"[lyrigen] loadfile: {str(args[0])[:70]} "
                      f"({args[1] if len(args) > 1 else 'replace'})")
            except Exception:  # noqa: BLE001 — never break playback
                pass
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
        # song-DNA prefetch: cache this track's radio chain so the next
        # fill has fresh song-to-song adjacency (garnish, never a crash).
        # Also warm the next two queue tracks, so pressing re-queue is
        # cache hits instead of a 30s chain fetch.
        threading.Thread(target=self._prefetch_dna, args=(track_id,),
                         daemon=True).start()
        for next_id in ids[pos + 1:pos + 3]:
            if next_id:
                tr = self.library.track(next_id) or {}
                threading.Thread(target=self._prefetch_dna,
                                 args=(next_id,),
                                 daemon=True).start()
        remaining = len(ids) - pos - 1
        if remaining < 2:
            self._auto_fill()

    # ---------------- public API ----------------

    def play_tracks(self, tracks: list[dict], append: bool = False,
                    artist_only: bool = False) -> None:
        """Play (replace) or append tracks: [{id, title, artist, ...}].
        artist_only pins the radio to the seed artist's own songs
        (strict artist radio) instead of DNA-mixed variety."""
        if not tracks:
            return
        if not append and self.video_on():
            # video mode: art-track uploads ('- Topic' channels, or
            # unknown channels from flat searches) become their
            # real-video upload of the same song — the queue should
            # hold the playable video, not a still image
            searches = 0
            swapped: list[dict] = []
            for t in tracks:
                if sources.is_real_video(t):
                    swapped.append(t)   # already a real video upload
                    continue
                cands = None
                if searches < 4:
                    try:
                        cands, did_search = self._real_video_for(t)
                        if did_search:
                            searches += 1
                    except Exception:  # noqa: BLE001 — garnish
                        cands = None
                if cands:
                    best = cands[0]
                    t = dict(t)
                    t["id"] = best["id"]
                    t["duration_s"] = (best.get("duration_s")
                                       or t.get("duration_s"))
                    t["thumbnail"] = (best.get("thumbnail")
                                      or t.get("thumbnail"))
                    t["channel"] = best.get("channel") or ""
                    t["fill_source"] = (t.get("fill_source") or "play") + "+mv"
                swapped.append(t)
            tracks = swapped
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
            ctx = {
                "type": "artist",
                "id": first["id"],
                "title": first.get("title", ""),
                "artist": first.get("artist", ""),
            }
            if artist_only:
                ctx["mode"] = "strict"
            self.library.set_fill_context(ctx)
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
        """Apply the video toggle to the current playback.

        - Real uploads (known non-Topic channel): a video-format load
          flips mpv's `vid` property — the window closes/reopens
          instantly, audio never hiccups. Audio-only loads reload the
          file at the current position with the video format.
        - Static-cover uploads ('- Topic' channel / unknown): the
          "video" YouTube has for them is a still image, so turning
          video ON swaps to a real-video upload of the SAME song when
          one exists (searched once, cached). No real upload exists ->
          the cover plays; that is genuinely all the source has."""
        try:
            if not self.ensure():
                return
            cur = self._current_track or {}
            channel = (cur.get("channel") or "").strip()
            swap_pending = False
            if on and cur.get("id") and not sources.is_real_video(cur):
                # static-cover / unmarked upload: candidate real-video
                # uploads replace it ASYNC — a synchronous loadfile here
                # races the in-flight load's yt-dlp resolution, which
                # can win and overwrite the swap. The thread waits for
                # the current load to settle, tries candidates in rank
                # order, and keeps the one that is ACTUALLY MOVING
                # FOOTAGE (frame-diff on the mpv window — titles lie).
                threading.Thread(target=self._swap_load_thread,
                                 args=(cur,), daemon=True).start()
                swap_pending = True
            has_video = any(
                t.get("type") == "video" and not t.get("albumart")
                for t in (self.command("get_property", "track-list") or []))
            if not has_video:
                if not on or swap_pending:
                    return   # audio now; the swap thread brings video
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

    def _grab_frame_diff(self) -> float | None:
        """Mean abs pixel diff between two grabs of the mpv window ~2.5s
        apart. Static cover ~ 0; real footage >> 3. None = unmeasurable
        (no display access, no window)."""
        try:
            clients = subprocess.run(["hyprctl", "clients", "-j"],
                                     capture_output=True, text=True,
                                     timeout=6).stdout
            geom = None
            for c in json.loads(clients):
                if (c.get("class") or "").lower() == "mpv":
                    at, sz = c["at"], c["size"]
                    geom = f"{at[0]},{at[1]} {sz[0]}x{sz[1]}"
                    break
            if not geom:
                return None

            def grab(path: str) -> bytes:
                subprocess.run(["grim", "-g", geom, path],
                               capture_output=True, timeout=10)
                return subprocess.run(
                    ["ffmpeg", "-loglevel", "error", "-i", path,
                     "-vf", "scale=32:18", "-f", "rawvideo",
                     "-pix_fmt", "gray", "-"],
                    capture_output=True, timeout=10).stdout

            f1 = grab("/tmp/opencode/lyrigen/vidchk-a.png")
            time.sleep(2.5)
            f2 = grab("/tmp/opencode/lyrigen/vidchk-b.png")
            if not f1 or not f2 or len(f1) != len(f2):
                return None
            return sum(abs(a - b) for a, b in zip(f1, f2)) / len(f1)
        except Exception:  # noqa: BLE001
            return None

    def _swap_load_thread(self, cur: dict) -> None:
        """Replace a static-cover track with its real-video upload.
        Candidates load in rank order; after each, the mpv window is
        frame-diffed — a STILL image means the candidate is another
        art upload, and the next candidate tries. All static -> the
        cover stays (honestly: that is all the source has)."""
        # a track that already PASSED pixel verification recently is
        # trusted (no re-grab churn on every track start)
        ok = self.library.get_meta(f"mvok:{cur.get('id')}")
        try:
            if ok and time.time() - float(ok.split("|")[-1]) < 60 * 60 * 24 * 30:
                return
        except ValueError:
            pass
        try:
            cands, _did = self._real_video_for(cur)  # may search; cached
        except Exception as exc:  # noqa: BLE001 — garnish
            print(f"[lyrigen] video swap: candidate search failed "
                  f"({str(exc)[:80]})")
            cands = []
        cands = cands[:3]
        if not cands:
            return   # no real upload exists — cover stays, honestly
        time.sleep(2.0)
        # WAIT for the in-flight load to settle: a loadfile issued while
        # mpv is still resolving another URL loses the race — the old
        # load's yt-dlp callback completes LAST and overwrites the swap.
        settled = False
        for _ in range(40):
            try:
                p = self.command("get_property_string", "path") or ""
                idle = self.command("get_property", "core-idle")
                if p and idle is False:
                    settled = True
                    break
            except PlayerError:
                pass
            time.sleep(1)
        if not settled:
            print("[lyrigen] video swap: playback never settled")
            return
        for cand in cands:
            tail = cand["id"]
            try:
                pos = self.command("get_property", "playback-time") or 0
                self.command("loadfile",
                             f"https://www.youtube.com/watch?v={tail}",
                             "replace", -1, {"start": str(int(pos))})
            except PlayerError as exc:
                print(f"[lyrigen] video swap load failed: {str(exc)[:80]}")
                continue
            # wait for the candidate to actually load
            landed = False
            for _ in range(12):
                time.sleep(1)
                try:
                    cur_path = self.command("get_property_string", "path") or ""
                except PlayerError:
                    cur_path = ""
                if tail in cur_path:
                    landed = True
                    break
            if not landed:
                continue
            time.sleep(3)   # let footage play before judging
            diff = self._grab_frame_diff()
            if diff is None:
                # cannot measure (no display) — accept and stop churning
                self.library.set_meta(
                    f"mvok:{cur.get('id')}", f"{int(time.time())}")
                return
            if diff > 3:
                self.library.set_meta(
                    f"mv:{cur.get('id')}", f"{tail}|{int(time.time())}")
                self.library.set_meta(
                    f"mvok:{cur.get('id')}", f"{int(time.time())}")
                print(f"[lyrigen] video swap landed: {tail} "
                      f"(frame diff {diff:.1f} = real footage)")
                return
            print(f"[lyrigen] video swap: candidate {tail} is STATIC "
                  f"(diff {diff:.2f}) — next")
        # every candidate is a still image — mark verified-static so
        # track starts stop re-checking for 30 days
        self.library.set_meta(f"mvok:{cur.get('id')}", f"{int(time.time())}")
        print("[lyrigen] video swap: all candidates static — cover stays")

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
        recent = self.library.recent_play_ids(150)
        known_ids = set(self.library.queue())
        known_ids.update(recent)
        existing_norms: set[str] = set()
        for t in queue_tracks + self.library.tracks(list(recent)):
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
        """The artist-context radio, song-DNA first.

        1. song DNA: YouTube's radio chain per track (Google's own
           song-to-song adjacency, cached in track_links), seeded by
           the current track plus one recent track for depth
        2. garnish: the artist wells (co-listening, genre search) when
           the DNA chain has nothing new to give
        3. wildcard: one track from a DIFFERENT category station
        Everything goes through quota_pick: per-artist cap, compilation
        and tribute filtering, no-repeat (known_ids carries recent
        plays)."""
        seed = self._current_track or {}
        seed_artist = seed.get("artist") or ctx.get("artist") or ""
        n = 3   # tracks per fill — matches the queue's appetite
        return self._radio_pool(
            self._dna_seeds(), ctx, existing_norms, known_ids, n,
            seed_artists=(seed_artist,))

    def radio_batch(self, seed_ids: list[str], seed_artists: list[str],
                    n: int = 12) -> list[dict]:
        """A fresh radio batch for queue regeneration: song DNA from the
        given seeds, artist wells and a wildcard as garnish,
        quota-picked. Tracks are upserted into the library."""
        queue_tracks = self.library.queue_tracks()
        recent = self.library.recent_play_ids(150)
        known = set(self.library.queue()) | set(recent)
        recent_tracks = self.library.tracks(list(recent))
        norms = {sources.normalize_title(t.get("title") or "")
                 for t in queue_tracks + recent_tracks}
        ctx = {"artist": seed_artists[0] if seed_artists else ""}
        picked = self._radio_pool(seed_ids[:2], ctx, norms, known, n,
                                  seed_artists=tuple(seed_artists[:3]))
        for t in picked:
            self.library.upsert_track(t)
        return picked

    def _radio_pool(self, seeds: list[str], ctx: dict,
                    existing_norms: set[str], known_ids: set[str],
                    n: int,
                    seed_artists: tuple[str, ...] = ()) -> list[dict]:
        """Assemble a quota-picked radio batch. One GLOBAL quota pass
        over an interleaved pool — per-source picking let a duo-named
        artist slip past the cap and re-collapse the radio. Wells are
        lazy: a rich DNA pool skips their network calls entirely."""
        t0 = time.monotonic()
        # strict artist radio (the popup's "songs by this artist"):
        # ONLY the seed artist's own songs — no DNA, no co-listen, no
        # wildcard. Falls back to the DNA pool when the well runs dry
        # (variety beats silence).
        seed_group = sources.artist_group(
            seed_artists[0] if seed_artists else (ctx.get("artist") or ""))
        if ctx.get("mode") == "strict" and seed_group:
            strict = self._strict_artist_candidates(seed_group)
            queue_counts = self._queue_artist_counts()
            picked = sources.quota_pick(
                strict, n, known_ids, existing_norms,
                max_per_artist=99, ignore_artist_cap=True,
                queue_artist_counts=queue_counts)
            for t in picked:
                t.setdefault("fill_source", f"strict: {seed_group[:20]}")
            if picked:
                return picked
            print("[lyrigen] strict artist pool ran dry — DNA fallback")
        # cached chains first: seeds whose chains were already prefetched
        # (played tracks) serve the press from cache; fresh tracks would
        # each cost a chain fetch on the button path
        cached = [sid for sid in seeds if self.library.links_for(sid)]
        order = cached + [sid for sid in seeds if sid not in cached]
        gen1 = self._dna_candidates(order[:2])
        t1 = time.monotonic()
        # gen-2 DNA: chains of the top linked tracks, fetched in one
        # parallel batch — walking the recommendation graph outward
        # beats more artist-adjacent wells when the near pool is
        # exhausted by the no-repeat window
        gen2 = self._dna_candidates(
            [c["id"] for c in gen1[:4] if c.get("id")])
        t2 = time.monotonic()
        pools: list[list[dict]] = [gen1, gen2]
        # video mode prefers REAL uploads: '- Topic' channels are
        # auto-generated audio uploads whose "video" is a static album
        # cover — same audio, worse screen. Stable sort keeps each
        # pool's rank order within its class.
        if self.video_on():
            pools = [sorted(p, key=lambda t: (t.get("channel") or "")
                            .strip().endswith("- Topic")) for p in pools]
        enough = n * 3
        t3 = time.monotonic()
        thunks = self._well_thunks(ctx, known_ids, seed_artists)
        t4 = time.monotonic()
        ran = 0
        for fn in thunks:
            if sum(len(p) for p in pools) >= enough:
                break
            try:
                tf = time.monotonic()
                lst = fn()
                ran += 1
                print(f"[lyrigen]   well {ran}: {len(lst)} cands "
                      f"in {time.monotonic()-tf:.1f}s")
            except Exception as exc:  # noqa: BLE001 — garnish
                print(f"[lyrigen]   well {ran+1} FAILED: {str(exc)[:80]}")
                continue
            if lst:
                pools.append(lst)
        t5 = time.monotonic()
        if sum(len(p) for p in pools) < enough:
            wc = self._wildcard_pick(
                seed_artists[0] if seed_artists else (ctx.get("artist") or ""),
                existing_norms, known_ids)
            if wc:
                pools.append([wc])

        # interleave pools so each source keeps a slot in the walk order
        interleaved: list[dict] = []
        i = 0
        while len(interleaved) < enough:
            added = False
            for p in pools:
                if i < len(p):
                    interleaved.append(p[i])
                    added = True
            if not added:
                break
            i += 1
        picked = sources.quota_pick(
            interleaved, n, known_ids, existing_norms,
            max_per_artist=2, compilation_seeds=seed_artists,
            queue_artist_counts=self._queue_artist_counts())
        picked = self._swap_real_videos(picked)
        print(f"[lyrigen] radio pool: dna {t1-t0:.1f}s / walk {t2-t1:.1f}s / "
              f"thunk-build {t4-t3:.1f}s / wells {t5-t4:.1f}s ({ran} ran) / "
              f"quota {time.monotonic()-t5:.1f}s | pools "
              f"{[len(p) for p in pools]} | picked {len(picked)}")
        for t in picked:
            t.setdefault("fill_source", "dna")
        return picked

    def _queue_artist_counts(self) -> dict:
        """Artist-group counts for what's currently QUEUED — the cap is
        queue-aware so a seed artist can't re-residency the radio one
        batch at a time."""
        counts: dict[str, int] = {}
        for t in self.library.queue_tracks():
            g = sources.artist_group(t.get("artist") or "")
            if g:
                counts[g] = counts.get(g, 0) + 1
        return counts

    def _strict_artist_candidates(self, seed_group: str) -> list[dict]:
        """The seed artist's own songs, via two searches; candidates
        whose artist group differs are dropped (YouTube fuzzy-searches,
        so an '{artist} songs' query can return other artists — those
        stay out of a strict radio). Bare-title results are dropped
        too: inventing artists mislabels the queue."""
        out: list[dict] = []
        seen: set[str] = set()
        for query in (f"{seed_group} songs", f"{seed_group} hits"):
            try:
                found = sources.search(self.cfg, query, limit=12)
            except Exception:  # noqa: BLE001 — garnish
                continue
            for t in found:
                if t.get("id") in seen:
                    continue
                if sources.artist_group(t.get("artist") or "") != seed_group:
                    continue
                seen.add(t["id"])
                out.append(t)
        return out

    def _dna_seeds(self) -> list[str]:
        """DNA seeds: the current track, then one distinct recent track
        (a different song's chain = a different neighborhood)."""
        seeds: list[str] = []
        cur = (self._current_track or {}).get("id")
        if cur:
            seeds.append(cur)
        for tid in self.library.recent_play_ids(4):
            if tid not in seeds:
                seeds.append(tid)
            if len(seeds) >= 2:
                break
        return seeds

    def _dna_candidates(self, seed_ids: list[str]) -> list[dict]:
        """Cached radio chains for the seeds; fetched here only if the
        track-start prefetch lost the race or never ran. Titles carry no
        invented artists — mix titles are often bare song names and
        guessing mislabels the queue."""
        missing = [sid for sid in seed_ids if not self.library.links_for(sid)]
        if missing:
            # parallel: a cold cache must not cost one chain-fetch each
            with ThreadPoolExecutor(max_workers=4) as ex:
                for f in [ex.submit(self._fetch_chain, sid) for sid in missing]:
                    f.result()
        out: list[dict] = []
        for sid in seed_ids:
            for t in self.library.links_for(sid):
                if t.get("title"):
                    out.append(t)
        return out

    def _fetch_chain(self, seed_id: str) -> None:
        """Fetch and cache one radio chain (exceptions swallowed — DNA
        is garnish, never a crash)."""
        try:
            chain = sources.mix_tracks(self.cfg, seed_id)
            for t in chain:
                self.library.upsert_track(t)  # titles for the join
            self.library.links_replace(
                seed_id, [(t["id"], t["rank"]) for t in chain])
        except Exception:  # noqa: BLE001
            pass

    def _prefetch_dna(self, track_id: str) -> None:
        try:
            if not self.library.links_for(track_id):
                chain = sources.mix_tracks(self.cfg, track_id)
                for t in chain:
                    self.library.upsert_track(t)   # titles for the join
                self.library.links_replace(
                    track_id, [(t["id"], t["rank"]) for t in chain])
        except Exception:  # noqa: BLE001 — DNA is garnish, never a crash
            pass

    def _real_video_for(self, track: dict) -> tuple[list[dict], bool]:
        """Ranked real-video upload candidates for a static-cover track.
        Cached in the meta table ('mv:<id>' -> 'id1,id2|<ts>' or
        '0|<ts>' for none) — the search runs once per track (30-day
        TTL). Returns (ranked_candidates, did_search). The CALLER tries
        them in order and keeps the one that is actually moving
        footage — titles lie, pixels don't."""
        tid = track.get("id") or ""
        if not tid:
            return [], False
        cached = self.library.get_meta(f"mv:{tid}")
        if cached:
            try:
                id_list, ts = cached.split("|", 1)
                fresh = time.time() - float(ts) < 60 * 60 * 24 * 30
            except ValueError:
                fresh = False
            if fresh:
                ids = [i for i in id_list.split(",") if i and i != "0"]
                tracks = [self.library.track(i) for i in ids]
                out = [t for t in tracks if t]
                return out, False
        cands = sources.find_real_video(
            self.cfg, track.get("artist") or "", track.get("title") or "",
            track.get("duration_s") or 0, exclude_id=tid)
        if cands:
            for t in cands:
                self.library.upsert_track(t)   # titles for the join
            self.library.set_meta(
                f"mv:{tid}",
                ",".join(t["id"] for t in cands) + f"|{int(time.time())}")
            return cands, True
        self.library.set_meta(f"mv:{tid}", f"0|{int(time.time())}")
        return [], True

    def _swap_real_videos(self, picked: list[dict]) -> list[dict]:
        """Video mode: give picked tracks whose channel is a static-cover
        upload ('- Topic' or unknown) their real-video upload instead.
        Bounded: at most 4 uncached searches per batch; cached verdicts
        are instant and unlimited."""
        if not self.video_on():
            return picked
        searches = 0
        swapped: list[dict] = []
        for t in picked:
            if sources.is_real_video(t):
                swapped.append(t)   # already a real video upload
                continue
            try:
                cands, did = self._real_video_for(t)
            except Exception:  # noqa: BLE001 — garnish
                cands, did = [], False
            if did:
                searches += 1
            if cands:
                t = dict(t)
                t["id"] = cands[0]["id"]
                t["duration_s"] = cands[0].get("duration_s") or t.get("duration_s")
                t["thumbnail"] = cands[0].get("thumbnail") or t.get("thumbnail")
                t["fill_source"] = (t.get("fill_source") or "dna") + "+mv"
            swapped.append(t)
        return swapped

    def _wildcard_pick(self, seed_artist: str,
                       existing_norms: set[str],
                       known_ids: set[str]) -> dict | None:
        """One track from OUTSIDE the current cluster: a random station
        whose category isn't the seed artist's. This is the slot that
        keeps a Billy Joel evening from becoming a Billy Joel week."""
        try:
            cats = set(self.library.suggest_categories(seed_artist)) \
                if seed_artist else set()
            stations = [s for s in self.library.stations()
                        if s.get("category") and s["category"] not in cats]
            if not stations:
                return None
            station = random.choice(stations[:24])
            cached = self.library.station_tracks(station["id"])
            tracks = self.library.tracks(cached) if cached else []
            if not tracks:
                tracks = sources.station_tracks(self.cfg, station["id"])[:10]
                if not tracks:
                    return None
                self.library.station_tracks_set(
                    station["id"], [t["id"] for t in tracks])
            picked = sources.quota_pick(tracks, 1, known_ids, existing_norms,
                                        max_per_artist=1)
            if picked:
                picked[0]["fill_source"] = \
                    f"wildcard: {station.get('title', '')[:24]}"
            return picked[0] if picked else None
        except Exception:  # noqa: BLE001 — garnish, never a crash
            return None

    def _well_thunks(self, ctx: dict, known_ids: set[str],
                     seed_artists: tuple[str, ...]) -> list:
        """Lazily-evaluated artist wells: each thunk fetches its raw
        candidates when the pool needs them (network calls: skipped
        entirely when the DNA pool is already rich). Filtering is
        minimal here; the global quota pass in _radio_pool decides."""
        current_artist = (ctx.get("artist") or
                          (self._current_track or {}).get("artist") or "")
        seed_lowers = {s.lower() for s in seed_artists if s}

        def fetch(query: str, limit: int) -> list[dict]:
            found = sources.search(self.cfg, query, limit=limit)
            out = []
            for t in found:
                if sources.is_compilation(t.get("title", ""),
                                          t.get("duration_s") or 0):
                    continue
                if sources.is_not_music(t.get("title", "")):
                    continue
                if (t.get("artist") or "").lower() in seed_lowers:
                    continue
                out.append(t)
            return out

        thunks: list = []

        # 1. co-listening: one candidate batch per co-listened artist
        for co in self.library.co_listening_artists(current_artist)[:2]:
            thunks.append(lambda co=co: fetch(f"{co} songs", 4))

        # 2. genre search: a different vein
        if current_artist:
            thunks.append(lambda: fetch(f"{current_artist} similar", 8))

        # 3. vibe-matching station (rotates by fill_count)
        def vibe_station() -> list[dict]:
            cats = self.library.suggest_categories(current_artist)
            stations = [s for s in self.library.stations()
                        if s.get("category") in cats]
            if not stations:
                return []
            fill_count = int(self.library.get_meta("fill_count", "0"))
            station = stations[fill_count % len(stations)]
            self.library.set_meta("fill_count", str(fill_count + 1))
            self.library.set_fill_context(
                {"type": "station", "id": station["id"],
                 "title": station["title"]})
            cached = self.library.station_tracks(station["id"])
            tracks = self.library.tracks(cached) if cached else []
            return tracks or sources.station_tracks(
                self.cfg, station["id"])[:10]

        thunks.append(vibe_station)

        # 4. top artists rotation (broad diversity)
        def top_rotation() -> list[dict]:
            top = [a["artist"] for a in self.library.top_artists(limit=10)
                   if a["artist"] and a["artist"] != current_artist]
            if not top:
                return []
            fill_count = int(self.library.get_meta("fill_count", "0"))
            pick = top[fill_count % len(top)]
            return fetch(f"{pick} songs", 4)

        thunks.append(top_rotation)
        return thunks

    def stop(self) -> None:
        self.command("playlist_clear")
        self.command("stop")
