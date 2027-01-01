"""Local HTTP daemon: the plugin's backend and the player's brain.

Playback & library (all JSON):
  GET  /api/queue                      -> {current, context, tracks}
  POST /api/queue {track_id|track_ids, play_now?}
  POST /api/queue/station {station_id} -> start a station session
  PATCH /api/queue {op: move|remove, position, new_position}
  DELETE /api/queue                    -> clear
  GET  /api/player                     -> {current, playing, video, queue_count}
  POST /api/video {on}                 -> video toggle (next tracks)
  GET  /api/stations[?category=]       -> station catalog (+categories)
  POST /api/stations {id|url, title?}  -> manual station add
  POST /api/stations/refresh           -> re-harvest the catalog (merges)
  POST /api/stations/play {id}         -> resolve + play a station
  GET  /api/playlists | POST {name}
  GET  /api/playlists/<id>             -> {playlist, tracks}
  PATCH /api/playlists/<id> {name?} | DELETE
  POST /api/playlists/<id>/tracks {track_ids|track_id}
  DELETE /api/playlists/<id>/tracks?position=
  GET  /api/library?q=&favorites=     -> your tracks
  GET  /api/track/<id>                 -> track + bake status
  POST /api/track/<id>/favorite {value}
  GET  /api/stream/<id>                -> ranged audio proxy (phone app)
  POST /api/queue/add {track_ids}      -> append to queue, no playback

Lyrics & search (unchanged behavior):
  GET  /api/lyrics?artist=&title=&album=   -> {status, lrc} | 404
  POST /api/queue-lyrics {artist, title, album, fileUrl, transcriptText} -> bake
  POST /api/transcribe {fileUrl, ...}  -> Karadeo-shaped sync transcription
  GET  /api/search?q= | /api/duration?url= | /api/status | /api/health
  POST /api/play {url|query}           -> play through the library/player
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lyrigen.baker import Baker, BakeJob, _parse_duration
from lyrigen.cache import cache_key
from lyrigen.config import Config
from lyrigen.lrc import plain_text_from_lrc
from lyrigen.library import Library
from lyrigen.player import MpvPlayer
from lyrigen import sources

MAX_BODY = 2 * 1024 * 1024


class LyrigenHandler(BaseHTTPRequestHandler):
    server_version = "lyrigen/0.2"
    protocol_version = "HTTP/1.1"   # keep-alive: the phone polls + streams

    # injected by serve():
    baker: Baker
    cfg: Config
    library: Library
    player: MpvPlayer
    audio_dir: Path

    # per-track download coordination, shared across request threads
    audio_locks: dict = {}      # video id -> Event (download in flight)
    audio_locks_guard = threading.Lock()
    audio_fail: dict = {}       # video id -> failure wall time (throttle)
    AUDIO_CAP_BYTES = 2 * 1024 ** 3   # audio cache size cap (LRU evict)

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

    def _error(self, exc: Exception, what: str) -> None:
        self._send_json(500, {"error": f"{what}: {str(exc)[:200]}"})

    # ---- routes ----

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]  # ["api", ...]
        try:
            self._route_get(parsed, parts)
        except Exception as exc:  # noqa: BLE001 — report, keep serving
            self._error(exc, "GET " + parsed.path)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        try:
            data = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"bad request: {exc}"})
            return
        try:
            self._route_post(parsed, parts, data)
        except Exception as exc:  # noqa: BLE001
            self._error(exc, "POST " + parsed.path)

    def do_PATCH(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        try:
            data = self._read_json()
            self._route_patch(parsed, parts, data)
        except Exception as exc:  # noqa: BLE001
            self._error(exc, "PATCH " + parsed.path)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        q = urllib.parse.parse_qs(parsed.query)
        try:
            self._route_delete(parsed, parts, q)
        except Exception as exc:  # noqa: BLE001
            self._error(exc, "DELETE " + parsed.path)

    # ---------------- GET ----------------

    def _route_get(self, parsed, parts) -> None:
        route = "/".join(parts[1:]) if parts and parts[0] == "api" else ""
        q = urllib.parse.parse_qs(parsed.query)
        arg = lambda name: (q.get(name) or [""])[0]

        if route == "health":
            from lyrigen import __version__
            self._send_json(200, {"ok": True, "version": __version__})
        elif route == "image":
            # Bounded image proxy for the plugin's artwork: destination
            # allowlist, response cap, hard timeout — none of which Qt's
            # Image or QML XHR can enforce on their own.
            url = arg("url")
            data, ctype = self.baker.fetch_image(url)
            if data is None:
                self._send_json(404, {"error": "image not allowed or unavailable"})
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(data)
        elif route == "status":
            snap = self.baker.snapshot()
            snap["stations"] = self.library.station_count()
            snap["queue"] = len(self.library.queue())
            self._send_json(200, snap)
        elif route == "search":
            query = arg("q").strip()
            if not query:
                self._send_json(400, {"error": "q required"})
                return
            page = max(0, int(arg("page") or "0"))
            per_page = 15
            # fetch one extra result so we can detect if there's more
            # beyond this page (len > (page+1)*per_page means has_more)
            total_needed = (page + 1) * per_page + 1
            results = sources.search(self.cfg, query, limit=total_needed)
            start = page * per_page
            page_results = results[start:start + per_page]
            for r in page_results:   # library context for the UI
                t = self.library.track(r["id"])
                r["in_library"] = bool(t)
                r["favorite"] = bool(t and t["favorite"])
            self._send_json(200, {"results": page_results, "page": page,
                                  "has_more": len(results) > start + per_page})
        elif route == "duration":
            url = arg("url")
            if not url.startswith(("http://", "https://")):
                self._send_json(400, {"error": "url required"})
                return
            dur = self.baker.media_duration(url)
            if dur is None or dur <= 0:
                self._send_json(404, {"error": "no duration"})
            else:
                self._send_json(200, {"duration": dur})
        elif route == "lyrics":
            key = cache_key(arg("artist"), arg("title"), arg("album"))
            state = self.baker.status(key)
            if state == "ready":
                self._send_json(200, {"status": "ready",
                                      "lrc": self.baker.cache.get(key)})
            elif state == "pending":
                self._send_json(200, {"status": "pending"})
            else:
                self._send_json(404, {"status": "unknown"})
        # ---- player ----
        elif route == "queue":
            tracks = self.library.queue_tracks()
            current = self.player.current()
            # Backfill missing thumbnails in a background thread —
            # the queue returns immediately, thumbnails appear on the
            # next poll (2s) after yt-dlp resolves them
            missing = [t for t in tracks if not t.get("thumbnail")]
            if missing:
                threading.Thread(
                    target=self._backfill_thumbnails,
                    args=(missing,), daemon=True
                ).start()
            self._send_json(200, {
                "current": current,
                "context": self.library.fill_context(),
                "tracks": tracks,
            })
        elif route == "player":
            current = self.player.current()
            playing = False
            try:
                if self.player.ensure():
                    playing = not self.player.command(
                        "get_property", "idle-active")
            except Exception:  # noqa: BLE001
                pass
            self._send_json(200, {
                "current": current,
                "playing": playing,
                "video": self.player.video_on(),
                "volume": self.player.volume(),
                "queue_count": len(self.library.queue()),
            })
        elif route.startswith("stations/") and route.endswith("/tracks"):
            # phone app: station tracks WITHOUT starting playback
            sid = parts[-2]
            station = next((s for s in self.library.stations()
                            if s["id"] == sid), None)
            if station is None:
                self._send_json(404, {"error": "no such station"})
                return
            try:
                tracks = sources.station_tracks(self.cfg, sid)
            except Exception as exc:  # noqa: BLE001
                self._error(exc, "station resolve")
                return
            for t in tracks:
                self.library.upsert_track(t)
            self.library.station_tracks_set(sid, [t["id"] for t in tracks])
            self._send_json(200, {"station": station, "tracks": tracks})
        elif route == "stations":
            category = arg("category")
            stations = self.library.stations(category) if category \
                else self.library.stations()
            self._send_json(200, {
                "categories": self.library.station_categories(),
                "stations": stations,
            })
        elif route == "playlists":
            self._send_json(200, {"playlists": self.library.playlists()})
        elif route.startswith("playlists/"):
            pid = self._playlist_id(parts)
            pl = self._playlist(pid)
            if pl is None:
                self._send_json(404, {"error": "no such playlist"})
                return
            self._send_json(200, {"playlist": pl,
                                  "tracks": self.library.playlist_tracks(pid)})
        elif route == "library":
            self._send_json(200, {"tracks": self.library.library(
                q=arg("q"),
                favorites=arg("favorites") in ("1", "true"),
            )})
        elif route.startswith("stream/"):
            self._handle_stream(parts[-1])
        elif route.startswith("track/"):
            tid = parts[-1]
            track = self.library.track(tid)
            if not track:
                self._send_json(404, {"error": "unknown track"})
                return
            track["bake"] = self.library.bake_for(tid)
            self._send_json(200, {"track": track})
        else:
            self._send_json(404, {"error": "not found"})

    # ---------------- POST ----------------

    def _backfill_thumbnails(self, tracks: list[dict]) -> None:
        """Resolve missing thumbnails for queue tracks (batch yt-dlp call,
        background thread — the queue UI's 2s poll picks them up)."""
        ids = [t["id"] for t in tracks[:20]]   # batch cap: 20 per call
        if not ids:
            return
        try:
            resolved = sources.resolve(self.cfg, ids)
            for t in resolved:
                if t.get("thumbnail"):
                    self.library.upsert_track(t)
        except Exception as exc:  # noqa: BLE001 — best-effort
            print(f"[lyrigen] thumbnail backfill failed: {exc}")

    def _route_post(self, parsed, parts, data: dict) -> None:
        route = "/".join(parts[1:]) if parts and parts[0] == "api" else ""

        if route == "queue":
            self._post_queue(data)
        elif route == "queue/add":
            self._handle_queue_add(data)
        elif route == "queue/regenerate":
            self._handle_requeue(data)
        elif route == "queue/station" or route == "stations/play":
            self._post_station_play(data)
        elif route == "queue-lyrics":
            self._handle_queue(data)   # legacy: the panel's bake queue
        elif route == "stations":
            self._post_station_add(data)
        elif route == "stations/refresh":
            stations = sources.harvest_stations(self.cfg)
            result = self.library.stations_merge(stations)
            self._send_json(200, result)
        elif route == "playlists":
            name = str(data.get("name") or "").strip()
            if not name:
                self._send_json(400, {"error": "name required"})
                return
            pl = self.library.playlist_create(name)
            if pl is None:
                self._send_json(409, {"error": "playlist exists"})
                return
            self._send_json(200, {"playlist": pl})
        elif route.startswith("playlists/") and parts[-1] == "tracks":
            pid = self._playlist_id(parts)
            ids = self._track_ids_from(data)
            if not ids:
                self._send_json(400, {"error": "track_id(s) required"})
                return
            self.library.playlist_add(pid, ids)
            self._send_json(200, {"ok": True})
        elif route.startswith("track/") and parts[-1] == "favorite":
            tid = parts[-2]
            value = bool(data.get("value", True))
            self.library.set_favorite(tid, value)
            self._send_json(200, {"ok": True, "favorite": value})
        elif route == "video":
            self.player.set_video(bool(data.get("on", True)))
            self._send_json(200, {"ok": True,
                                  "video": self.player.video_on()})
        elif route == "volume":
            level = self.player.set_volume(float(data.get("level", 50)))
            self._send_json(200, {"ok": level >= 0, "volume": level})
        elif route == "play":
            self._handle_play(data)
        elif route == "similar":
            self._handle_similar(data)
        elif route == "transcribe":
            self._handle_transcribe(data)
        else:
            self._send_json(404, {"error": "not found"})

    def _post_queue(self, data: dict) -> None:
        tracks = self._tracks_from(data)
        if not tracks:
            self._send_json(400, {"error": "track_id(s) required"})
            return
        # resolve ONLY bare ids with no metadata AND not in the library —
        # the UI passes full track objects, so queueing is instant
        unknown = [t["id"] for t in tracks
                   if not t.get("title") and not self.library.track(t["id"])]
        if unknown:
            try:
                for t in sources.resolve(self.cfg, unknown):
                    self.library.upsert_track(t)
            except Exception as exc:  # noqa: BLE001 — queue anyway
                print(f"[lyrigen] resolve failed for queue: {exc}")
        # prefer full library rows (resolved metadata), fall back to
        # whatever the caller passed
        by_id = {t["id"]: t for t in self.library.tracks(
            [t["id"] for t in tracks])}
        full = [by_id.get(t["id"], t) for t in tracks]
        play_now = bool(data.get("play_now", False))
        self.player.play_tracks(full, append=not play_now)
        self._send_json(200, {"ok": True, "queued": len(tracks),
                              "play_now": play_now})

    def _tracks_from(self, data: dict) -> list[dict]:
        """Accepts {track: {...}} | {track_ids: [...]} | {track_id} —
        objects carry their own metadata (instant), bare ids resolve."""
        if isinstance(data.get("track"), dict) and data["track"].get("id"):
            return [data["track"]]
        if isinstance(data.get("tracks"), list):
            out = []
            for t in data["tracks"]:
                if isinstance(t, dict) and t.get("id"):
                    out.append(t)
                elif str(t).strip():
                    out.append({"id": str(t)})
            return out
        if isinstance(data.get("track_ids"), list):
            return [{"id": str(t)} for t in data["track_ids"] if str(t).strip()]
        if data.get("track_id"):
            return [{"id": str(data["track_id"])}]
        return []

    def _post_station_play(self, data: dict) -> None:
        station_id = str(data.get("station_id") or data.get("id") or "").strip()
        if not station_id:
            self._send_json(400, {"error": "station_id required"})
            return
        station = next((s for s in self.library.stations()
                        if s["id"] == station_id), None)
        if station is None:
            self._send_json(404, {"error": "unknown station"})
            return
        try:
            tracks = sources.station_tracks(self.cfg, station_id)
        except Exception as exc:  # noqa: BLE001
            self._error(exc, "station resolve")
            return
        if not tracks:
            self._send_json(404, {"error": "station resolved empty"})
            return
        for t in tracks:
            self.library.upsert_track(t)
        self.library.station_tracks_set(station_id, [t["id"] for t in tracks])
        self.player.play_station(station, tracks)
        self._send_json(200, {"ok": True, "queued": len(tracks),
                              "station": station["title"]})

    def _post_station_add(self, data: dict) -> None:
        ident = str(data.get("id") or data.get("url") or "").strip()
        m = re.search(r"list=([A-Za-z0-9_-]+)", ident)
        station_id = m.group(1) if m else ident
        if not station_id:
            self._send_json(400, {"error": "id or url required"})
            return
        title = str(data.get("title") or "").strip()
        if not title:
            # resolve the playlist's own title via metadata
            try:
                proc = subprocess.run(
                    [self.cfg.yt_dlp, "--flat-playlist", "--skip-download",
                     "--playlist-items", "0", "--no-warnings", "-q",
                     "--print", "%(playlist_title)s",
                     f"https://www.youtube.com/playlist?list={station_id}"],
                    capture_output=True, text=True, timeout=90,
                )
                title = proc.stdout.strip() or station_id
            except Exception:  # noqa: BLE001
                title = station_id
        self.library.station_add({"id": station_id, "title": title})
        self._send_json(200, {"ok": True, "id": station_id, "title": title})

    # ---------------- PATCH / DELETE ----------------

    def _route_patch(self, parsed, parts, data: dict) -> None:
        route = "/".join(parts[1:]) if parts and parts[0] == "api" else ""
        if route == "queue":
            op = str(data.get("op") or "")
            position = data.get("position")
            if not isinstance(position, int):
                self._send_json(400, {"error": "position required"})
                return
            if op == "remove":
                self.player.queue_remove(position)
            elif op == "move":
                new_position = data.get("new_position")
                if not isinstance(new_position, int):
                    self._send_json(400, {"error": "new_position required"})
                    return
                self.player.queue_move(position, new_position)
            elif op == "jump":
                self.player.jump_to(position)
            else:
                self._send_json(400, {"error": "op must be move|remove"})
                return
            self._send_json(200, {"ok": True})
        elif route.startswith("playlists/"):
            pid = self._playlist_id(parts)
            name = data.get("name")
            if name:
                ok = self.library.playlist_rename(pid, str(name))
                self._send_json(200 if ok else 409, {"ok": ok})
            else:
                self._send_json(400, {"error": "name required"})
        else:
            self._send_json(404, {"error": "not found"})

    def _route_delete(self, parsed, parts, q) -> None:
        route = "/".join(parts[1:]) if parts and parts[0] == "api" else ""
        if route == "queue":
            self.player.queue_clear()
            self._send_json(200, {"ok": True})
        elif route.startswith("playlists/") and parts[-1] == "tracks":
            pid = self._playlist_id(parts)
            pos = (q.get("position") or ["-1"])[0]
            try:
                position = int(pos)
            except ValueError:
                position = -1
            if position < 0:
                self._send_json(400, {"error": "position required"})
                return
            self.library.playlist_remove(pid, position)
            self._send_json(200, {"ok": True})
        elif route.startswith("playlists/"):
            pid = self._playlist_id(parts)
            self.library.playlist_delete(pid)
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    # ---------------- helpers ----------------

    def _playlist_id(self, parts) -> int:
        # parts = api, playlists, <id> [, tracks]
        try:
            return int(parts[2])
        except (IndexError, ValueError):
            return -1

    def _playlist(self, pid: int) -> dict | None:
        for pl in self.library.playlists():
            if pl["id"] == pid:
                return pl
        return None

    def _track_ids_from(self, data: dict) -> list[str]:
        if isinstance(data.get("track_ids"), list):
            return [str(t) for t in data["track_ids"] if str(t).strip()]
        if data.get("track_id"):
            return [str(data["track_id"])]
        return []

    # ---------------- playback ----------------

    def _handle_requeue(self, data: dict) -> None:
        """POST /api/queue/regenerate — replace the queue with fresh music
        based on the current queue's artists (or play history if empty).

        Mixes: more by the current artists (different songs), co-listened
        artists, genre-mates, and station tracks. Shuffled, 12 tracks."""
        import random

        # 1. seed artists: current queue's artists, or top-played if empty
        tracks = self.library.queue_tracks()
        if tracks:
            artists = list(dict.fromkeys(
                t.get("artist", "") for t in tracks if t.get("artist")))
        else:
            artists = [a["artist"] for a in self.library.top_artists(limit=4)
                       if a["artist"]]

        if not artists:
            self._send_json(400, {"error": "nothing to seed from"})
            return

        seed_artist = artists[0]

        # 2. collect fresh tracks from multiple sources
        collected: list[dict] = []
        seen_norms: set[str] = set()
        # seed artist names (lowercased) for the cover filter below
        seed_lowers = {a.lower() for a in artists[:3] if a}

        def try_add(candidates: list[dict]) -> None:
            for t in candidates:
                title_lower = (t.get("title") or "").lower()
                artist_lower = (t.get("artist") or "").lower()
                norm = sources.normalize_title(t.get("title", ""))
                if sources.is_compilation(t.get("title", ""),
                                          t.get("duration_s", 0)):
                    continue   # 'Greatest Hits (Full Album)' = 88 min
                # covers / tributes / documentaries ABOUT a seed artist,
                # not by them ("Shoegaze Band Covers Fleetwood Mac...")
                if any(s in title_lower and s != artist_lower
                       for s in seed_lowers):
                    continue
                if not sources.is_title_duplicate(norm, seen_norms):
                    seen_norms.add(norm)
                    collected.append(t)

        # more by the current artists (fresh songs, not in the old queue)
        old_ids = {t["id"] for t in tracks}
        for artist in artists[:3]:
            try:
                found = sources.search(self.cfg, f"{artist} songs", limit=6)
                for t in found:
                    # videos titled without the artist — we know it, we
                    # searched for "{artist} songs"
                    if not t.get("artist"):
                        t["artist"] = artist
                try_add([t for t in found if t["id"] not in old_ids][:2])
            except Exception:  # noqa: BLE001
                pass

        # co-listened artists (people who like X also listen to Y)
        for co in self.library.co_listening_artists(seed_artist)[:2]:
            if len(collected) >= 8:
                break
            try:
                found = sources.search(self.cfg, f"{co} songs", limit=4)
                for t in found:
                    if not t.get("artist"):
                        t["artist"] = co
                try_add(found[:2])
            except Exception:  # noqa: BLE001
                pass

        # genre-mates
        if len(collected) < 8:
            try:
                found = sources.search(self.cfg, f"{seed_artist} similar", limit=6)
                try_add(found)
            except Exception:  # noqa: BLE001
                pass

        # station tracks
        if len(collected) < 6:
            try:
                cats = self.library.suggest_categories(seed_artist)
                stations = [s for s in self.library.stations()
                            if s.get("category") in cats]
                if stations:
                    station = random.choice(stations[:6])
                    resolved = sources.station_tracks(self.cfg, station["id"])
                    try_add(resolved[:5])
            except Exception:  # noqa: BLE001
                pass

        if not collected:
            self._send_json(404, {"error": "could not generate a new queue"})
            return

        # 3. shuffle for variety, cap at 12
        random.shuffle(collected)
        collected = collected[:12]

        # 4. replace the queue
        for t in collected:
            self.library.upsert_track(t)
        self.player.play_tracks(collected)

        self._send_json(200, {
            "ok": True,
            "queued": len(collected),
            "seed_artists": artists[:3],
        })

    def _handle_similar(self, data: dict) -> None:
        """POST /api/similar {artist, title, id, exclude_ids?} -> {tracks: [...]}

        Genre-based discovery via co-listening, genre search, stations,
        and top artists. Seed artist excluded from results. exclude_ids
        lets the client request MORE results (each page excludes what's
        already shown)."""
        artist = str(data.get("artist") or "")
        title = str(data.get("title") or "")
        seed_id = str(data.get("id") or "")
        exclude_ids = set(str(x) for x in (data.get("exclude_ids") or []))
        if not title and not artist:
            self._send_json(400, {"error": "artist or title required"})
            return

        seed_norm = sources.normalize_title(title)
        all_norms = {seed_norm}
        out: list[dict] = []

        def try_add(tracks: list[dict], source: str) -> int:
            added = 0
            for t in tracks:
                norm = sources.normalize_title(t.get("title", ""))
                title_lower = (t.get("title", "") or "").lower()
                if (t["id"] != seed_id
                        and t["id"] not in exclude_ids
                        and t.get("artist", "").lower() != artist.lower()
                        # reject compilations/covers whose title mentions
                        # the seed artist (greatest hits, best of, etc.)
                        and (not artist.lower() or artist.lower() not in title_lower)
                        and not sources.is_title_duplicate(norm, all_norms)):
                    all_norms.add(norm)
                    t["similar_source"] = source
                    out.append(t)
                    added += 1
            return added

        # 1. co-listening: artists played near this artist in your history
        co_artists = self.library.co_listening_artists(artist)
        for co in co_artists[:2]:
            if len(out) >= 4:
                break
            try:
                found = sources.search(self.cfg, f"{co} songs", limit=6)
                try_add(found[:2], f"also played: {co}")
            except Exception:  # noqa: BLE001
                pass

        # 2. genre search: YouTube returns OTHER artists for this query
        if len(out) < 4 and artist:
            try:
                found = sources.search(self.cfg, f"{artist} similar", limit=12)
                # exclude same-artist results — we want genre-mates
                try_add(found, "similar to " + artist)
            except Exception:  # noqa: BLE001
                pass

        # 3. station: curated genre-mates from a vibe-matching station
        if len(out) < 4:
            try:
                import random
                # pick stations that feel adjacent to the seed
                cats = self.library.suggest_categories(artist)
                stations = [s for s in self.library.stations()
                            if s.get("category") in cats] or self.library.stations()
                if stations:
                    station = random.choice(stations[:8])
                    resolved = sources.station_tracks(self.cfg, station["id"])
                    try_add(resolved[:6], station["title"])
            except Exception:  # noqa: BLE001
                pass

        # 4. other top-played artists (broad diversity)
        if len(out) < 4:
            try:
                top = [a["artist"] for a in self.library.top_artists(limit=8)
                       if a["artist"] and a["artist"] != artist][:2]
                for other in top:
                    found = sources.search(self.cfg, f"{other} songs", limit=5)
                    try_add(found[:2], f"you listen to {other}")
            except Exception:  # noqa: BLE001
                pass

        # 5. last resort: same artist (at least the title-dedup prevents
        #    live/remaster variants of the seed)
        if not out and artist:
            try:
                found = sources.search(self.cfg, f"{artist} songs", limit=6)
                for t in found:
                    norm = sources.normalize_title(t.get("title", ""))
                    if (t["id"] != seed_id
                        and t["id"] not in exclude_ids
                            and not sources.is_title_duplicate(norm, all_norms)):
                        all_norms.add(norm)
                        out.append(t)
                        if len(out) >= 3:
                            break
            except Exception:  # noqa: BLE001
                pass

        # mark library presence for the UI
        for t in out:
            known = self.library.track(t["id"])
            t["in_library"] = bool(known)
            t["favorite"] = bool(known and known["favorite"])

        self._send_json(200, {"tracks": out[:10]})

    def _handle_play(self, data: dict) -> None:
        """Play by url/query/track_id through the library. Routing honors
        cfg.player: mpv (built-in player) -> browser (Marionette
        tab-reuse) -> new-tab (caller xdg-opens)."""
        url = str(data.get("url") or "")
        query = str(data.get("query") or "")
        track_id = str(data.get("track_id") or "")
        title = str(data.get("title") or "")
        artist = str(data.get("artist") or "")

        tracks: list[dict] = []
        if track_id:
            known = self.library.track(track_id)
            tracks = [known] if known else []
            if not tracks:
                resolved = sources.resolve(self.cfg, [track_id])
                tracks = resolved
        elif query:
            results = sources.search(self.cfg, query, limit=1)
            tracks = results[:1]
        elif url:
            m = re.search(r"[?&]v=([A-Za-z0-9_-]{6,})", url)
            if m:
                resolved = sources.resolve(self.cfg, [m.group(1)])
                tracks = resolved
            if not tracks and title:
                tracks = [{"id": m.group(1) if m else "", "title": title,
                           "artist": artist}]
        if not tracks:
            self._send_json(404, {"error": "could not resolve a track"})
            return

        if self.cfg.player == "mpv":
            try:
                # starting the player pauses other MPRIS players — new
                # music means the old music stops
                try:
                    subprocess.run(
                        ["playerctl", "-a", "pause"],
                        capture_output=True, timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
                self.player.play_tracks(tracks)
                self._send_json(200, {"ok": True, "method": "player",
                                      "title": tracks[0].get("title", "")})
                return
            except Exception as exc:  # noqa: BLE001 — fall through
                print(f"[lyrigen] mpv player failed ({exc}) — trying browser")

        from lyrigen import browser

        play_url = url or f"https://www.youtube.com/watch?v={tracks[0]['id']}"
        try:
            previous = browser.navigate_tab(play_url)
            if previous is not None:
                self._send_json(200, {"ok": True, "method": "tab",
                                      "previous": previous})
                return
            self._send_json(200, {"ok": True, "method": "new-tab"})
        except Exception as exc:  # noqa: BLE001 — marionette down/broken
            self._send_json(200, {"ok": True, "method": "new-tab",
                                  "reason": str(exc)[:150]})

    # ---------------- phone streaming ----------------

    def _handle_stream(self, tid: str) -> None:
        """Ranged audio for the phone app, served from a download-on-
        demand cache. googlevideo 403s direct streaming from most HTTP
        client fingerprints (python, curl) — but accepts yt-dlp's own
        downloader — so we cache the audio file and serve byte ranges
        ourselves. Repeat plays are free, and seeking is a trivial file
        slice that works identically on LAN and over VPN."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,}", tid or ""):
            self._send_json(400, {"error": "bad track id"})
            return
        try:
            path = self._audio_file(tid)
        except Exception as exc:  # noqa: BLE001 — download/resolve errors
            print(f"[lyrigen] audio fetch failed for {tid}: {exc}")
            self._send_json(502, {"error": f"audio fetch failed: "
                                           f"{str(exc)[:150]}"})
            return
        if path is None:
            self._send_json(404, {"error": "could not fetch audio"})
            return
        self._serve_file_range(path)

    def _audio_file(self, tid: str):
        """Return the cached audio path for a video id, downloading it
        on first use. Exactly one thread downloads; concurrent ranged
        requests (ExoPlayer issues several) wait on the event."""
        with self.audio_locks_guard:
            failed_at = self.audio_fail.get(tid)
            if failed_at and time.time() - failed_at < 60:
                return None
        while True:
            with self.audio_locks_guard:
                ev = self.audio_locks.get(tid)
                if ev is None:
                    p = self._existing_audio(tid)
                    if p is not None:
                        os.utime(p)
                        return p
                    ev = threading.Event()
                    self.audio_locks[tid] = ev
                    mine = True
                else:
                    mine = False
            if not mine:
                ev.wait(timeout=600)   # downloader broadcasts on finish
                continue   # re-loop: lock is gone, file check decides
            try:
                p = self._existing_audio(tid)
                if p is None:
                    sources.download_audio(self.cfg, tid, self.audio_dir)
                    p = self._existing_audio(tid)
                if p is not None:
                    self._cleanup_audio_cache()
                else:
                    with self.audio_locks_guard:
                        self.audio_fail[tid] = time.time()
                return p
            finally:
                ev.set()
                with self.audio_locks_guard:
                    self.audio_locks.pop(tid, None)

    _AUDIO_EXTS = (".m4a", ".mp4", ".webm", ".opus", ".ogg", ".mp3")

    def _existing_audio(self, tid: str):
        try:
            hits = [p for p in self.audio_dir.glob(f"{tid}.*")
                    if p.suffix.lower() in self._AUDIO_EXTS]
        except OSError:
            return None
        if not hits:
            return None
        hits.sort(key=lambda p: (p.suffix != ".m4a", p.name))
        return hits[0]

    def _cleanup_audio_cache(self) -> None:
        """Evict oldest-played files past the cache cap (LRU by mtime;
        the phone app touches mtime on each play)."""
        try:
            files = [p for p in self.audio_dir.iterdir()
                     if p.suffix.lower() in self._AUDIO_EXTS]
            sized = sorted(((p.stat().st_mtime, p.stat().st_size, p)
                            for p in files))
            total = sum(s for _, s, _ in sized)
            for _, size, p in sized:
                if total <= self.AUDIO_CAP_BYTES:
                    break
                total -= size
                p.unlink(missing_ok=True)
        except OSError:
            pass

    def _serve_file_range(self, path: Path) -> None:
        size = path.stat().st_size
        suffix = path.suffix.lower()
        if suffix in (".m4a", ".mp4"):
            ctype = "audio/mp4"
        elif suffix in (".webm", ".opus", ".ogg"):
            ctype = "audio/webm"
        else:
            ctype = "audio/mpeg"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):   # bytes=start-end / bytes=start-
                    start = int(m.group(1))
                    if m.group(2):
                        end = int(m.group(2))
                else:            # bytes=-N (last N bytes)
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass   # phone went away mid-stream; nothing to send

    def _handle_queue_add(self, data: dict) -> None:
        """Append tracks to the shared queue WITHOUT starting desktop
        playback — the phone app's add-to-queue."""
        ids = self._track_ids_from(data)
        if not ids:
            self._send_json(400, {"error": "track_ids required"})
            return
        tracks = sources.resolve(self.cfg, ids)
        if not tracks:
            self._send_json(404, {"error": "could not resolve tracks"})
            return
        self.player.queue_add(tracks)
        self._send_json(200, {"ok": True, "added": len(tracks)})

    # ---------------- legacy lyrics handlers (unchanged behavior) ----

    def _handle_queue(self, data: dict) -> None:
        """The panel's bake queue (kept under /api/queue-lyrics so it
        doesn't collide with the player queue)."""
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
        # Privacy gate: a CLOSED-PANEL background queue asking to fetch
        # REMOTE media is opt-in (cfg.bake_remote). Local files always
        # bake; panel-open queueing (background unset) is user-initiated.
        background = bool(data.get("background", False))
        if background and job.source.startswith(("http://", "https://")) \
                and not self.cfg.bake_remote:
            self._send_json(200, {"status": "skipped-remote"})
            return
        state = self.baker.enqueue(job)
        code = 202 if state == "queued" else 200
        self._send_json(code, {"status": state})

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
    library = Library(cfg)
    # one-time flat-file era migration
    played = Path(cfg.cache_dir).parent / "lyrigen" / "played.json"
    library.migrate_flat_files(played)
    if played.exists():
        played.unlink()
    player = MpvPlayer(cfg, library)
    # seed the station catalog on first run
    if library.station_count() == 0:
        try:
            stations = sources.harvest_stations(cfg)
            print(f"[lyrigen] harvested {library.stations_merge(stations)}")
        except Exception as exc:  # noqa: BLE001 — catalog is optional
            print(f"[lyrigen] station harvest failed: {exc}")

    class Handler(LyrigenHandler):
        pass

    Handler.baker = baker
    Handler.cfg = cfg
    Handler.library = library
    Handler.player = player
    Handler.audio_dir = Path(cfg.cache_dir) / "audio"
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    print(f"[lyrigen] listening on http://{cfg.host}:{cfg.port} "
          f"(model={cfg.model} cache={cfg.cache_dir} "
          f"stations={library.station_count()})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
