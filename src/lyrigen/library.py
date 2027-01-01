"""The library: SQLite state for tracks, plays, the queue (the source of
truth, mirrored to mpv), playlists, the harvested station catalog, and
the LRC bake index (keyed by video ID — metadata strings can lie, IDs
can't).

~/.local/state/lyrigen/library.db, WAL mode, single writer (the daemon).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from lyrigen.config import Config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks(
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    artist TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT '',
    duration_s REAL,
    thumbnail TEXT,
    added_at TEXT NOT NULL,
    last_played TEXT,
    play_count INTEGER NOT NULL DEFAULT 0,
    favorite INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS plays(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id TEXT NOT NULL,
    played_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS queue(
    position INTEGER PRIMARY KEY,
    track_id TEXT NOT NULL,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS playlists(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS playlist_tracks(
    playlist_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    track_id TEXT NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (playlist_id, position)
);
CREATE TABLE IF NOT EXISTS stations(
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    thumbnail TEXT,
    track_count INTEGER,
    refreshed_at TEXT
);
CREATE TABLE IF NOT EXISTS station_tracks(
    station_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    track_id TEXT NOT NULL,
    PRIMARY KEY (station_id, position)
);
CREATE TABLE IF NOT EXISTS bakes(
    track_id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    word_level INTEGER NOT NULL DEFAULT 1,
    baked_at TEXT
);
CREATE TABLE IF NOT EXISTS meta(
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS track_links(
    -- song-level DNA: YouTube's radio chain per track (what Google
    -- serves as "you might like next"), rank = relevance order
    seed_id TEXT NOT NULL,
    linked_id TEXT NOT NULL,
    rank INTEGER NOT NULL DEFAULT 0,
    added_at TEXT NOT NULL,
    PRIMARY KEY(seed_id, linked_id)
);
CREATE INDEX IF NOT EXISTS idx_links_seed ON track_links(seed_id, rank);
CREATE TABLE IF NOT EXISTS track_meta(
    -- lazy full-metadata cache (tags/genre, era) for tracks we consider
    id TEXT PRIMARY KEY,
    tags TEXT NOT NULL DEFAULT '[]',
    year INTEGER,
    fetched_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Library:
    def __init__(self, cfg: Config):
        self.path = Path(cfg.cache_dir).parent / "lyrigen" / "library.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()   # reentrant: queue ops nest
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        with self._db:
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ---------------- track DNA ----------------

    def links_replace(self, seed_id: str, linked: list[tuple[str, int]]) -> None:
        """Store the radio chain for a seed (ordered, deduped)."""
        now = _now()
        with self._lock, self._db:
            self._db.execute("DELETE FROM track_links WHERE seed_id=?",
                             (seed_id,))
            self._db.executemany(
                "INSERT OR IGNORE INTO track_links(seed_id, linked_id, rank,"
                " added_at) VALUES(?,?,?,?)",
                [(seed_id, lid, rank, now) for lid, rank in linked])

    def links_for(self, seed_id: str) -> list[dict]:
        """Cached chain for a seed (tracks joined in, rank order)."""
        return self._query(
            """SELECT l.linked_id AS id, l.rank, t.title, t.artist,
                      t.duration_s, t.thumbnail, t.channel
                 FROM track_links l LEFT JOIN tracks t ON t.id = l.linked_id
                WHERE l.seed_id = ? ORDER BY l.rank""",
            (seed_id,))

    def meta_set(self, track_id: str, tags: list[str], year: int | None) -> None:
        self._exec(
            """INSERT INTO track_meta(id, tags, year, fetched_at)
               VALUES(?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET tags=excluded.tags,
                   year=COALESCE(excluded.year, year),
                   fetched_at=excluded.fetched_at""",
            (track_id, json.dumps(tags or []), year, _now()))

    def meta_get(self, track_id: str) -> dict | None:
        row = self._one("SELECT * FROM track_meta WHERE id=?", (track_id,))
        if row and isinstance(row.get("tags"), str):
            try:
                row["tags"] = json.loads(row["tags"])
            except ValueError:
                row["tags"] = []
        return row

    def recent_play_ids(self, limit: int = 150) -> list[str]:
        """Distinct track ids from recent plays, newest first."""
        rows = self._query(
            "SELECT track_id FROM plays ORDER BY id DESC LIMIT ?",
            (limit,))
        out: list[str] = []
        for r in rows:
            if r["track_id"] not in out:
                out.append(r["track_id"])
        return out

    # ---------------- generic helpers ----------------

    def _exec(self, sql: str, params: tuple = ()) -> None:
        with self._lock, self._db:
            self._db.execute(sql, params)

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self._query(sql, params)
        return rows[0] if rows else None

    # ---------------- tracks ----------------

    def upsert_track(self, track: dict) -> None:
        existing = self.track(track["id"])
        if existing:
            # metadata improves over time; play stats never regress
            self._exec(
                """UPDATE tracks SET title=?, artist=?, channel=?,
                        duration_s=COALESCE(?, duration_s),
                        thumbnail=COALESCE(?, thumbnail)
                   WHERE id=?""",
                (track.get("title") or existing["title"],
                 track.get("artist") or existing["artist"],
                 track.get("channel") or existing["channel"],
                 track.get("duration_s"),
                 track.get("thumbnail"),
                 track["id"]),
            )
        else:
            self._exec(
                """INSERT INTO tracks(id, title, artist, channel, duration_s,
                                      thumbnail, added_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (track["id"], track.get("title") or "",
                 track.get("artist") or "", track.get("channel") or "",
                 track.get("duration_s"), track.get("thumbnail"), _now()),
            )

    def track(self, track_id: str) -> dict | None:
        return self._one("SELECT * FROM tracks WHERE id=?", (track_id,))

    def tracks(self, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        rows = self._query(
            f"SELECT * FROM tracks WHERE id IN ({marks})", tuple(ids)
        )
        by_id = {r["id"]: r for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def record_play(self, track_id: str) -> None:
        self._exec(
            "UPDATE tracks SET play_count=play_count+1, last_played=? WHERE id=?",
            (_now(), track_id),
        )
        self._exec("INSERT INTO plays(track_id, played_at) VALUES(?,?)",
                   (track_id, _now()))

    def library(self, q: str = "", favorites: bool = False,
                limit: int = 200) -> list[dict]:
        sql = "SELECT * FROM tracks"
        conds, params = [], []
        if favorites:
            conds.append("favorite=1")
        if q:
            conds.append("(title LIKE ? OR artist LIKE ? OR channel LIKE ?)")
            like = f"%{q}%"
            params += [like, like, like]
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY last_played DESC NULLS LAST, play_count DESC LIMIT ?"
        params.append(limit)
        return self._query(sql, tuple(params))

    def set_favorite(self, track_id: str, value: bool) -> None:
        self._exec("UPDATE tracks SET favorite=? WHERE id=?",
                   (1 if value else 0, track_id))

    def top_artists(self, limit: int = 8) -> list[dict]:
        return self._query(
            """SELECT artist, COUNT(*) AS plays, SUM(play_count) AS total
                 FROM plays JOIN tracks ON tracks.id = plays.track_id
                WHERE tracks.artist != ''
                GROUP BY tracks.artist
                ORDER BY plays DESC LIMIT ?""",
            (limit,),
        )

    def co_listening_artists(self, artist: str) -> list[str]:
        """Artists played in temporal proximity (±10 plays) to the given
        artist in the play history — the strongest 'similar' signal.

        The ±10 window is a PK-RANGE join (p2.id BETWEEN), NOT ABS():
        ABS() defeats the index and turns this into a full-table scan
        per play — the collapsed radio (thousands of plays by one
        artist) made this query take 30+ seconds. Bounded to the last
        400 plays: fresh signal, bounded cost."""
        if not artist:
            return []
        try:
            rows = self._query(
                """SELECT DISTINCT t2.artist, COUNT(*) AS proximity
                     FROM plays p1
                          JOIN tracks t1 ON t1.id = p1.track_id
                          JOIN plays p2 ON p2.id BETWEEN p1.id - 10
                                                       AND p1.id + 10
                                       AND p2.id != p1.id
                          JOIN tracks t2 ON t2.id = p2.track_id
                    WHERE LOWER(t1.artist) = LOWER(?)
                      AND p1.id > (SELECT COALESCE(MAX(id), 0) - 400
                                   FROM plays)
                      AND t2.artist != ''
                      AND LOWER(t2.artist) != LOWER(?)
                    GROUP BY t2.artist
                    ORDER BY proximity DESC
                    LIMIT 4""",
                (artist, artist))
            return [r["artist"] for r in rows if r["artist"]]
        except Exception:  # noqa: BLE001
            return []

    def suggest_categories(self, artist: str) -> list[str]:
        """Station categories matching the artist's vibe — looked up
        from which stations contain the artist's tracks."""
        defaults = ["Today", "Pop / Indie", "Rock", "R&B / Soul"]
        if not artist:
            return defaults
        try:
            rows = self._query(
                """SELECT DISTINCT s.category
                     FROM station_tracks st
                          JOIN stations s ON s.id = st.station_id
                          JOIN tracks t ON t.id = st.track_id
                    WHERE LOWER(t.artist) = LOWER(?)
                      AND s.category != ''""",
                (artist,))
            cats = [r["category"] for r in rows]
            if cats:
                return cats[:3]
        except Exception:  # noqa: BLE001
            pass
        return defaults

    # ---------------- queue ----------------

    def queue(self) -> list[str]:
        return [r["track_id"] for r in
                self._query("SELECT track_id FROM queue ORDER BY position")]

    def queue_tracks(self) -> list[dict]:
        return self.tracks(self.queue())

    def queue_set(self, track_ids: list[str]) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM queue")
            self._db.executemany(
                "INSERT INTO queue(position, track_id, added_at) VALUES(?,?,?)",
                [(i, t, _now()) for i, t in enumerate(track_ids)],
            )

    def queue_append(self, track_ids: list[str]) -> None:
        if not track_ids:
            return
        base = (self._one("SELECT COALESCE(MAX(position)+1, 0) AS n FROM queue")
                or {"n": 0})["n"]
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO queue(position, track_id, added_at) VALUES(?,?,?)",
                [(base + i, t, _now()) for i, t in enumerate(track_ids)],
            )

    def queue_remove(self, position: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM queue WHERE position=?", (position,))
            self._resequence()

    def queue_move(self, position: int, new_position: int) -> None:
        ids = self.queue()
        if position < 0 or position >= len(ids):
            return
        new_position = max(0, min(new_position, len(ids) - 1))
        ids.insert(new_position, ids.pop(position))
        self.queue_set(ids)

    def queue_clear(self) -> None:
        self._exec("DELETE FROM queue")

    def _resequence(self) -> None:
        ids = self.queue()
        self.queue_set(ids)

    # ---------------- meta (fill context, runtime prefs) ----------------

    def get_meta(self, key: str, default: str = "") -> str:
        row = self._one("SELECT value FROM meta WHERE key=?", (key,))
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._exec(
            "INSERT INTO meta(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def fill_context(self) -> dict:
        raw = self.get_meta("fill_context", "{}")
        try:
            return json.loads(raw)
        except ValueError:
            return {}

    def set_fill_context(self, ctx: dict) -> None:
        self.set_meta("fill_context", json.dumps(ctx))

    # ---------------- playlists ----------------

    def playlists(self) -> list[dict]:
        return self._query(
            """SELECT p.*, COUNT(pt.track_id) AS track_count
                 FROM playlists p
                      LEFT JOIN playlist_tracks pt ON pt.playlist_id = p.id
                GROUP BY p.id ORDER BY p.name"""
        )

    def playlist_create(self, name: str) -> dict | None:
        try:
            self._exec("INSERT INTO playlists(name, created_at) VALUES(?,?)",
                       (name, _now()))
        except sqlite3.IntegrityError:
            return None
        return self._one("SELECT * FROM playlists WHERE name=?", (name,))

    def playlist_rename(self, playlist_id: int, name: str) -> bool:
        try:
            self._exec("UPDATE playlists SET name=? WHERE id=?",
                       (name, playlist_id))
            return True
        except sqlite3.IntegrityError:
            return False

    def playlist_delete(self, playlist_id: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM playlist_tracks WHERE playlist_id=?",
                             (playlist_id,))
            self._db.execute("DELETE FROM playlists WHERE id=?", (playlist_id,))

    def playlist_tracks(self, playlist_id: int) -> list[dict]:
        ids = [r["track_id"] for r in self._query(
            "SELECT track_id FROM playlist_tracks WHERE playlist_id=? "
            "ORDER BY position", (playlist_id,))]
        return self.tracks(ids)

    def playlist_add(self, playlist_id: int, track_ids: list[str]) -> None:
        # skip tracks already in the playlist (position is the PK, so
        # INSERT OR IGNORE alone would not catch track duplicates)
        existing = {r["track_id"] for r in self._query(
            "SELECT track_id FROM playlist_tracks WHERE playlist_id=?",
            (playlist_id,))}
        fresh = [t for t in track_ids if t not in existing]
        if not fresh:
            return
        base = (self._one(
            "SELECT COALESCE(MAX(position)+1, 0) AS n FROM playlist_tracks "
            "WHERE playlist_id=?", (playlist_id,)) or {"n": 0})["n"]
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR IGNORE INTO playlist_tracks"
                "(playlist_id, position, track_id, added_at) VALUES(?,?,?,?)",
                [(playlist_id, base + i, t, _now())
                 for i, t in enumerate(fresh)],
            )

    def playlist_remove(self, playlist_id: int, position: int) -> None:
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM playlist_tracks WHERE playlist_id=? AND position=?",
                (playlist_id, position))
            self._db.execute(
                """UPDATE playlist_tracks SET position = position - 1
                    WHERE playlist_id=? AND position > ?""",
                (playlist_id, position))

    # ---------------- stations ----------------

    def stations(self, category: str = "") -> list[dict]:
        if category:
            return self._query(
                "SELECT * FROM stations WHERE category=? ORDER BY title",
                (category,))
        return self._query("SELECT * FROM stations ORDER BY category, title")

    def station_categories(self) -> list[dict]:
        return self._query(
            """SELECT category, COUNT(*) AS count FROM stations
                GROUP BY category ORDER BY category"""
        )

    def stations_merge(self, stations: list[dict]) -> dict:
        """Merge a harvest into the catalog — existing stations keep
        their identity (and resolved tracks); new ones join. The
        catalog accumulates across seasonal page rotations."""
        added = 0
        with self._lock, self._db:
            for s in stations:
                cur = self._db.execute(
                    "SELECT 1 FROM stations WHERE id=?", (s["id"],))
                if cur.fetchone():
                    self._db.execute(
                        """UPDATE stations SET title=?, category=?,
                               thumbnail=COALESCE(?, thumbnail),
                               track_count=COALESCE(?, track_count),
                               refreshed_at=?
                           WHERE id=?""",
                        (s["title"], s.get("category") or "",
                         s.get("thumbnail"), s.get("track_count"),
                         _now(), s["id"]))
                else:
                    self._db.execute(
                        """INSERT INTO stations(id, title, category,
                               thumbnail, track_count, refreshed_at)
                           VALUES(?,?,?,?,?,?)""",
                        (s["id"], s["title"], s.get("category") or "",
                         s.get("thumbnail"), s.get("track_count"), _now()))
                    added += 1
        return {"total": self.station_count(), "added": added}

    def station_add(self, station: dict) -> None:
        """Manual station add (any playlist id/URL resolved by the caller)."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO stations(id, title, category, "
                "thumbnail, track_count, refreshed_at) VALUES(?,?,?,?,?,?)",
                (station["id"], station.get("title") or station["id"],
                 station.get("category") or "Added",
                 station.get("thumbnail"), station.get("track_count"),
                 _now()))

    def station_count(self) -> int:
        row = self._one("SELECT COUNT(*) AS n FROM stations")
        return row["n"] if row else 0

    def station_tracks(self, station_id: str) -> list[str]:
        return [r["track_id"] for r in self._query(
            "SELECT track_id FROM station_tracks WHERE station_id=? "
            "ORDER BY position", (station_id,))]

    def station_tracks_set(self, station_id: str, track_ids: list[str]) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM station_tracks WHERE station_id=?",
                             (station_id,))
            self._db.executemany(
                "INSERT INTO station_tracks(station_id, position, track_id) "
                "VALUES(?,?,?)",
                [(station_id, i, t) for i, t in enumerate(track_ids)],
            )

    # ---------------- bakes ----------------

    def bake_for(self, track_id: str) -> dict | None:
        return self._one("SELECT * FROM bakes WHERE track_id=?", (track_id,))

    def bake_by_key(self, key: str) -> dict | None:
        return self._one("SELECT * FROM bakes WHERE key=?", (key,))

    def bake_record(self, track_id: str, key: str, word_level: bool = True) -> None:
        self._exec(
            "INSERT INTO bakes(track_id, key, word_level, baked_at) "
            "VALUES(?,?,?,?) ON CONFLICT(track_id) DO UPDATE SET "
            "key=excluded.key, word_level=excluded.word_level",
            (track_id, key, 1 if word_level else 0, _now()),
        )

    # ---------------- migration from the flat-file era ----------------

    def migrate_flat_files(self, played_json: Path) -> None:
        """played.json (id list) -> play history; nothing else moves —
        LRCs are linked lazily as their tracks play."""
        try:
            ids = json.loads(played_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for vid in ids[-200:]:
            if not self.track(vid):
                self.upsert_track({"id": vid})
            self._exec(
                "INSERT INTO plays(track_id, played_at) VALUES(?,?)",
                (vid, _now()),
            )
