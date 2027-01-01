"""YouTube data sources — all yt-dlp, all unauthenticated.

- search (proven, in production)
- resolve(ids): metadata for video ids, batched
- station_tracks(id): flat-list a curated RDCLAK/RDCLQ station
- channel_tracks(handle): a channel's uploads
- harvest_stations(): scrape the curated station catalog from
  youtube.com/music's initial HTML (ytInitialData) — hundreds of real
  server-side mood/genre/decade playlists, refreshable anytime
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from lyrigen.config import Config

_MUSIC_PAGE = "https://www.youtube.com/music"
_UA = ("Mozilla/5.0 (X11; Linux x86_64; rv:137.0) Gecko/20100101 "
       "Firefox/137.0")


class SourceError(RuntimeError):
    pass


# process-wide yt-dlp discipline: one invocation at a time, spaced out,
# with a cooldown when YouTube trips bot detection. Hours of test
# hammering escalated the soft throttle (17-33s fetches) into hard
# "Sign in to confirm you're not a bot" failures — this keeps normal
# listening (fills, prefetches, swaps) under the trip wire.
_YTDL_LOCK = threading.Lock()
_YTDL_LAST = [0.0]
_YTDL_MIN_GAP = 1.2          # seconds between invocations
_YTDL_BLOCK_UNTIL = [0.0]
_YTDL_BLOCK_SECONDS = 120


def _ytdl(cfg: Config, args: list[str], timeout: int = 120) -> str:
    now = time.monotonic()
    if now < _YTDL_BLOCK_UNTIL[0]:
        raise SourceError(
            f"YouTube bot-block cooldown — retry in "
            f"{int(_YTDL_BLOCK_UNTIL[0] - now) + 1}s")
    with _YTDL_LOCK:
        gap = time.monotonic() - _YTDL_LAST[0]
        if gap < _YTDL_MIN_GAP:
            time.sleep(_YTDL_MIN_GAP - gap)
        _YTDL_LAST[0] = time.monotonic()
    proc = subprocess.run(
        [cfg.yt_dlp, *args], capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        msg = detail[-1] if detail else "yt-dlp failed"
        if "confirm you" in msg.lower() or "not a bot" in msg.lower():
            _YTDL_BLOCK_UNTIL[0] = time.monotonic() + _YTDL_BLOCK_SECONDS
            raise SourceError(
                "YouTube bot-block — cooling down "
                f"{_YTDL_BLOCK_SECONDS}s (all fetches degraded)")
        raise SourceError(msg)
    return proc.stdout


def _parse_tab_line(line: str) -> dict | None:
    parts = line.split("\t")
    if not parts or not parts[0].strip():
        return None
    out = {"id": parts[0].strip()}
    if len(parts) > 1:
        out["title"] = parts[1].strip()
    if len(parts) > 2 and parts[2].strip().isdigit():
        out["duration_s"] = float(parts[2].strip())
    if len(parts) > 3:
        v = parts[3].strip()
        if v.startswith("http"):
            out["thumbnail"] = v      # station_tracks variant
        elif v:
            out["channel"] = v        # mix_tracks variant: the uploader
    return out


def split_artist(title: str) -> tuple[str, str]:
    """'Rick Astley - Never Gonna Give You Up' -> (artist, title).
    Handles hyphen, en-dash, and em-dash separators ('Artist – Title'),
    plus the double-space pattern YouTube titles use ('Y&T  Don't
    Stop Runnin'') when there's no dash at all."""
    for sep in (" - ", " \u2013 ", " \u2014 "):   # hyphen, en-dash, em-dash
        if sep in title:
            artist, _, rest = title.partition(sep)
            return artist.strip(), rest.strip()
    # 2+ spaces = artist separator on YouTube titles
    parts = re.split(r"\s{2,}", title.strip(), maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        return parts[0].strip(), parts[1].strip()
    return "", title


# ---- title normalization + duplicate detection ----

# bracketed junk: (Official Video), [HD], (Live 1984), (Remastered 2011)...
_BRACKET_JUNK = re.compile(r'[\(\[][^)\]]*[\)\]]', re.I)
# standalone junk words: "official video", "live", "remastered", "best version"...
_WORD_JUNK = re.compile(
    r'\b(official|video|audio|lyrics?|hd|4k|mv|remaster(?:ed)?|live|best version|'
    r'music video|visualizer|version|full album|single|feat\.?|ft\.|featuring|'
    r'high quality|with lyrics|w\/ lyrics|lyric video)\b',
    re.I
)
# year markers: "1984", "84", "2011 remaster" — often just version noise
_YEAR_JUNK = re.compile(r'\b(19|20)\d{2}\b')


def normalize_title(title: str) -> str:
    """Normalize a track title for duplicate detection: strips bracket
    groups, version markers (live/remaster/official video), and year
    references, so 'It's My Life (Official Video)' and 'it's my life
    live 1984 Best Version' both reduce to 'it's my life'."""
    t = _BRACKET_JUNK.sub(" ", title)
    t = _WORD_JUNK.sub(" ", t)
    t = _YEAR_JUNK.sub(" ", t)
    # strip decorative quotes
    t = re.sub(r'["\u201c\u201d\u2018\u2019\']', "", t)
    # collapse whitespace, lowercase
    return " ".join(t.lower().split())


def is_title_duplicate(norm: str, existing: set[str]) -> bool:
    """True if a normalized title duplicates any existing one — exact
    match, or containment either way ('never gonna give you up' matches
    'never gonna give you up 4k remastered')."""
    if not norm or len(norm) < 4:
        return True   # too short to be meaningful — treat as dup
    if norm in existing:
        return True
    for e in existing:
        if norm in e or e in norm:
            return True
    return False


# compilation/long-form/junk markers in the RAW title — normalize_title
# strips most of these words, so title-dedup can't catch them; a direct
# scan can. Matched on word boundaries so 'slowed' doesn't eat 'Unslowed'
# and 'reacts' doesn't eat 'Overreaction'. NOTE: no 'best of' here —
# 'Best of You' / 'The Best of Me' are real songs; those compilations
# always run 45+ min and the duration check catches them instead.
_COMPILATION_RE = re.compile(
    r"\b(full album|greatest hits|complete collection|compilation|"
    r"mega mix|1 hour|2 hours|playlist|top 100|top 50|top 20|"
    r"full show|full concert|documentary|interview|podcast|"
    r"reaction|reacts|nightcore|slowed|sped up|8d audio)\b",
    re.I,
)


def is_compilation(title: str, duration_s: float = 0) -> bool:
    """True for long-form or junk YouTube uploads that don't belong in a
    radio queue: 'Greatest Hits (Full Album)', hour-long mixes, DJ sets,
    documentaries, reaction videos, nightcore edits. Either the title
    advertises it, or it runs past 15 minutes (a long live jam is ~12
    min; anything past 15 is a mix, a show, or a compilation)."""
    if _COMPILATION_RE.search(title or ""):
        return True
    if duration_s and duration_s > 900:
        return True
    return False


def search(cfg: Config, query: str, limit: int = 8) -> list[dict]:
    """Fast search: flat-playlist mode gets ID/title/duration from the
    search results page (2s for 15 results vs 2min30s with full metadata).
    Thumbnails are constructed from the video ID — yt-dlp doesn't need
    to fetch each video's page for them."""
    out = _ytdl(cfg, [
        f"ytsearch{limit}:{query}", "--flat-playlist",
        "--skip-download", "--no-playlist", "--no-warnings", "-q",
        "--print", "%(id)s\t%(title)s\t%(duration)s",
    ], timeout=30)
    results = []
    for line in out.splitlines():
        d = _parse_tab_line(line)
        if d:
            artist, title = split_artist(d.get("title") or "")
            d["artist"], d["title"] = artist, title or d.get("title", "")
            # construct the thumbnail URL — no extra metadata fetch needed
            d["thumbnail"] = f"https://i.ytimg.com/vi/{d['id']}/mqdefault.jpg"
            results.append(d)
    return results


def resolve(cfg: Config, ids: list[str]) -> list[dict]:
    """Batch metadata for video ids (title, channel, duration, thumbnail)."""
    ids = [i for i in ids if i.strip()][:50]
    if not ids:
        return []
    urls = [f"https://www.youtube.com/watch?v={i}" for i in ids]
    out = _ytdl(cfg, [
        "--skip-download", "--no-playlist", "--no-warnings", "-q",
        "--ignore-errors",   # unavailable videos don't kill the batch
        "--print", "%(id)s\t%(title)s\t%(channel)s\t%(duration)s\t%(thumbnail)s",
        *urls,
    ])
    by_id = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0].strip():
            vid = parts[0].strip()
            artist, title = split_artist(parts[1].strip())
            by_id[vid] = {
                "id": vid, "title": title, "artist": artist,
                "channel": parts[2].strip(),
                "duration_s": float(parts[3]) if parts[3].strip().isdigit() else None,
                "thumbnail": parts[4].strip(),
            }
    return [by_id[i] for i in ids if i in by_id]


def download_audio(cfg: Config, video_id: str, outdir) -> Path:
    """Download bestaudio for one video id into outdir; returns the file
    path. m4a preferred (every Android device decodes AAC), opus webm
    fallback. yt-dlp's own downloader is used deliberately — googlevideo
    403s direct fetches from most other HTTP client fingerprints."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _ytdl(cfg, [
        "-f", "bestaudio[ext=m4a]/bestaudio",
        "--no-playlist", "--no-warnings", "-q",
        "-o", str(outdir / "%(id)s.%(ext)s"),
        f"https://www.youtube.com/watch?v={video_id}",
    ], timeout=600)
    for p in sorted(outdir.glob(f"{video_id}.*")):
        if p.suffix.lstrip(".").lower() in (
                "m4a", "mp4", "webm", "opus", "ogg", "mp3"):
            return p
    raise SourceError(f"no audio file produced for {video_id}")


def station_tracks(cfg: Config, station_id: str) -> list[dict]:
    """Flat-list a curated station playlist (RDCLAK/RDCLQ...) into
    track dicts (id, title, artist, duration)."""
    out = _ytdl(cfg, [
        "--flat-playlist", "--skip-download", "--no-warnings", "-q",
        "--print", "%(id)s\t%(title)s\t%(duration)s\t%(thumbnail)s",
        f"https://www.youtube.com/playlist?list={station_id}",
    ], timeout=180)
    tracks = []
    for line in out.splitlines():
        d = _parse_tab_line(line)
        if d:
            artist, title = split_artist(d.get("title") or "")
            d["artist"], d["title"] = artist, title or d.get("title", "")
            tracks.append(d)
    return tracks


def mix_tracks(cfg: Config, video_id: str, limit: int = 25) -> list[dict]:
    """Song-level DNA: YouTube's radio chain for a video (the 'RD' mix
    the app serves as 'you might like next'). Google's own genome,
    unauthenticated. The /playlist?list=RD<id> endpoint is unviewable
    to yt-dlp, but the WATCH-page form still flat-extracts. Order is
    Google's relevance order and is preserved as `rank`.

    Mix titles are often bare song names ('Rhiannon') with no artist;
    the CHANNEL is the honest fallback (uploader = the artist, or the
    honest name of a cover channel)."""
    out = _ytdl(cfg, [
        "--flat-playlist", "--skip-download", "--no-warnings", "-q",
        "--print", "%(id)s\t%(title)s\t%(duration)s\t%(channel)s",
        f"https://www.youtube.com/watch?v={video_id}&list=RD{video_id}",
    ], timeout=25)
    tracks: list[dict] = []
    seen: set[str] = {video_id}
    for line in out.splitlines():
        d = _parse_tab_line(line)
        if not d or d["id"] in seen:
            continue
        seen.add(d["id"])
        raw_channel = d.get("channel") or ""
        display_channel = re.sub(r"\s+-\s+Topic$", "", raw_channel)
        artist, title = split_artist(d.get("title") or "")
        if not artist:
            artist = display_channel
        d["artist"], d["title"] = artist, title or d.get("title", "")
        d["channel"] = raw_channel      # '- Topic' suffix kept: marks the
        d["rank"] = len(tracks)         # static-cover audio uploads
        tracks.append(d)
        if len(tracks) >= limit:
            break
    return tracks


_NOT_MUSIC = re.compile(
    r"\b(explained?|reaction|reacts|tier list|ranking|documentary|"
    r"interview|podcast|tutorial|lesson|analysis|breakdown|essay|"
    r"history of|review|top \d+|best songs|greatest songs|things you|"
    r"you should|you need|the secret|covers? by|behind the (song|music|"
    r"scenes)|deep dive|vault|how .{0,30}(writes|played|made))\b", re.I)


def is_not_music(title: str) -> bool:
    """True for YouTube results that pass the compilation filter but
    aren't songs: video essays ('Why X writes songs differently'),
    listicles ('3 Piano Moves You Should Steal'), reactions,
    interviews. Conservative on purpose — the cost of skipping one
    candidate is low, the pool is big, and a listicle in the queue is
    unforgivable."""
    return bool(_NOT_MUSIC.search(title or ""))


def artist_group(artist: str) -> str:
    """Quota grouping key: the PRIMARY artist of a credit string.
    'Billy Joel & Paul McCartney' groups with Billy Joel, so a duo
    string can't dodge the per-artist cap and re-collapse the radio.
    Display keeps the full credit; only grouping is normalized. Bare
    'and' splits too — worst case two rarely-co-occurring names share
    a cap, which errs toward variety."""
    a = (artist or "").strip().lower()
    if not a:
        return ""
    return re.split(r"\s+(?:&|×|and|with|feat\.?|ft\.?)\s+", a)[0].strip(" ,;")


def is_topic_channel(channel: str) -> bool:
    """Auto-generated artist channels ('X - Topic') are audio uploads
    whose 'video' is a static album cover."""
    return (channel or "").strip().endswith("- Topic")


_SWAP_JUNK = re.compile(
    r"\b(live|acoustic|cover|karaoke|remix|8d|sped up|slowed|nightcore|"
    r"instrumental|backing track|reaction|lesson|tutorial)\b", re.I)


def swap_ok(candidate: dict, artist: str, title_norm: str,
            orig_duration: float) -> bool:
    """Is this candidate a trustworthy real-video swap for a
    static-cover upload? Same song (normalized title containment),
    similar duration (guards against live/album versions), sane
    channel, and not one of the junk renditions."""
    if candidate.get("id") in (None, ""):
        return False
    if is_topic_channel(candidate.get("channel") or ""):
        return False
    if is_compilation(candidate.get("title") or "",
                      candidate.get("duration_s") or 0):
        return False
    if is_not_music(candidate.get("title") or ""):
        return False
    if _SWAP_JUNK.search(candidate.get("title") or ""):
        return False
    norm = normalize_title(candidate.get("title") or "")
    if not norm or len(norm) < 4:
        return False
    if norm not in title_norm and title_norm not in norm:
        return False
    dur = candidate.get("duration_s") or 0
    if orig_duration and dur:
        if not (0.6 <= dur / orig_duration <= 1.4):
            return False
    return True


def is_real_video(track: dict) -> bool:
    """Hard signal only: a VEVO channel is a real video upload. TITLE
    markers ('official music video') are NOT trusted here — a meme
    re-upload borrowed that exact title and the pixel-verify skipped
    it. Titles are a RANKING signal (video_score), never a
    verification."""
    return "vevo" in (track.get("channel") or "").lower()


def video_score(candidate: dict) -> int:
    """Preference rank for real-video candidates: the official music
    video beats fan upscales and bare uploads."""
    t = (candidate.get("title") or "").lower()
    ch = (candidate.get("channel") or "").lower()
    score = 0
    if "official music video" in t:
        score += 4
    if "official video" in t:
        score += 3
    if "vevo" in ch:
        score += 3
    if "official" in t:
        score += 1
    if "4k" in t or "uhd" in t:
        score += 1
    if "hd" in t:
        score += 1
    return score


def find_real_video(cfg: Config, artist: str, title: str,
                    orig_duration: float = 0,
                    exclude_id: str = "") -> list[dict]:
    """Real-video uploads of the same song, RANKED (official-video
    markers first): for static-cover 'Topic' uploads and unmarked fan
    uploads. The caller tries them in order and keeps the one that is
    actually moving footage — titles lie, pixels don't. A FAILED
    search (throttle, bot-block) propagates: callers must not cache
    "no video exists" for a lookup that never ran."""
    # the stored title may carry junk ('4K UHD! (official music video
    # Upscaled...)') — strip bracket groups before searching, or the
    # query turns noisy and ranks lyric videos over the real MV
    clean_title = _BRACKET_JUNK.sub(" ", title or "").strip()
    query = " ".join(x for x in (artist, clean_title, "video") if x)
    if not query.strip():
        return []
    title_norm = normalize_title(title)
    found = search(cfg, query, limit=8)
    if len(found) < 3:
        # thin results: the plain song query often surfaces uploads the
        # '... video' query missed
        try:
            plain = " ".join(x for x in (artist, title) if x)
            found = found + [c for c in search(cfg, plain, limit=6)
                             if c.get("id") not in
                             {f.get("id") for f in found}]
        except Exception:  # noqa: BLE001 — best effort
            pass
    passing: list[tuple[int, dict]] = []
    for c in found:
        if exclude_id and c.get("id") == exclude_id:
            continue
        artist2, title2 = split_artist(c.get("title") or "")
        c["artist"], c["title"] = artist2 or artist, title2 or title
        if swap_ok(c, artist, title_norm, orig_duration):
            passing.append((video_score(c), c))
    passing.sort(key=lambda p: p[0], reverse=True)
    return [c for _, c in passing]


def track_year(title: str) -> int | None:
    """Best-effort song year from the title: an explicit (1977) is the
    year; a (2004 Remaster) anchors the era anyway — close enough for
    radio variety (don't serve five decades of the same half-decade)."""
    m = re.search(r"\b(19[5-9]\d|20[0-4]\d)\b", title or "")
    return int(m.group(1)) if m else None


def quota_pick(candidates: list[dict], n: int, known_ids: set[str],
               existing_norms: set[str], max_per_artist: int = 2,
               compilation_seeds: set[str] | tuple[str, ...] = (),
               queue_artist_counts: dict | None = None,
               artist_cap_total: int = 3,
               ignore_artist_cap: bool = False) -> list[dict]:
    """Pick n candidates with variety guardrails, in candidate order:
    skip known/recent/compilation, then enforce a per-artist cap.

    The cap is QUEUE-AWARE: what's already in the queue counts toward
    the limit (artist_cap_total across queue + batch), so a seed artist
    can't quietly re-residency the radio one batch at a time — four
    queued Y&T tracks means the next batch adds zero more Y&T. Pass
    ignore_artist_cap=True for strict artist radios (dedup, compilation
    and non-music filters still apply).

    `compilation_seeds` are artist-name fragments whose mention in a
    TITLE marks a compilation/tribute about them ('Best of X', 'X
    covers Y')."""
    out: list[dict] = []
    per_artist: dict[str, int] = {}
    picked_ids: set[str] = set()
    seeds = {s.lower() for s in compilation_seeds if s}
    for t in candidates:
        if len(out) >= n:
            break
        tid = t.get("id") or ""
        if not tid or tid in known_ids or tid in picked_ids:
            continue
        title = t.get("title") or ""
        if is_compilation(title, t.get("duration_s") or 0):
            continue
        if is_not_music(title):
            continue
        artist = (t.get("artist") or "").strip()
        artist_l = artist.lower()
        group = artist_group(artist) or artist_l
        title_l = title.lower()
        if seeds and any(s in title_l and s != artist_l for s in seeds):
            continue   # covers/tributes ABOUT a seed artist, not by them
        norm = normalize_title(title)
        if is_title_duplicate(norm, existing_norms):
            continue
        if group and not ignore_artist_cap:
            queued = (queue_artist_counts or {}).get(group, 0)
            # batch allowance shrinks as the queue fills with the artist:
            # 0 queued -> 2 this batch; 1 -> 2; 2 -> 1; 3+ -> 0
            batch_allowance = max(0, min(max_per_artist,
                                         artist_cap_total - queued))
            if per_artist.get(group, 0) >= batch_allowance:
                continue
            per_artist[group] = per_artist.get(group, 0) + 1
        existing_norms.add(norm)
        picked_ids.add(tid)
        out.append(t)
    return out


def channel_tracks(cfg: Config, handle: str) -> list[dict]:
    url = handle if handle.startswith("http") else f"https://www.youtube.com/{handle}"
    out = _ytdl(cfg, [
        "--flat-playlist", "--skip-download", "--no-warnings", "-q",
        "--print", "%(id)s\t%(title)s\t%(duration)s\t%(thumbnail)s",
        f"{url}/videos",
    ], timeout=180)
    tracks = []
    for line in out.splitlines():
        d = _parse_tab_line(line)
        if d:
            artist, title = split_artist(d.get("title") or "")
            d["artist"], d["title"] = artist, title or d.get("title", "")
            tracks.append(d)
    return tracks


# ---------------- station catalog harvest ----------------

def harvest_stations(cfg: Config) -> list[dict]:
    """Scrape the curated station catalog from youtube.com/music.

    The page ships ytInitialData with the front-page station grid
    (rotates seasonally — merges accumulate over time). Categories are
    derived from titles (the initial data has no section headers).
    """
    html = _fetch_music_page()
    data = _extract_yt_initial_data(html)
    if data is None:
        raise SourceError("could not parse ytInitialData from /music")
    stations = _walk_stations(data)
    for s in stations:
        s["category"] = _categorize(s.get("title") or "")
    # de-dup, keep the first sighting (order = page order = curated)
    seen: set[str] = set()
    out = []
    for s in stations:
        if s["id"] not in seen:
            seen.add(s["id"])
            out.append(s)
    return out


def _fetch_music_page() -> str:
    req = urllib.request.Request(_MUSIC_PAGE, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _extract_yt_initial_data(html: str) -> dict | None:
    m = re.search(r"ytInitialData\s*=\s*(\{.+?\});", html, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except ValueError:
        return None


def _walk_stations(node) -> list[dict]:
    """The /music grid is flat (no section headers in the initial data);
    categories come from _categorize()."""
    out: list[dict] = []
    if isinstance(node, dict):
        station = _station_from_node(node)
        if station:
            out.append(station)
        for value in node.values():
            out += _walk_stations(value)
    elif isinstance(node, list):
        for item in node:
            out += _walk_stations(item)
    return out


def _categorize(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ("christmas", "holiday", "halloween", "summer",
                            "season", "cuffin")):
        return "Seasonal"
    if re.search(r"'?\d0s", t):
        return "Decades"
    if any(k in t for k in ("workout", "pump", "energize", "party",
                            "dance pop")):
        return "Energy"
    if any(k in t for k in ("lofi", "relax", "focus", "sleep", "low key",
                            "cozy", "chill", "evening")):
        return "Chill"
    if any(k in t for k in ("hits", "chart", "today", "released", "now",
                            "hotlist", "short list", "internet")):
        return "Today"
    if any(k in t for k in ("rock", "metal", "punk")):
        return "Rock"
    if any(k in t for k in ("hip hop", "hip-hop", "rap", "trap", "crunk",
                            "gangsta")):
        return "Hip-Hop"
    if any(k in t for k in ("r&b", "soul", "motown", "funk")):
        return "R&B / Soul"
    if any(k in t for k in ("country", "bluegrass")):
        return "Country"
    if any(k in t for k in ("latin", "reggaeton", "urbano", "música")):
        return "Latin"
    if any(k in t for k in ("indie", "pop")):
        return "Pop / Indie"
    if any(k in t for k in ("jazz", "piano")):
        return "Jazz"
    return "More"


def _station_from_node(node: dict) -> dict | None:
    """Modern lockupViewModel station cards (the /music grid)."""
    lockup = node.get("lockupViewModel")
    if isinstance(lockup, dict):
        pid = str(lockup.get("contentId") or "").strip()
        if pid.startswith("RD"):
            md = (lockup.get("metadata") or {}).get("lockupMetadataViewModel") or {}
            title = str((md.get("title") or {}).get("content") or "").strip()
            return {
                "id": pid,
                "title": title or pid,
                "thumbnail": _lockup_thumb(lockup),
                "track_count": _lockup_song_count(lockup),
            }
    return None


def _lockup_thumb(lockup: dict) -> str:
    content_image = (lockup.get("contentImage") or {}).get(
        "collectionThumbnailViewModel") or {}
    primary = content_image.get("primaryThumbnail") or {}
    thumb_vm = primary.get("thumbnailViewModel") or {}
    image = (thumb_vm.get("image") or {}).get("sources") or []
    best, best_w = "", 0
    for s in image:
        if not isinstance(s, dict):
            continue
        w = s.get("width") or 0
        if 100 <= w <= 400 and w > best_w:   # grid-sized
            best, best_w = str(s.get("url") or ""), w
    if not best and image:
        first = image[0] if isinstance(image[0], dict) else {}
        best = str(first.get("url") or "")
    return best


def _lockup_song_count(lockup: dict) -> int | None:
    content_image = (lockup.get("contentImage") or {}).get(
        "collectionThumbnailViewModel") or {}
    primary = content_image.get("primaryThumbnail") or {}
    thumb_vm = primary.get("thumbnailViewModel") or {}
    overlays = thumb_vm.get("overlays") or []
    for o in overlays:
        badges = ((o or {}).get("thumbnailOverlayBadgeViewModel") or {}) \
            .get("thumbnailBadges") or []
        for b in badges:
            text = str(((b or {}).get("thumbnailBadgeViewModel") or {})
                       .get("text") or "")
            m = re.match(r"(\d+)\s+songs?", text)
            if m:
                return int(m.group(1))
    return None


