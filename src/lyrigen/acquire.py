"""Audio acquisition: resolve a source (local file, URL, or MPRIS) to a
local audio path, downloading via yt-dlp when needed."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from lyrigen.config import Config


class AcquireError(RuntimeError):
    pass


@dataclass(slots=True)
class Track:
    """Identity of the track being baked — the cache key parts."""

    artist: str = ""
    title: str = ""
    album: str = ""


def mpris_track(player: str | None = None) -> tuple[Track, str]:
    """Read the current track + its media URL from MPRIS via playerctl.

    Returns (track, url). url may be "" when the player does not expose
    xesam:url (e.g. some Firefox versions)."""
    if shutil.which("playerctl") is None:
        raise AcquireError("playerctl not installed")

    args = ["playerctl", "metadata"]
    if player:
        args.append("-p")
        args.append(player)
    fields = {
        "artist": "xesam:artist",
        "title": "xesam:title",
        "album": "xesam:album",
        "url": "xesam:url",
    }
    values: dict[str, str] = {}
    for key, mpris_field in fields.items():
        proc = subprocess.run(
            args + [mpris_field], capture_output=True, text=True, timeout=10
        )
        values[key] = proc.stdout.strip() if proc.returncode == 0 else ""
    return Track(values["artist"], values["title"], values["album"]), values["url"]


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "yt://")) or source.startswith("file://")


def resolve(source: str, cfg: Config) -> tuple[str, bool]:
    """Resolve a source to (local audio file path, is_temp_download).

    - file paths pass through (existence checked) — never deleted
    - file:// URIs are decoded — never deleted
    - http(s) URLs download via yt-dlp (bestaudio) into a temp dir —
      the caller owns the dir and should delete it when done
    """
    if source.startswith("file://"):
        source = urllib.parse.unquote(urllib.parse.urlparse(source).path)
    if not is_url(source):
        path = Path(source).expanduser()
        if not path.exists():
            raise AcquireError(f"file not found: {source}")
        return str(path), False

    if shutil.which(cfg.yt_dlp) is None:
        raise AcquireError(f"{cfg.yt_dlp} not found — needed for URL sources")

    outdir = tempfile.mkdtemp(prefix="lyrigen-dl-")
    outtmpl = str(Path(outdir) / "audio.%(ext)s")
    proc = subprocess.run(
        [cfg.yt_dlp,
         "-f", "bestaudio[ext=m4a]/bestaudio/best",
         "--no-playlist", "--no-warnings", "-q",
         "-o", outtmpl, source],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        shutil.rmtree(outdir, ignore_errors=True)
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise AcquireError("yt-dlp failed: " + (detail[-1] if detail else "unknown error"))
    files = [p for p in Path(outdir).iterdir() if p.is_file()]
    if not files:
        shutil.rmtree(outdir, ignore_errors=True)
        raise AcquireError("yt-dlp produced no output file")
    return str(files[0]), True
