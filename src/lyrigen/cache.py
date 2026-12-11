"""Disk cache: one enhanced-LRC file per track, keyed artist|title|album
(exactly the key the QML LyricsService computes)."""

from __future__ import annotations

from pathlib import Path

from lyrigen.config import Config
from lyrigen.segment import Line
from lyrigen.lrc import parse_lrc

_SAFE = {"/", "\\", "\0", "\n"}


def cache_key(artist: str, title: str, album: str) -> str:
    key = f"{artist}|{title}|{album}"
    for ch in _SAFE:
        key = key.replace(ch, "_")
    return key.strip()


class LyricsCache:
    def __init__(self, cfg: Config):
        self.dir = Path(cfg.cache_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.lrc"

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def get(self, key: str) -> str | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def get_lines(self, key: str) -> list[Line] | None:
        text = self.get(key)
        if text is None:
            return None
        lines = parse_lrc(text)
        return lines or None

    def put(self, key: str, lrc_text: str) -> Path:
        path = self._path(key)
        tmp = path.with_suffix(".lrc.tmp")
        tmp.write_text(lrc_text, encoding="utf-8")
        tmp.replace(path)
        return path

    def all_keys(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.lrc"))
