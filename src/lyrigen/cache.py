"""Disk cache: one enhanced-LRC file per track, keyed artist|title|album
(exactly the key the QML LyricsService computes)."""

from __future__ import annotations

import shutil
from pathlib import Path

from lyrigen.config import Config, DEFAULT_CACHE_DIR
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
        self._migrate_legacy()

    def _migrate_legacy(self) -> None:
        """One-time move from the old ~/.cache/lyrigen default: baked LRCs
        are state, and ~/.cache is disposable by convention. Only runs
        for the default location — custom cache_dir configs are left
        strictly alone."""
        from lyrigen.config import LEGACY_CACHE_DIR

        if self.dir != DEFAULT_CACHE_DIR:
            return
        if not LEGACY_CACHE_DIR.is_dir() or LEGACY_CACHE_DIR == self.dir:
            return
        moved = 0
        for f in LEGACY_CACHE_DIR.glob("*.lrc"):
            dest = self.dir / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
                moved += 1
        if moved:
            print(f"[lyrigen] migrated {moved} LRCs: "
                  f"{LEGACY_CACHE_DIR} -> {self.dir}")
        try:
            LEGACY_CACHE_DIR.rmdir()
        except OSError:
            pass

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
