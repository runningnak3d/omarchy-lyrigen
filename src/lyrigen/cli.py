"""lyrigen CLI.

  lyrigen transcribe <file|url> [--text FILE] [--out FILE] [options]
  lyrigen bake --artist --title [--album] <file|url> [--text FILE]
  lyrigen mpris [player]          — what MPRIS currently sees (debugging)
  lyrigen serve [--port]          — run the local API daemon
  lyrigen cache list|show|clear
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lyrigen import __version__
from lyrigen.acquire import mpris_track
from lyrigen.baker import Baker, BakeJob
from lyrigen.cache import cache_key
from lyrigen.config import Config


def _common_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engine", default=None, choices=["faster-whisper", "whisperx"])
    p.add_argument("--model", default=None, help="whisper model (default small)")
    p.add_argument("--device", default=None, help="cpu | cuda")
    p.add_argument("--compute-type", default=None, help="int8, int8_float16, ...")
    p.add_argument("--separate", action="store_true", default=None,
                   help="demucs vocal isolation before transcription")


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    for field in ("engine", "model", "device", "compute_type", "separate"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(cfg, field, value)
    return cfg


def cmd_transcribe(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(Config.load(), args)
    text = None
    if args.text:
        text = Path(args.text).read_text(encoding="utf-8")
    baker = Baker(cfg)
    job = BakeJob(
        key="cli",
        artist=args.artist or "",
        title=args.title or "",
        album=args.album or "",
        source=args.source,
        text=text,
    )
    print(f"[lyrigen] transcribing {args.source} (model={cfg.model}, "
          f"align={'yes' if text else 'segment'})", file=sys.stderr)
    result = baker.bake(job, word_level=not args.no_words, cache_result=False)
    if not result.ok:
        print(f"[lyrigen] FAILED: {result.error}", file=sys.stderr)
        return 1
    print(f"[lyrigen] {result.word_count} words in {result.seconds:.1f}s",
          file=sys.stderr)
    if args.out:
        Path(args.out).write_text(result.lrc, encoding="utf-8")
        print(f"[lyrigen] wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(result.lrc)
    return 0


def cmd_bake(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(Config.load(), args)
    text = None
    if args.text:
        text = Path(args.text).read_text(encoding="utf-8")
    baker = Baker(cfg)
    job = BakeJob(
        key=cache_key(args.artist, args.title, args.album or ""),
        artist=args.artist, title=args.title, album=args.album or "",
        source=args.source, text=text,
    )
    print(f"[lyrigen] baking {job.key}", file=sys.stderr)
    result = baker.bake(job)
    if not result.ok:
        print(f"[lyrigen] FAILED: {result.error}", file=sys.stderr)
        return 1
    path = baker.cache.put(job.key, result.lrc)
    print(f"[lyrigen] {result.word_count} words in {result.seconds:.1f}s -> {path}",
          file=sys.stderr)
    return 0


def cmd_mpris(args: argparse.Namespace) -> int:
    try:
        track, url = mpris_track(args.player)
    except Exception as exc:  # noqa: BLE001 — report anything
        print(f"[lyrigen] MPRIS error: {exc}", file=sys.stderr)
        return 1
    print(f"artist: {track.artist!r}")
    print(f"title:  {track.title!r}")
    print(f"album:  {track.album!r}")
    print(f"url:    {url!r}")
    if not url:
        print("-> no xesam:url exposed by this player", file=sys.stderr)
        return 2
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from lyrigen.daemon import serve

    cfg = Config.load()
    if args.port:
        cfg.port = args.port
    serve(cfg)
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    cfg = Config.load()
    from lyrigen.cache import LyricsCache

    cache = LyricsCache(cfg)
    if args.action == "list":
        for key in cache.all_keys():
            print(key)
        return 0
    if args.action == "show":
        key = args.key if args.key else None
        if key:
            text = cache.get(key)
            if text is None:
                print(f"[lyrigen] no cache entry: {key}", file=sys.stderr)
                return 1
            sys.stdout.write(text)
            return 0
        for key in cache.all_keys():
            print(key)
        return 0
    if args.action == "clear":
        import shutil

        if cache.dir.exists():
            shutil.rmtree(cache.dir)
        cache.dir.mkdir(parents=True, exist_ok=True)
        print("[lyrigen] cache cleared", file=sys.stderr)
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyrigen",
        description="Local word-level lyrics generation (enhanced LRC).",
    )
    parser.add_argument("--version", action="version",
                        version=f"lyrigen {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("transcribe", help="source -> LRC on stdout")
    p.add_argument("source", help="audio file, file:// URI, or URL")
    p.add_argument("--text", help="lyrics text file for forced alignment")
    p.add_argument("--out", help="write LRC here instead of stdout")
    p.add_argument("--artist", default="")
    p.add_argument("--title", default="")
    p.add_argument("--album", default="")
    p.add_argument("--no-words", action="store_true",
                   help="line-level timestamps only")
    _common_engine_args(p)
    p.set_defaults(fn=cmd_transcribe)

    p = sub.add_parser("bake", help="source -> enhanced LRC in the cache")
    p.add_argument("source")
    p.add_argument("--artist", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--album", default="")
    p.add_argument("--text", help="lyrics text file for forced alignment")
    _common_engine_args(p)
    p.set_defaults(fn=cmd_bake)

    p = sub.add_parser("mpris", help="show current MPRIS track + url")
    p.add_argument("player", nargs="?", default=None)
    p.set_defaults(fn=cmd_mpris)

    p = sub.add_parser("serve", help="run the local lyrics daemon")
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("cache", help="cache utilities")
    p.add_argument("action", choices=["list", "show", "clear"])
    p.add_argument("key", nargs="?", default=None)
    p.set_defaults(fn=cmd_cache)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.fn(args))
