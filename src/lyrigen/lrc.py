"""Enhanced LRC writing and parsing.

Format emitted (and parsed back):
    [ti:title]
    [ar:artist]
    ...
    [00:14.32]<00:14.32>Never <00:14.55>gonna <00:14.87>give <00:15.02>you <00:15.31>up

The `<mm:ss.xx>` inline tags are the A2 word-level extension. Empty lines
like `[01:23.45]` (no text) mark instrumental gaps for the panel's gap
countdown.
"""

from __future__ import annotations

import re

from lyrigen.segment import Line, TimedWord

_TAG_RE = re.compile(r"^\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")
_WORD_RE = re.compile(r"<(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?>")


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:d}:{secs:06.3f}"


def _fmt_tag(seconds: float) -> str:
    """mm:ss.cc (centiseconds), the LRC convention."""
    total_cs = int(round(max(0.0, seconds) * 100))
    mins, rem = divmod(total_cs, 6000)
    secs, cs = divmod(rem, 100)
    return f"{mins:02d}:{secs:02d}.{cs:02d}"


def format_lrc(
    lines: list[Line],
    *,
    title: str = "",
    artist: str = "",
    album: str = "",
    length: float | None = None,
    word_level: bool = True,
) -> str:
    out: list[str] = []
    if title:
        out.append(f"[ti:{title}]")
    if artist:
        out.append(f"[ar:{artist}]")
    if album:
        out.append(f"[al:{album}]")
    out.append("[re:lyrigen]")
    if length and length > 0:
        out.append(f"[length:{_fmt_time(length)}]")
    out.append("")

    for line in lines:
        stamp = f"[{_fmt_tag(line.time)}]"
        if not line.words or not word_level:
            out.append(f"{stamp}{line.text}")
            continue
        parts = [stamp]
        for w in line.words:
            if w.syllables:
                # syllable-level: one tag per syllable, hyphenated the
                # way lyric sheets write it (qua- li- ty)
                last = len(w.syllables) - 1
                for si, (chunk, s, e) in enumerate(w.syllables):
                    hyphen = "-" if si < last else ""
                    parts.append(f"<{_fmt_tag(s)}>{chunk}{hyphen} ")
            else:
                parts.append(f"<{_fmt_tag(w.start)}>{w.text} ")
        out.append("".join(parts).rstrip())
    return "\n".join(out) + "\n"


def parse_lrc(text: str) -> list[Line]:
    """Parse LRC (with or without word tags) into Lines with words."""
    lines: list[Line] = []
    for raw in text.splitlines():
        m = _TAG_RE.match(raw)
        if not m:
            continue
        time = _tag_to_seconds(m)
        rest = raw[m.end():]

        words: list[TimedWord] = []
        cursor = 0.0
        has_word_tags = False
        # Walk word tags; text between tags is the word's text
        last_end = m.end()
        for wm in _WORD_RE.finditer(rest):
            has_word_tags = True
            word_text = rest[last_end:wm.start()]
            last_end = wm.end()
            t = _tag_to_seconds(wm)
            stripped = word_text.strip()
            if stripped:
                for piece in stripped.split():
                    words.append(TimedWord(piece, cursor, t))
                cursor = t
            else:
                cursor = t
        tail = rest[last_end:].strip()
        if tail and has_word_tags:
            for piece in tail.split():
                words.append(TimedWord(piece, cursor, cursor + 0.2))

        # Plain LRC (no <word> tags): leave words empty so the panel
        # falls back to its proportional estimator instead of fake times.
        if not has_word_tags:
            words = []

        # strip word tags for the plain text
        plain_text = _WORD_RE.sub("", rest).strip()
        plain_text = re.sub(r"\s+", " ", plain_text)
        lines.append(Line(
            time=time,
            end=words[-1].end if words else time,
            text=plain_text,
            words=words,
        ))
    # sort by time (LRCs are usually sorted already, but be safe)
    lines.sort(key=lambda l: l.time)
    return lines


def _tag_to_seconds(m: re.Match) -> float:
    mins = int(m.group(1))
    secs = int(m.group(2))
    frac = m.group(3)
    frac_s = float("0." + frac) if frac else 0.0
    return mins * 60 + secs + frac_s


def plain_text_from_lrc(text: str) -> str:
    """Strip tags/timestamps from an LRC — the official lyric text."""
    out = []
    for raw in text.splitlines():
        m = _TAG_RE.match(raw)
        if not m:
            continue
        stripped = _WORD_RE.sub("", raw[m.end():]).strip()
        if stripped:
            out.append(stripped)
    return "\n".join(out)
