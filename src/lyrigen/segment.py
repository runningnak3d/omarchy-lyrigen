"""Turn a flat stream of whisper words into lyric lines.

Music-specific guards:
- low-probability words dropped
- pause gaps (>= line_gap_s) break lines, like breath groups
- hard wraps on absurd length/duration
- consecutive duplicate lines collapsed (whisper repetition loops)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lyrigen.config import Config
from lyrigen.engine import Word
from lyrigen.syllables import timed_syllables


@dataclass(slots=True)
class TimedWord:
    text: str
    start: float
    end: float
    # [(syllable_text, start, end)] from character alignments — None or
    # absent means word-level timing only
    syllables: list[tuple[str, float, float]] | None = None


@dataclass(slots=True)
class Line:
    time: float                 # line start (seconds)
    end: float                   # line end (seconds, last word's end)
    text: str
    words: list[TimedWord] = field(default_factory=list)


def _normtext(line: str) -> str:
    return "".join(ch.lower() for ch in line if ch.isalnum() or ch == " ")


def words_to_lines(words: list[Word], cfg: Config) -> list[Line]:
    # 1. Filter improbable words
    kept = [w for w in words if w.probability >= cfg.word_prob_min and w.text.strip()]
    if not kept:
        return []

    # 2. Gap-based + hard-wrap grouping
    lines: list[list[Word]] = []
    current: list[Word] = [kept[0]]
    for prev, w in zip(kept, kept[1:]):
        gap = w.start - prev.end
        run_chars = sum(len(x.text) for x in current)
        run_dur = w.start - current[0].start
        if (gap >= cfg.line_gap_s
                or run_chars >= cfg.max_line_chars
                or run_dur >= cfg.max_line_dur_s):
            lines.append(current)
            current = [w]
        else:
            current.append(w)
    lines.append(current)

    # 3. Collapse consecutive duplicate lines (hallucination loops).
    #    A line identical to the previous two in a row is dropped; legit
    #    chorus repeats are never adjacent 3x in a row.
    result: list[Line] = []
    streak = 0
    last_norm = None
    for group in lines:
        text = " ".join(w.text for w in group).strip()
        norm = _normtext(text)
        if norm == last_norm:
            streak += 1
            if streak >= cfg.dup_line_drop:
                continue
        else:
            streak = 0
        last_norm = norm
        result.append(Line(
            time=group[0].start,
            end=group[-1].end,
            text=text,
            words=[TimedWord(
                w.text, w.start, w.end,
                timed_syllables(w.text, w.chars, w.start, w.end)
                if cfg.syllable_level else None,
            ) for w in group],
        ))
    return result


def insert_gap_lines(lines: list[Line], cfg: Config) -> list[Line]:
    """Insert empty placeholder lines at instrumental gaps >= min_gap_line_s.

    The QML panel lights its gap countdown + beat dots on these."""
    out: list[Line] = []
    for i, line in enumerate(lines):
        if i > 0:
            gap = line.time - lines[i - 1].end
            if gap >= cfg.min_gap_line_s:
                out.append(Line(time=lines[i - 1].end + 0.2, end=line.time, text="", words=[]))
        out.append(line)
    return out
