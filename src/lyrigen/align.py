"""Forced alignment of known lyrics text onto whisper's word timings.

Given the official lyrics (e.g. LRCLIB plain text) and whisper's detected
words (text + start/end), produce lines carrying the OFFICIAL text with
REAL measured timings:

1. Token-level sequence alignment (difflib matching blocks) between the
   known-token stream and the whisper-token stream.
2. Matched tokens anchor exact whisper times onto known words.
3. Unmatched known words interpolate proportionally (char length) between
   surrounding anchors — anchored on both sides, unlike the QML estimator.
4. Known lines with no anchors at all are distributed into the gap between
   their anchored neighbors.
5. If the overall match ratio is too poor (instrumental, wrong language,
   different version), return None and the caller keeps whisper's own
   segmentation.
"""

from __future__ import annotations

import difflib
import math

from lyrigen.config import Config
from lyrigen.engine import Word, _normalize
from lyrigen.segment import Line, TimedWord
from lyrigen.syllables import align_word_chars, timed_syllables


def _is_real(value: float) -> bool:
    return not math.isnan(value)


def align_to_text(
    words: list[Word], text_lines: list[str], cfg: Config
) -> list[Line] | None:
    known_lines = [ln.strip() for ln in text_lines if ln.strip()]
    if not known_lines or not words:
        return None

    # ---- Flatten the known text into a token stream with lineage ----
    known_tokens: list[str] = []
    line_of_token: list[int] = []
    for li, ln in enumerate(known_lines):
        for tok in ln.split():
            if tok.strip():
                known_tokens.append(_normalize(tok))
                line_of_token.append(li)

    whisper_norms = [w.norm for w in words]

    # ---- Exact token alignment ----
    matcher = difflib.SequenceMatcher(
        None, known_tokens, whisper_norms, autojunk=False
    )
    blocks = matcher.get_matching_blocks()
    matched = sum(b.size for b in blocks)
    k_to_w: dict[int, int] = {}
    for block in blocks:
        for off in range(block.size):
            k_to_w[block.a + off] = block.b + off

    ratio = matched / max(1, len(known_tokens))
    if ratio < cfg.align_ratio_min or not k_to_w:
        return None

    # ---- Per-line timed words (NaN where unanchored) ----
    offsets: dict[int, int] = {}
    for gi, li in enumerate(line_of_token):
        offsets.setdefault(li, gi)

    entries: list[tuple[int, str, list[TimedWord], bool]] = []
    # (line_idx, text, timed_words, anchored?)
    for li, ln in enumerate(known_lines):
        word_texts = ln.split()
        timed: list[TimedWord] = []
        for pos, wt in enumerate(word_texts):
            gi = offsets[li] + pos
            if gi in k_to_w:
                w = words[k_to_w[gi]]
                syls = None
                if cfg.syllable_level:
                    # carry the whisper word's char timings onto the
                    # canonical spelling, then split into timed syllables
                    carried = align_word_chars(wt, w.chars)
                    if carried:
                        syls = timed_syllables(wt, carried, w.start, w.end)
                timed.append(TimedWord(wt, w.start, w.end, syls))
            else:
                timed.append(TimedWord(wt, math.nan, math.nan))
        _interpolate_nans(timed)
        anchored = any(_is_real(t.start) for t in timed)
        if anchored:
            _fill_line_bounds(timed)
        entries.append((li, ln, timed, anchored))

    # ---- Distribute fully-unanchored lines between anchored neighbors ----
    _distribute_unanchored(entries, words)

    out = []
    for _li, ln, timed, _anchored in entries:
        valid = [t for t in timed if _is_real(t.start)]
        if not valid:
            continue  # pathological; drop rather than mislead
        out.append(Line(
            time=valid[0].start,
            end=valid[-1].end,
            text=ln,
            words=timed,
        ))
    out.sort(key=lambda l: l.time)
    return out or None


def _interpolate_nans(timed: list[TimedWord]) -> None:
    """Give NaN words plausible times from their real neighbors
    (char-length proportional). Safe no-op if nothing is real."""
    n = len(timed)
    real = [i for i, t in enumerate(timed) if _is_real(t.start)]
    if not real:
        return

    first, last = real[0], real[-1]
    for i in range(first):
        timed[i].start = timed[i].end = max(
            0.0, timed[first].start - 0.3 * (first - i)
        )
    for i in range(last + 1, n):
        timed[i].start = timed[i].end = timed[last].end + 0.3 * (i - last)

    i = first + 1
    while i < last:
        if _is_real(timed[i].start):
            i += 1
            continue
        j = i
        while j < last and not _is_real(timed[j].start):
            j += 1
        left, right = timed[i - 1], timed[j]
        span = max(0.05, right.start - left.end)
        chars = sum(len(timed[k].text) for k in range(i, j)) or 1
        cursor = left.end
        for k in range(i, j):
            dur = span * (len(timed[k].text) / chars)
            timed[k].start = cursor
            timed[k].end = cursor + dur
            cursor = timed[k].end
        i = j


def _fill_line_bounds(timed: list[TimedWord]) -> None:
    """Ensure line's last word end doesn't overlap the next line start
    handled later; here just extend trailing words to a sane floor."""
    real = [t for t in timed if _is_real(t.start)]
    if not real:
        return
    if real[-1].end <= real[-1].start:
        real[-1].end = real[-1].start + 0.15


def _distribute_unanchored(
    entries: list[tuple[int, str, list[TimedWord], bool]], words: list[Word]
) -> None:
    """Lines with zero anchors: spread them across the gap between the
    previous anchored line's end and the next anchored line's start,
    proportional to their char counts."""
    n = len(entries)
    anchored_idx = [i for i, e in enumerate(entries) if e[3]]
    if not anchored_idx:
        return

    audio_start = words[0].start
    audio_end = words[-1].end

    def bounds_for(run: list[int]) -> tuple[float, float]:
        prev_i = run[0] - 1
        next_i = run[-1] + 1
        start = (
            _last_end(entries[prev_i]) if prev_i >= 0 and entries[prev_i][3]
            else (audio_start if prev_i < 0 else audio_end)
        )
        end = (
            entries[next_i][2][0].start if next_i < n and entries[next_i][3]
            else (audio_end if next_i >= n else audio_start)
        )
        # unanchored neighbor lines (non-run) shouldn't happen: runs are maximal
        if end <= start:
            end = start + 0.3 * len(run)
        return start, end

    i = 0
    while i < n:
        if entries[i][3]:
            i += 1
            continue
        run = [i]
        while i + len(run) < n and not entries[i + len(run)][3]:
            run.append(i + len(run))
        start, end = bounds_for(run)
        span = max(0.3, (end - start))
        total_chars = (
            sum(len(w.text) for r in run for w in entries[r][2]) or 1
        )
        cursor = start
        for r in run:
            timed = entries[r][2]
            line_chars = sum(len(w.text) for w in timed) or 1
            for t in timed:
                dur = span * (len(t.text) / total_chars)
                t.start = cursor
                t.end = cursor + dur
                cursor = t.end
            # keep line boundaries aligned to word starts
            entries[r] = (entries[r][0], entries[r][1], timed, True)
        i = run[-1] + 1


def _last_end(entry: tuple[int, str, list[TimedWord], bool]) -> float:
    real = [t for t in entry[2] if _is_real(t.start)]
    return real[-1].end if real else 0.0
