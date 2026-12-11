"""Syllable splitting and timed-syllable construction.

Karaoke-grade syllabification: not linguistically perfect, but chunked
the way lyric sheets hyphenate (qua-li-ty, ta-ble) with REAL per-
syllable timings from wav2vec2 character alignments. Untimed syllables
interpolate between timed neighbors inside the word's span — still far
tighter than whole-line proportional estimation.

Rules (heuristic):
- vowel groups define syllable nuclei; the split lands one consonant
  before the next vowel group (VCV -> V|CV, VCCV -> VC|CV)
- a final lone 'e' is silent (love, time) unless preceded by 'l'
  (table, little) — English orthography being what it is
- 'y' counts as a vowel except word-initially
"""

from __future__ import annotations

_VOWELS = set("aeiou")


def _is_vowel(ch: str, index: int) -> bool:
    return ch in _VOWELS or (ch == "y" and index > 0)


def syllabify(word: str) -> list[str]:
    """Split a word into syllable chunks, preserving original chars.
    Returns [word] when no split applies."""
    n = len(word)
    if n <= 2:
        return [word]
    lower = [c.lower() for c in word]

    # vowel groups as [start, end) runs
    groups: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if _is_vowel(lower[i], i):
            j = i
            while j < n and _is_vowel(lower[j], j):
                j += 1
            groups.append((i, j))
            i = j
        else:
            i += 1
    if not groups:
        return [word]

    # silent final lone 'e' (love, time) — but "-le" is a syllable (table)
    if (
        len(groups) > 1
        and groups[-1] == (n - 1, n)
        and lower[n - 1] == "e"
        and lower[n - 2] != "l"
    ):
        groups.pop()

    if len(groups) <= 1:
        return [word]

    # Cut one consonant before each following vowel group — except the
    # "-le" ending, where the l joins the e (ta|ble, lit|tle).
    cuts: list[int] = []
    for g1, g2 in zip(groups, groups[1:]):
        is_le_ending = (
            g2 == (n - 1, n) and lower[n - 1] == "e" and lower[n - 2] == "l"
        )
        cut = (g2[0] - 2) if is_le_ending else (g2[0] - 1)
        if cut > 0:
            cuts.append(cut)
    cuts = sorted(set(cuts))
    if not cuts:
        return [word]
    bounds = [0, *cuts, n]
    return [word[a:b] for a, b in zip(bounds, bounds[1:])]


def timed_syllables(
    word_text: str,
    chars: list[tuple[str, float | None, float | None]] | None,
    word_start: float,
    word_end: float,
) -> list[tuple[str, float, float]] | None:
    """Syllables of word_text with real timings from character alignments.

    chars: per-letter (letter, start, end) records for this word —
    None timings allowed. Returns None when the letter sequences don't
    match (can't trust the mapping) or nothing is timed.
    """
    chunks = syllabify(word_text)
    if len(chunks) <= 1 or not chars:
        return None

    # The full letter sequence (timed or not) must match the word's —
    # individual letters may lack timings; they interpolate later.
    letters = [(c, s, e) for c, s, e in chars if c.isalpha()]
    word_letters = [c for c in word_text if c.isalpha()]
    if (
        len(letters) != len(word_letters)
        or [c.lower() for c, _, _ in letters] != [c.lower() for c in word_letters]
    ):
        return None

    # walk chunks, collecting each chunk's letter timings
    out: list[tuple[str, float | None, float | None]] = []
    li = 0  # index into letters
    for chunk in chunks:
        starts, ends = [], []
        for _ in [c for c in chunk if c.isalpha()]:
            _, s, e = letters[li]
            if s is not None:
                starts.append(s)
                ends.append(e)
            li += 1
        if starts:
            out.append((chunk, min(starts), max(ends)))
        else:
            out.append((chunk, None, None))
    if not any(s is not None for _, s, _ in out):
        return None

    # interpolate untimed chunks between timed neighbors (proportional
    # to chunk length) — anchored inside the real word span
    result: list[tuple[str, float, float]] = []
    floor = word_start
    for idx, (chunk, s, e) in enumerate(out):
        if s is None:
            nxt = next(((cs, ce) for cs, ce in
                        ((o[1], o[2]) for o in out[idx + 1:]) if cs is not None),
                       None)
            limit = nxt[0] if nxt else word_end
            span = max(0.05, limit - floor)
            total = sum(len(c) for c, _, _ in out) or 1
            dur = span * (len(chunk) / total)
            s, e = floor, floor + dur
        s = max(s, word_start)
        e = min(max(e, s + 0.03), word_end if word_end > s else s + 0.03)
        result.append((chunk, s, e))
        floor = e
    return result


def align_word_chars(
    known_text: str,
    whisper_chars: list[tuple[str, float | None, float | None]] | None,
) -> list[tuple[str, float | None, float | None]] | None:
    """Carry a whisper word's letter timings onto the known (canonical)
    word text when the letter sequences match (case/punct-insensitive)."""
    if not whisper_chars:
        return None
    timed = [(c, s, e) for c, s, e in whisper_chars if c.isalpha()]
    known = [c for c in known_text if c.isalpha()]
    if len(timed) != len(known):
        return None
    if [c.lower() for c, _, _ in timed] != [c.lower() for c in known]:
        return None
    # rebuild with the canonical casing, same timings
    out: list[tuple[str, float, float]] = []
    ki = 0
    for c in known_text:
        if c.isalpha():
            _, s, e = timed[ki]
            out.append((c, s, e))
            ki += 1
        else:
            out.append((c, None, None))
    return out
