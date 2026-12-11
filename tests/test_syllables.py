from lyrigen.syllables import align_word_chars, syllabify, timed_syllables


def test_syllabify_basic():
    assert syllabify("quality") == ["qua", "li", "ty"]
    assert syllabify("table") == ["ta", "ble"]
    assert syllabify("about") == ["a", "bout"]
    assert syllabify("monster") == ["mons", "ter"]
    assert syllabify("never") == ["ne", "ver"]
    assert syllabify("gonna") == ["gon", "na"]


def test_syllabify_no_split():
    assert syllabify("love") == ["love"]      # silent final e
    assert syllabify("time") == ["time"]
    assert syllabify("I") == ["I"]
    assert syllabify("up") == ["up"]
    assert syllabify("the") == ["the"]
    assert syllabify("maybe") == ["maybe"]    # silent-e heuristic (imperfect, accepted)


def test_syllabify_preserves_case_and_punct():
    chunks = syllabify("Quality.")
    assert chunks == ["Qua", "li", "ty."]
    assert "".join(chunks) == "Quality."


def _chars(text, t0):
    """Synthetic char timings: 0.12s per letter, offset t0."""
    out = []
    for i, ch in enumerate(text):
        s = t0 + i * 0.12
        out.append((ch, s, s + 0.10))
    return out


def test_timed_syllables_real():
    chars = _chars("quality", 10.0)
    syls = timed_syllables("quality", chars, 10.0, 10.0 + 7 * 0.12)
    assert syls is not None
    assert [c for c, _, _ in syls] == ["qua", "li", "ty"]
    # first syllable starts at the real 'q' char time
    assert abs(syls[0][1] - 10.0) < 0.01
    # syllables are ordered and non-overlapping
    times = [s for _, s, _ in syls]
    assert times == sorted(times)


def test_timed_syllables_letter_mismatch_returns_none():
    chars = _chars("quality", 10.0)
    assert timed_syllables("quantify", chars, 10.0, 11.0) is None
    assert timed_syllables("quality", None, 10.0, 11.0) is None


def test_timed_syllables_interpolates_untimed():
    # 'li' has no char timing — must be interpolated between qua and ty
    chars = _chars("quality", 10.0)
    chars = [(c, s, e) if not c.lower().startswith("l") else (c, None, None)
             for c, s, e in chars]
    syls = timed_syllables("quality", chars, 10.0, 11.0)
    assert syls is not None
    s_qua, e_qua = syls[0][1], syls[0][2]
    s_li, e_li = syls[1][1], syls[1][2]
    s_ty = syls[2][1]
    assert e_qua <= s_li <= e_li <= s_ty


def test_align_word_chars_carries_casing():
    # whisper heard lowercase; canonical text is capitalized
    chars = _chars("never", 5.0)
    carried = align_word_chars("Never", chars)
    assert carried is not None
    assert carried[0][0] == "N"
    assert carried[0][1] == 5.0
    assert align_word_chars("Nevers", chars) is None
    assert align_word_chars("Never", None) is None


def test_align_word_chars_punctuation_ok():
    chars = _chars("up", 1.0)
    carried = align_word_chars("up.", chars)
    # letters match; '.' rides along untimed
    assert carried is not None
    assert carried[-1][0] == "."
    assert carried[-1][1] is None
