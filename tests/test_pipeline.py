import math

from lyrigen.config import Config
from lyrigen.engine import Word, _coverage_ok, _coverage_score
from lyrigen.segment import insert_gap_lines, words_to_lines
from lyrigen.align import align_to_text


def W(text, start, end, prob=0.9):
    return Word(text, start, end, prob)


CFG = Config()


# ---------------- coverage checks ----------------

def test_coverage_ok_full_song():
    words = [W("a", 0.0, 1.0), W("b", 200.0, 205.0)]
    assert _coverage_ok(words, 240.0)   # 205/240 = 85%


def test_coverage_ok_rejects_stray_word():
    # one stray VAD moment ("Thank you.") on a 4-minute track
    words = [W("thank", 0.5, 0.7), W("you", 0.7, 1.0)]
    assert not _coverage_ok(words, 240.0)   # 1/240


def test_coverage_ok_trusts_short_clips():
    words = [W("a", 0.0, 2.0)]
    assert _coverage_ok(words, 9.0)


def test_coverage_ok_no_words_fails():
    assert not _coverage_ok([], 240.0)


def test_coverage_score_monotonic():
    short = [W("a", 0.0, 10.0)]
    long_ = [W("a", 0.0, 10.0), W("b", 100.0, 200.0)]
    assert _coverage_score(long_, 240.0) > _coverage_score(short, 240.0)


# ---------------- words_to_lines ----------------

def test_gap_splits_lines():
    words = [
        W("never", 0.0, 0.4), W("gonna", 0.4, 0.8), W("give", 0.8, 1.1),
        W("you", 1.1, 1.3), W("up", 1.3, 1.6),
        # 2s instrumental gap
        W("never", 3.6, 4.0), W("gonna", 4.0, 4.4), W("let", 4.4, 4.7),
        W("you", 4.7, 4.9), W("down", 4.9, 5.3),
    ]
    lines = words_to_lines(words, CFG)
    assert len(lines) == 2
    assert lines[0].text == "never gonna give you up"
    assert lines[1].time == 3.6
    assert lines[1].end == 5.3


def test_low_probability_words_dropped():
    words = [W("hello", 0.0, 0.4, 0.9), W("world", 0.4, 0.9, 0.1)]
    lines = words_to_lines(words, CFG)
    assert len(lines) == 1
    assert lines[0].text == "hello"


def test_consecutive_duplicate_lines_collapsed():
    # whisper repetition loop: same line 5 times in a row
    # (words within a line are contiguous; 0.7s gap separates the lines)
    words = []
    t = 0.0
    for _ in range(5):
        words.append(W("same", t, t + 0.4))
        words.append(W("line", t + 0.4, t + 0.8))
        t += 1.5
    lines = words_to_lines(words, CFG)
    # dup_line_drop=2: first two survive, rest dropped
    assert len(lines) == 2
    assert lines[0].text == "same line"


def test_gap_lines_inserted_for_long_pauses():
    words = [W("a", 0.0, 0.5), W("b", 10.0, 10.5)]
    lines = words_to_lines(words, CFG)
    out = insert_gap_lines(lines, CFG)
    assert len(out) == 3
    assert out[1].text == ""  # the placeholder
    assert out[1].time > 0.5


# ---------------- align_to_text ----------------

def test_align_exact_text():
    words = [
        W("never", 10.0, 10.4), W("gonna", 10.4, 10.8), W("give", 10.8, 11.1),
        W("you", 11.1, 11.3), W("up", 11.3, 11.6),
    ]
    text = ["Never gonna give you up"]
    lines = align_to_text(words, text, CFG)
    assert lines is not None
    assert lines[0].text == "Never gonna give you up"  # official casing kept
    assert lines[0].words[0].start == 10.0
    assert lines[0].words[0].end == 10.4
    assert lines[0].words[2].start == 10.8


def test_align_with_missing_word_interpolates():
    # whisper missed "gonna"
    words = [W("never", 10.0, 10.4), W("give", 10.8, 11.1), W("you", 11.1, 11.3)]
    text = ["Never gonna give you"]
    lines = align_to_text(words, text, CFG)
    assert lines is not None
    ws = lines[0].words
    assert ws[1].text == "gonna"
    # interpolated strictly between anchors
    assert ws[0].end <= ws[1].start <= ws[1].end <= ws[2].start
    assert not math.isnan(ws[1].start)


def test_align_unanchored_line_distributed():
    # line 2 has no anchors at all (whisper skipped it)
    words = [W("first", 5.0, 5.3), W("line", 5.3, 5.5),
             W("third", 20.0, 20.3), W("line", 20.3, 20.5)]
    text = ["First line", "Unseen", "Third line"]
    lines = align_to_text(words, text, CFG)
    assert lines is not None
    assert len(lines) == 3
    assert lines[0].time == 5.0
    assert lines[2].time == 20.0
    # middle line lives strictly between
    assert 5.5 <= lines[1].time < 20.0


def test_align_poor_ratio_returns_none():
    # known text has nothing in common with the audio
    words = [W("alpha", 0.0, 0.5), W("beta", 0.6, 1.0)]
    text = ["Zulu xray yankee whiskey victor uniform"]
    assert align_to_text(words, text, CFG) is None


def test_align_punctuation_normalized():
    words = [W("its", 0.0, 0.3), W("a", 0.3, 0.5), W("test", 0.5, 0.9)]
    text = ["It's a test!"]
    lines = align_to_text(words, text, CFG)
    assert lines is not None
    assert lines[0].words[0].text == "It's"
    assert lines[0].time == 0.0
