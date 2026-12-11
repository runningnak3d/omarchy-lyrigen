from lyrigen.segment import Line, TimedWord
from lyrigen.lrc import format_lrc, parse_lrc, plain_text_from_lrc


def _line(t, text, words=None):
    return Line(time=t, end=t + 2, text=text, words=words or [])


def test_roundtrip_word_tags():
    line = Line(
        time=14.32, end=16.1, text="never gonna give you up",
        words=[
            TimedWord("never", 14.32, 14.55),
            TimedWord("gonna", 14.55, 14.87),
            TimedWord("give", 14.87, 15.02),
            TimedWord("you", 15.02, 15.20),
            TimedWord("up", 15.20, 15.40),
        ],
    )
    text = format_lrc([line], title="T", artist="A", length=200.0)
    assert "[ti:T]" in text
    assert "[00:14.32]<00:14.32>never <00:14.55>gonna <00:14.87>give" in text

    back = parse_lrc(text)
    assert len(back) == 1
    assert back[0].text == "never gonna give you up"
    assert len(back[0].words) == 5
    assert abs(back[0].words[0].start - 14.32) < 0.02
    assert abs(back[0].words[1].start - 14.55) < 0.02
    assert abs(back[0].words[0].end - 14.55) < 0.02  # end = next word start


def test_parse_plain_lrc_no_words():
    text = "[00:14.32]Never gonna give you up\n[00:17.80]Never gonna let you down\n"
    lines = parse_lrc(text)
    assert len(lines) == 2
    assert lines[0].text == "Never gonna give you up"
    assert lines[0].words == []


def test_gap_lines_roundtrip():
    gap = Line(time=30.0, end=34.0, text="", words=[])
    sung = Line(time=34.2, end=36.0, text="back to singing")
    text = format_lrc([gap, sung])
    back = parse_lrc(text)
    assert len(back) == 2
    assert back[0].text == ""
    assert back[0].time == 30.0
    assert back[1].text == "back to singing"


def test_plain_text_from_lrc_strips_enhanced():
    text = "[00:14.32]<00:14.32>never <00:14.55>gonna\n[00:17.80]<00:17.80>let <00:17.90>you\n"
    plain = plain_text_from_lrc(text)
    assert plain == "never gonna\nlet you"
