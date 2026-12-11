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


def test_syllable_level_roundtrip():
    line = Line(
        time=10.0, end=12.0, text="qua li ty",
        words=[
            TimedWord("quality", 10.0, 10.9, syllables=[
                ("qua", 10.0, 10.35), ("li", 10.35, 10.6), ("ty", 10.6, 10.9),
            ]),
        ],
    )
    text = format_lrc([line])
    # hyphenated the way lyric sheets write it, one tag per syllable
    assert "[00:10.00]<00:10.00>qua- <00:10.35>li- <00:10.60>ty" in text

    back = parse_lrc(text)
    assert len(back) == 1
    # parser sees three tokens (the panel highlights per token)
    assert [w.text for w in back[0].words] == ["qua-", "li-", "ty"]
    assert abs(back[0].words[0].start - 10.0) < 0.02
    assert abs(back[0].words[1].start - 10.35) < 0.02
    # plain text reads as the hyphenated word
    assert back[0].text == "qua- li- ty"
