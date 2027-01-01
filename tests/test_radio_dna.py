"""Radio DNA: year extraction + the variety quota picker."""

from lyrigen import sources


def t(i, title, artist="", dur=200):
    return {"id": i, "title": title, "artist": artist, "duration_s": dur}


def test_track_year():
    assert sources.track_year("Song (1977)") == 1977
    assert sources.track_year("Song (2004 Remaster)") == 2004
    assert sources.track_year("Live in 1984 (Official Video)") == 1984
    assert sources.track_year("No Year Here") is None
    assert sources.track_year("") is None
    # outside the plausible music range: not a year
    assert sources.track_year("Back in 1899") is None


def test_quota_pick_artist_cap():
    cands = [t(f"id{i}", f"Song {i}", "Same Artist") for i in range(5)]
    cands += [t("o1", "Other Song", "Other Artist"),
              t("o2", "Other Song 2", "Other Artist"),
              t("o3", "Other Song 3", "Third Artist")]
    out = sources.quota_pick(cands, 3, set(), set(), max_per_artist=2)
    artists = [x["artist"] for x in out]
    assert artists.count("Same Artist") <= 2
    assert len(out) == 3


def test_quota_pick_dedups_titles_and_ids():
    cands = [t("a", "Dreams"), t("b", "Dreams (Official Video)"),
             t("c", "Totally Different"), t("a", "Dreams again")]
    out = sources.quota_pick(cands, 4, set(), set())
    assert [x["id"] for x in out] == ["a", "c"]


def test_quota_pick_known_and_compilation():
    cands = [t("k1", "Known Song"),
             t("c1", "Greatest Hits (Full Album)", dur=5000),
             t("mix", "90s Rock Mega Mix"),
             t("long", "Some Mix", dur=3600),
             t("ok", "Fine Song")]
    out = sources.quota_pick(cands, 5, {"k1"}, set())
    assert [x["id"] for x in out] == ["ok"]


def test_quota_pick_tribute_filter():
    cands = [t("cov", "Shoegaze Band Covers Fleetwood Mac On The Beach",
               "Some Band"),
             t("ok", "Real Song", "Some Band")]
    out = sources.quota_pick(cands, 2, set(), set(),
                             compilation_seeds=("fleetwood mac",))
    assert [x["id"] for x in out] == ["ok"]


def test_quota_pick_short_titles_are_junk():
    cands = [t("x", ""), t("y", "ab"), t("ok", "Real Song")]
    out = sources.quota_pick(cands, 3, set(), set())
    assert [x["id"] for x in out] == ["ok"]


def test_quota_pick_exhausts_pool():
    cands = [t("only", "Only Song", "One Artist")]
    out = sources.quota_pick(cands, 5, set(), set(), max_per_artist=2)
    assert [x["id"] for x in out] == ["only"]


def test_artist_group_duo_counts_with_primary():
    assert sources.artist_group("Billy Joel & Paul McCartney") == "billy joel"
    assert sources.artist_group("Ella Langley feat. Somebody") == "ella langley"
    assert sources.artist_group("Simon & Garfunkel") == "simon"  # errs to variety
    assert sources.artist_group("") == ""
    assert sources.artist_group("Solo Artist") == "solo artist"


def test_quota_pick_groups_duo_with_primary():
    cands = [t("b1", "Piano Man", "Billy Joel"),
             t("b2", "Vienna", "Billy Joel"),
             t("d1", "Let It Be (Live at Shea)", "Billy Joel & Paul McCartney"),
             t("x1", "Some Other Song", "Other Artist")]
    out = sources.quota_pick(cands, 4, set(), set(), max_per_artist=2)
    # Billy Joel and the duo share a group: cap 2 total across both
    bjs = [x for x in out if "billy joel" in x["artist"].lower()]
    assert len(bjs) <= 2
    assert any(x["id"] == "x1" for x in out)
