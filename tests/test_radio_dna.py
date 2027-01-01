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


def test_quota_pick_queue_aware_cap():
    # queue already holds 2 Y&T: batch cap total is 3, so one more
    # Y&T is allowed, then the group is closed
    cands = [t("y1", "Y&T Song One", "Y&T"),
             t("y2", "Y&T Song Two", "Y&T"),
             t("y3", "Y&T Song Three", "Y&T"),
             t("x1", "Other Song", "Other Artist")]
    out = sources.quota_pick(cands, 4, set(), set(),
                             max_per_artist=2, artist_cap_total=3,
                             queue_artist_counts={"y&t": 2})
    groups = [sources.artist_group(x["artist"]) for x in out]
    assert groups.count("y&t") == 1          # 2 queued + 1 = 3 total
    assert "x1" in [x["id"] for x in out]    # pool not starved for others


def test_quota_pick_queue_aware_cap_saturated():
    # queue already holds 3+ of the artist: batch adds zero more
    cands = [t("y1", "Y&T Song One", "Y&T"),
             t("y2", "Y&T Song Two", "Y&T"),
             t("x1", "Other Song", "Other Artist")]
    out = sources.quota_pick(cands, 4, set(), set(),
                             max_per_artist=2, artist_cap_total=3,
                             queue_artist_counts={"y&t": 3})
    assert [x["id"] for x in out] == ["x1"]


def test_quota_pick_ignore_cap_for_strict_radio():
    cands = [t("y1", "Y&T Song One", "Y&T"),
             t("y2", "Y&T Song Two", "Y&T"),
             t("y3", "Y&T Song Three", "Y&T"),
             t("y4", "Y&T Song Four", "Y&T")]
    out = sources.quota_pick(cands, 4, set(), set(), ignore_artist_cap=True)
    assert len(out) == 4


def test_swap_ok_accepts_real_mv_and_rejects_junk():
    real = {"id": "mv1", "title": "Summertime Girls (Official Music Video)",
            "artist": "Y&T", "duration_s": 250, "channel": "Y&T"}
    assert sources.swap_ok(real, "Y&T", "summertime girls", 240)
    # live version rejected
    live = dict(real, id="lv1", title="Summertime Girls (Live)", duration_s=300)
    assert not sources.swap_ok(live, "Y&T", "summertime girls", 240)
    # topic channel rejected
    tp = dict(real, id="tp1", channel="Y&T - Topic")
    assert not sources.swap_ok(tp, "Y&T", "summertime girls", 240)
    # wrong song rejected
    other = dict(real, id="ot1", title="Totally Different Song")
    assert not sources.swap_ok(other, "Y&T", "summertime girls", 240)
    # wrong duration rejected (some other video entirely)
    long = dict(real, id="lg1", title="Summertime Girls", duration_s=3600)
    assert not sources.swap_ok(long, "Y&T", "summertime girls", 240)


def test_is_real_video_vevo_only():
    # VEVO channel = the only hard 'real video' signal; title markers
    # rank candidates but never verify them (titles lie)
    assert sources.is_real_video({"title": "Whatever", "channel": "Y&TVEVO"})
    assert not sources.is_real_video({"title": "X (Official Music Video)",
                                      "channel": "YandTmaniak"})


def test_video_score_prefers_official():
    mv = {"title": "Summertime Girls - 4K UHD! (official music video Upscaled)",
          "channel": "YandTmaniak"}
    fan = {"title": "Summertime Girls", "channel": "YandTmaniak"}
    assert sources.video_score(mv) > sources.video_score(fan)


def test_is_real_video_vevo_only():
    # title markers are a ranking signal, NOT a verification — a meme
    # re-upload borrowed 'official music video' once
    meme = {"title": "Summertime Girls - 4K UHD! (official music video "
                     "Upscaled to 4K)", "channel": "YandTmaniak"}
    assert not sources.is_real_video(meme)
    assert sources.is_real_video({"title": "Anything",
                                  "channel": "Y&TVEVO"})
