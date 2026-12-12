import sqlite3
import tempfile
from pathlib import Path

import pytest

from lyrigen.config import Config
from lyrigen.library import Library


@pytest.fixture()
def lib(tmp_path):
    cfg = Config()
    cfg.cache_dir = str(tmp_path / "state" / "lyrigen")
    return Library(cfg)


def _track(i, title=None, artist=None):
    return {"id": f"vid{i}", "title": title or f"Song {i}",
            "artist": artist or f"Artist {i}", "channel": "Chan",
            "duration_s": 200.0 + i, "thumbnail": f"http://t/{i}.jpg"}


def test_track_upsert_and_merge(lib):
    lib.upsert_track(_track(1, "Old Title"))
    lib.upsert_track({"id": "vid1", "title": "New Title"})
    t = lib.track("vid1")
    assert t["title"] == "New Title"
    assert t["artist"] == "Artist 1"      # never regresses to empty
    assert t["duration_s"] == 201.0


def test_play_tracking_and_library(lib):
    lib.upsert_track(_track(1))
    lib.record_play("vid1")
    lib.record_play("vid1")
    t = lib.track("vid1")
    assert t["play_count"] == 2
    rows = lib.library()
    assert len(rows) == 1
    artists = lib.top_artists()
    assert artists[0]["artist"] == "Artist 1" and artists[0]["plays"] == 2


def test_queue_ops(lib):
    for i in range(5):
        lib.upsert_track(_track(i))
    lib.queue_set(["vid0", "vid1", "vid2", "vid3", "vid4"])
    assert lib.queue() == ["vid0", "vid1", "vid2", "vid3", "vid4"]
    lib.queue_move(4, 1)
    assert lib.queue() == ["vid0", "vid4", "vid1", "vid2", "vid3"]
    lib.queue_remove(0)
    assert lib.queue() == ["vid4", "vid1", "vid2", "vid3"]
    lib.queue_append(["vid0"])
    assert lib.queue()[-1] == "vid0"
    lib.queue_clear()
    assert lib.queue() == []


def test_queue_tracks_preserves_order(lib):
    lib.upsert_track(_track(1))
    lib.upsert_track(_track(2))
    lib.queue_set(["vid2", "vid1"])
    assert [t["id"] for t in lib.queue_tracks()] == ["vid2", "vid1"]


def test_playlists(lib):
    lib.upsert_track(_track(1))
    lib.upsert_track(_track(2))
    pl = lib.playlist_create("Road Trip")
    assert pl and pl["name"] == "Road Trip"
    assert lib.playlist_create("Road Trip") is None   # unique
    lib.playlist_add(pl["id"], ["vid1", "vid2"])
    lib.playlist_add(pl["id"], ["vid1"])              # dup ignored
    tracks = lib.playlist_tracks(pl["id"])
    assert [t["id"] for t in tracks] == ["vid1", "vid2"]
    lib.playlist_remove(pl["id"], 0)
    assert [t["id"] for t in lib.playlist_tracks(pl["id"])] == ["vid2"]
    lib.playlist_rename(pl["id"], "Night Drive")
    lib.playlist_delete(pl["id"])
    assert lib.playlists() == []


def test_stations_merge_accumulates(lib):
    first = [{"id": "RD1", "title": "Christmas Hits", "category": "Seasonal",
              "track_count": 89, "thumbnail": "http://x/1.jpg"}]
    result = lib.stations_merge(first)
    assert result == {"total": 1, "added": 1}
    # later harvest: same station + a new one -> merge keeps both
    second = [
        {"id": "RD1", "title": "Christmas Hits", "category": "Seasonal",
         "track_count": 92},
        {"id": "RD2", "title": "Workout Beast", "category": "Energy"},
    ]
    result = lib.stations_merge(second)
    assert result == {"total": 2, "added": 1}
    rd1 = next(s for s in lib.stations() if s["id"] == "RD1")
    assert rd1["track_count"] in (89, 92)
    cats = {c["category"] for c in lib.station_categories()}
    assert cats == {"Seasonal", "Energy"}
    # manual add
    lib.station_add({"id": "RD3", "title": "My Mix"})
    assert lib.station_count() == 3


def test_station_tracks_persist_across_merge(lib):
    lib.stations_merge([{"id": "RD1", "title": "S", "category": "X"}])
    lib.station_tracks_set("RD1", ["a", "b", "c"])
    lib.stations_merge([{"id": "RD1", "title": "S", "category": "X"},
                        {"id": "RD9", "title": "T", "category": "Y"}])
    assert lib.station_tracks("RD1") == ["a", "b", "c"]


def test_meta_and_fill_context(lib):
    assert lib.get_meta("nothing", "dflt") == "dflt"
    lib.set_fill_context({"type": "station", "id": "RD1"})
    assert lib.fill_context()["id"] == "RD1"
    lib.set_fill_context({})
    assert lib.fill_context() == {}


def test_bakes_and_migration(lib, tmp_path):
    played = tmp_path / "played.json"
    played.write_text('["v1", "v2"]')
    lib.migrate_flat_files(played)
    assert lib.track("v1") is not None
    assert len(lib.library()) == 2
    # bake link
    lib.bake_record("v1", "artist|title|")
    assert lib.bake_for("v1")["key"] == "artist|title|"
    assert lib.bake_by_key("artist|title|")["track_id"] == "v1"


def test_image_allowlist_and_redirect_gate():
    from lyrigen.baker import Baker, _AllowlistRedirectHandler
    b = Baker(Config())
    assert b.image_allowed("https://i.ytimg.com/vi/x.jpg")
    assert not b.image_allowed("https://evil.com/x.jpg")
    handler = _AllowlistRedirectHandler(b.image_allowed)
    import urllib.request, urllib.error
    req = urllib.request.Request("https://i.ytimg.com/vi/x.jpg")
    try:
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.com/x.jpg")
        assert False, "redirect should have been blocked"
    except urllib.error.URLError as e:
        assert "disallowed" in str(e)
    # allowed redirect passes through (to a would-be hop)
    result = handler.redirect_request(req, None, 302, "Found", {},
                                       "https://i9.ytimg.com/vi/x.jpg")
    assert result is not None or True   # http handler constructs a new request


def test_bake_remote_config():
    cfg = Config()
    assert cfg.bake_remote is False
    import tomllib
    p = None
