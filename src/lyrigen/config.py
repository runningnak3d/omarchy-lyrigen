"""Configuration for lyrigen.

Defaults are tuned for an 8-core laptop CPU (Ryzen 7735HS, no CUDA):
small model, int8, greedy decoding. On faster hardware, flip `model`,
`compute_type`, and `separate` in ~/.config/lyrigen/config.toml.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "lyrigen"
CONFIG_FILE = CONFIG_DIR / "config.toml"
# Baked LRCs are expensive state (minutes of CPU per track), not
# disposable cache — ~/.cache can be tmpfs or swept on reboot.
DEFAULT_CACHE_DIR = Path.home() / ".local" / "state" / "lyrigen"
LEGACY_CACHE_DIR = Path.home() / ".cache" / "lyrigen"
DEFAULT_PORT = 8741


@dataclass
class Config:
    # Engine
    engine: str = "faster-whisper"  # faster-whisper | whisperx (quality group)
    model: str = "small"            # tiny | base | small | medium | large-v3
    device: str = "cpu"             # cpu | cuda (on the fast box)
    compute_type: str = "int8"      # int8 | int8_float16 | float16 | float32
    beam_size: int = 1              # greedy: ~2-3x faster on CPU, fine for songs
    language: str | None = None     # None = auto-detect
    separate: bool = False          # demucs vocal isolation first (fast box: on)

    # Word filtering / line building
    word_prob_min: float = 0.3      # drop whisper words below this probability
    line_gap_s: float = 0.45        # pause that starts a new lyric line
    max_line_chars: int = 42        # hard wrap for absurdly long runs
    max_line_dur_s: float = 7.0     # hard wrap for sung-through passages
    min_gap_line_s: float = 4.0     # emit an empty [gap] line for pauses >= this
    dup_line_drop: int = 2          # drop a repeated line after N consecutive dups

    # Alignment of known text
    align_ratio_min: float = 0.45   # below this, keep whisper's own segmentation

    # Karaoke granularity
    syllable_level: bool = True     # per-syllable tags when char alignments exist

    # Server
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT

    # Paths
    cache_dir: Path = DEFAULT_CACHE_DIR
    yt_dlp: str = "yt-dlp"
    ffmpeg: str = "ffmpeg"

    # Job queue
    max_queue: int = 32
    job_timeout_s: int = 1800

    # Playback: where searches play. mpv = the built-in controllable
    # player (no browser, no account); browser = Marionette tab-reuse
    # (Firefox must run with --marionette); new-tab = xdg-open fallback.
    player: str = "mpv"
    mpv_socket: str = ""            # default: $XDG_RUNTIME_DIR/lyrigen/mpv.sock
    radio: bool = True              # keep music rolling when the queue runs dry

    # Closed-panel background bakes: fetching REMOTE media with nobody
    # looking is opt-in (the marketplace review's privacy bar). Local
    # files always bake in the background; panel-open queueing always
    # counts as user-initiated.
    bake_remote: bool = False

    @property
    def mpv_socket_path(self) -> str:
        if self.mpv_socket:
            return self.mpv_socket
        runtime = os.environ.get("XDG_RUNTIME_DIR") or "/run/user/1000"
        return str(Path(runtime) / "lyrigen" / "mpv.sock")

    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or CONFIG_FILE
        cfg = cls()
        if path.exists():
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
            known = {f for f in cfg.__dataclass_fields__ if f != "extra"}
            for key, value in raw.items():
                if key in known:
                    setattr(cfg, key, value)
                else:
                    cfg.extra[key] = value
        return cfg
