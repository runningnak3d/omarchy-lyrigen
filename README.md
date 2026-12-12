# lyrigen — local word-level lyrics

Turns any audio (local file, URL, or the track currently playing) into an
**enhanced LRC** with real per-word timestamps — a local, free, cache-forever
replacement for cloud transcription APIs like Karadeo's `/api/transcribe`.

Built to power the karaoke mode of the [swango.cava Omarchy plugin](https://github.com/runningnak3d/omarchy-cava), but the
CLI and daemon are standalone.

## How it works

```
audio file / URL / MPRIS ──▶ yt-dlp/ffmpeg ──▶ faster-whisper (word timestamps)
                                                     │
                     known lyrics text? ── yes ──▶ forced alignment (official text,
                     │                               measured timings)
                     └── no ──▶ pause-gap line segmentation
                                                     │
                                     enhanced LRC  [00:14.32]<00:14.32>Never <00:14.55>gonna…
                                                     │
                                     disk cache  ~/.local/state/lyrigen/<artist|title|album>.lrc
```

- Music-aware guards: silero VAD skips instrumentals, `condition_on_previous_text=False`
  and consecutive-duplicate collapse keep whisper's repetition hallucinations out.
- Known text (e.g. LRCLIB plain lyrics) is fuzzy-aligned onto the whisper word
  stream — official wording, measured timing. Falls back to whisper's own
  segmentation when the match is too poor (< 45% token overlap).
- Empty `[mm:ss.xx]` lines mark instrumental gaps ≥ 4s — the panel lights its
  gap countdown on them.

## Install

```
uv sync                # creates .venv (pinned Python 3.12)
```

Requires on PATH: `ffmpeg`, `yt-dlp` (URL sources), `playerctl` (MPRIS mode).

## CLI

```
lyrigen transcribe <file|url> [--text lyrics.txt] [--out out.lrc]
lyrigen bake --artist "X" --title "Y" <file|url> [--text lyrics.txt]   # → cache
lyrigen mpris                     # what MPRIS sees right now (debugging)
lyrigen serve [--port 8741]       # the daemon (plugin talks to this)
lyrigen cache list|show|clear
```

## Daemon API (127.0.0.1:8741)

| Endpoint | Meaning |
|---|---|
| `GET /api/lyrics?artist=&title=&album=` | `{status: ready, lrc}` / `{status: pending}` / 404 unknown |
| `POST /api/queue` `{artist,title,album,fileUrl,transcriptText?}` | background bake → 202 `{status: queued}` |
| `POST /api/transcribe` `{fileUrl, transcriptText?, isWordLevel?, format?}` | Karadeo-shaped synchronous call → LRC text |
| `GET /api/status` / `GET /api/health` | queue/cache snapshot |

The queue is one worker deep (transcription is CPU-bound), deduped by cache key.

## Autostart

```
mkdir -p ~/.config/systemd/user
cp packaging/lyrigen.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now lyrigen
```

## Configuration

`~/.config/lyrigen/config.toml` — see `config.example.toml`. Defaults target an
8-core laptop CPU (`small`, int8, greedy). For an RTX 4090-class box:

```
uv sync --group quality          # whisperx + demucs (+ CUDA torch)
cp packaging/config-rtx4090.toml ~/.config/lyrigen/config.toml
systemctl --user restart lyrigen
```

`config-rtx4090.toml` enables the full quality stack: `large-v3` float16,
`engine = "whisperx"` (batched STT + wav2vec2 phoneme-level forced alignment —
tighter word timing than whisper's DTW), and `separate = true` (demucs
`htdemucs` vocal isolation — the biggest accuracy win for lyrics over full
mixes). Every stage degrades gracefully: no whisperx → faster-whisper, no
demucs → transcribe the mix, no CUDA → CPU (slow but identical output).

The quality stack also runs on CPU (`engine`, `separate` on, `device = "cpu"`)
— same output, ~10–50x slower per bake.

## Performance notes (Ryzen 7 7735HS, CPU)

| Model | ~4-min song |
|---|---|
| tiny | ~15 s |
| base | ~25 s |
| small (default) | ~40–60 s |

Bakes are one-time per track and run in the background; the panel keeps using
LRCLIB line-level lyrics until the word-level LRC lands in the cache.
