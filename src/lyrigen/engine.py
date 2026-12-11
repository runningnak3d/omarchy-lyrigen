"""Transcription engines. All return a flat list of Word timestamps.

Swappable by design, selected via config `engine`:
- FasterWhisperEngine: faster-whisper (CTranslate2) + DTW word timestamps.
  Default; CPU-viable (int8).
- WhisperXEngine: whisperx — batched STT plus wav2vec2 phoneme-level forced
  alignment. The best word timing; wants CUDA (see the `quality` dependency
  group). Falls back to faster-whisper when unavailable or failing.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from lyrigen.config import Config


@dataclass(slots=True)
class Word:
    text: str
    start: float
    end: float
    probability: float
    # per-character alignments [(char, start|None, end|None)] when the
    # engine provides them (whisperx) — the basis for syllable timing
    chars: list[tuple[str, float | None, float | None]] | None = None

    @property
    def norm(self) -> str:
        """Normalized form for matching: lowercase, punctuation stripped."""
        return _normalize(self.text)


def _normalize(token: str) -> str:
    out = []
    for ch in token.lower():
        if ch.isalnum() or ch == "'":
            out.append(ch)
    return "".join(out)


class EngineError(RuntimeError):
    pass


def audio_duration(path: str) -> float:
    """Container duration in seconds (no decode). 0.0 if unknown."""
    try:
        import av

        with av.open(path) as container:
            if container.duration is not None:
                return float(container.duration) / av.time_base
            return max(
                (float(s.duration) for s in container.streams if s.duration is not None),
                default=0.0,
            )
    except Exception:
        return 0.0


def _coverage_score(words: list[Word], duration: float) -> float:
    """How much of the audio the words reach (end-of-last-word based)."""
    if not words or duration <= 0:
        return 0.0
    return min(1.0, words[-1].end / duration)


def _voiced_fraction(words: list[Word], duration: float) -> float:
    """Fraction of the audio covered by word spans — catches INTERIOR
    voids that end-reach misses (a stray word near the end validates
    nothing about the middle three minutes)."""
    if not words or duration <= 0:
        return 0.0
    voiced = sum(max(0.0, w.end - w.start) for w in words)
    return min(1.0, voiced / duration)


def _coverage_ok(words: list[Word], duration: float) -> bool:
    """True when the transcription plausibly covers the file.

    Short clips are trusted (no coverage expectation). Songs are expected
    to reach at least 45% into the audio — the long-tail of karaoke songs
    with big outros still lands above that; a VAD pass that heard only a
    stray spoken moment lands far below it."""
    if duration <= 90 or not words:
        # <=90s: trust whatever came back (0 words handled by retry)
        return bool(words) if duration > 0 else True
    return (_voiced_fraction(words, duration) >= 0.20
            and _coverage_score(words, duration) >= 0.45)


class FasterWhisperEngine:
    """faster-whisper (CTranslate2) with word-level timestamps via DTW."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None
        self.last_language: str | None = None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
            )
        return self._model

    def transcribe(self, audio_path: str, *, initial_prompt: str | None = None) -> list[Word]:
        model = self._get_model()
        duration = audio_duration(audio_path)
        kwargs = dict(
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            # Music drives whisper into repetition loops; conditioning off
            # plus the dup-line collapse keeps hallucinations contained.
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
        )

        def run(vad: bool) -> list[Word]:
            segments, info = model.transcribe(
                audio_path,
                vad_filter=vad,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
                **kwargs,
            )
            self.last_language = info.language
            words: list[Word] = []
            for segment in segments:
                for w in segment.words or []:
                    text = (w.word or "").strip()
                    if not text:
                        continue
                    words.append(Word(text, float(w.start), float(w.end), float(w.probability)))
            return words

        # VAD first: it keeps hallucination out of speech and isolated
        # vocals. But silero VAD is speech-trained — dense music mixes
        # read as non-speech, so the VAD pass can come back empty OR
        # catch only a stray spoken moment ("Thank you.") while dropping
        # the entire song. Retry without VAD whenever the coverage is
        # implausibly low, and keep whichever run heard more of the file.
        words = run(vad=True)
        if not _coverage_ok(words, duration):
            heard = f"{words[-1].end:.1f}s" if words else "nothing"
            print(
                f"[lyrigen] VAD coverage too low ({heard} of {duration:.0f}s heard) "
                "— retrying without VAD"
            )
            plain = run(vad=False)
            # prefer whichever run heard more actual speech
            plain_score = _voiced_fraction(plain, duration) + 0.5 * _coverage_score(plain, duration)
            vad_score = _voiced_fraction(words, duration) + 0.5 * _coverage_score(words, duration)
            if plain_score >= vad_score:
                words = plain
        return words


def _ensure_nltk_data() -> None:
    """whisperx's align step needs NLTK punkt data; fetch it once per
    machine (idempotent, cached on disk)."""
    try:
        import nltk

        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
    except Exception as exc:  # noqa: BLE001 — data fetch is best-effort
        print(f"[lyrigen] nltk data setup skipped: {exc}")


class WhisperXEngine:
    """wav2vec2 phoneme alignment on top of faster-whisper STT.

    whisperx's own batched STT decodes segments independently with no
    context carry — on music it drops lyric text noticeably worse than
    faster-whisper's sequential decoding (field-verified). So STT runs
    through faster-whisper (adaptive VAD, coverage retry) and only the
    word/character ALIGNMENT uses whisperx's wav2vec2 models — the part
    it's actually best at. Word and syllable timings come from the
    phoneme aligner; any align failure keeps the faster-whisper word
    timings. Requires the `quality` dependency group.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._stt = FasterWhisperEngine(cfg)
        self._align_model = None
        self._align_meta = None
        self._align_lang: str | None = None

    def transcribe(self, audio_path: str, *, initial_prompt: str | None = None) -> list[Word]:
        words = self._stt.transcribe(audio_path, initial_prompt=initial_prompt)
        if not words:
            return words
        try:
            aligned = self._align(audio_path, words)
            if aligned:
                return aligned
        except Exception as exc:  # noqa: BLE001 — degrade, don't fail the bake
            print(f"[lyrigen] whisperx alignment failed ({exc}) — "
                  "keeping faster-whisper word timings")
        return words

    def _get_align_model(self, language: str):
        import whisperx

        if self._align_model is None or self._align_lang != language:
            _ensure_nltk_data()
            self._align_model, self._align_meta = whisperx.load_align_model(
                language_code=language, device=self.cfg.device
            )
            self._align_lang = language
        return self._align_model, self._align_meta

    def _align(self, audio_path: str, stt_words: list[Word]) -> list[Word] | None:
        import whisperx

        segments = _align_segments(stt_words)
        if not segments:
            return None
        audio = whisperx.load_audio(audio_path)
        language = self._stt.last_language or "en"
        model, meta = self._get_align_model(language)
        result = whisperx.align(
            segments, model, meta, audio,
            self.cfg.device, return_char_alignments=True,
        )
        aligned = _collect_aligned_words(result)
        if aligned is None or len(aligned) != len(stt_words):
            # token mismatch — don't gamble on a partial mapping
            return None
        return aligned


def _align_segments(words: list[Word], max_span: float = 28.0,
                    split_gap: float = 2.0) -> list[dict]:
    """Group STT words into pseudo-segments for whisperx.align(): caps
    spans (~28s windows like whisper's own) and splits at word gaps so
    sentence re-splitting lands on natural boundaries."""
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            span = w.end - cur[0].start
            gap = w.start - cur[-1].end
            if span >= max_span or gap >= split_gap:
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return [
        {"text": " ".join(w.text for w in g),
         "start": g[0].start, "end": g[-1].end}
        for g in groups
    ]


def _collect_aligned_words(result: dict) -> list[Word] | None:
    """Flatten whisperx.align output back into Words, carrying the
    per-word character records (grouped from the segment-level flat
    char list, skipping the empty groups that leading/double spaces
    produce — they desync word -> chars by one)."""
    words: list[Word] = []
    for segment in result.get("segments", []):
        char_groups: list[list[tuple[str, float | None, float | None]]] = [[]]
        for rec in segment.get("chars") or []:
            ch = rec.get("char")
            if ch is None:
                continue
            if ch == " ":
                char_groups.append([])
            else:
                char_groups[-1].append((ch, rec.get("start"), rec.get("end")))

        seg_words = segment.get("words")
        if not seg_words:
            continue
        gi = 0
        for w in seg_words:
            text = (w.get("word") or "").strip()
            start, end = w.get("start"), w.get("end")
            if not text or start is None or end is None:
                continue
            chars = None
            while gi < len(char_groups):
                group = char_groups[gi]
                gi += 1
                if group:
                    chars = group
                    break
            words.append(Word(
                text, float(start), float(end),
                float(w.get("score") or 0.9), chars,
            ))
    return words or None


def make_engine(cfg: Config) -> "FasterWhisperEngine | WhisperXEngine":
    """Engine factory honoring cfg.engine, with graceful fallback."""
    if cfg.engine == "whisperx":
        try:
            import whisperx  # noqa: F401
        except ImportError:
            print("[lyrigen] engine=whisperx but whisperx is not installed "
                  "(uv sync --group quality) — using faster-whisper")
            return FasterWhisperEngine(cfg)
        return WhisperXEngine(cfg)
    return FasterWhisperEngine(cfg)


def _demucs_command(audio_path: str, cfg: Config, outdir: str) -> list[str]:
    """demucs vocal-separation command. GPU when the config says cuda."""
    return [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "-n", "htdemucs",
        "--device", cfg.device,
        "--out", outdir,
        audio_path,
    ]


def separate_vocals(audio_path: str, cfg: Config) -> str | None:
    """Optional demucs vocal isolation. Returns the vocals path, or None
    on absence/failure (caller proceeds with the original mix)."""
    try:
        import shutil

        if shutil.which(cfg.ffmpeg) is None:
            raise EngineError("ffmpeg not found")
        outdir = tempfile.mkdtemp(prefix="lyrigen-demucs-")
        cmd = _demucs_command(audio_path, cfg, outdir)
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=cfg.job_timeout_s,
        )
        if proc.returncode != 0:
            raise EngineError(f"demucs failed: {proc.stderr[-300:]}")
        base = Path(audio_path).stem
        vocals = Path(outdir) / "htdemucs" / base / "vocals.wav"
        if not vocals.exists():
            raise EngineError("demucs produced no vocals stem")
        return str(vocals)
    except (FileNotFoundError, EngineError, subprocess.TimeoutExpired) as exc:
        print(f"[lyrigen] vocal separation skipped: {exc}")
        return None
