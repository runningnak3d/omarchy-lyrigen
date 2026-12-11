"""Transcription engines. All return a flat list of Word timestamps.

Swappable by design: FasterWhisperEngine today; whisperx / whisper.cpp
drop-ins for the faster hardware later.
"""

from __future__ import annotations

import subprocess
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


class FasterWhisperEngine:
    """faster-whisper (CTranslate2) with word-level timestamps via DTW."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None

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
            segments, _info = model.transcribe(
                audio_path,
                vad_filter=vad,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
                **kwargs,
            )
            words: list[Word] = []
            for segment in segments:
                for w in segment.words or []:
                    text = (w.word or "").strip()
                    if not text:
                        continue
                    words.append(Word(text, float(w.start), float(w.end), float(w.probability)))
            return words

        # VAD first: it keeps hallucination out of speech and isolated
        # vocals. But silero VAD is speech-trained — singing over a full
        # mix often reads as non-speech. Retry without VAD when empty.
        words = run(vad=True)
        if not words:
            print("[lyrigen] VAD found no speech (singing over mix?) — retrying without VAD")
            words = run(vad=False)
        return words


def separate_vocals(audio_path: str, cfg: Config) -> str | None:
    """Optional demucs vocal isolation. Returns vocals path, or None on
    absence/failure (caller proceeds with the original mix)."""
    try:
        import shutil

        if shutil.which(cfg.ffmpeg) is None:
            raise EngineError("ffmpeg not found")
        proc = subprocess.run(
            ["python", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs",
             "--out", tempfile.mkdtemp(prefix="lyrigen-demucs-"), audio_path],
            capture_output=True, text=True, timeout=cfg.job_timeout_s,
        )
        if proc.returncode != 0:
            raise EngineError(f"demucs failed: {proc.stderr[-300:]}")
        base = Path(audio_path).stem
        vocals = Path(proc.args[proc.args.index("--out") + 1]) / "htdemucs" / base / "vocals.wav"
        if not vocals.exists():
            raise EngineError("demucs produced no vocals stem")
        return str(vocals)
    except (FileNotFoundError, EngineError, subprocess.TimeoutExpired) as exc:
        print(f"[lyrigen] vocal separation skipped: {exc}")
        return None
