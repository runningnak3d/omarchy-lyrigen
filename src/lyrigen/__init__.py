"""lyrigen — local word-level lyrics generation (enhanced LRC) for the cava plugin.

Pipeline: acquire audio (file / URL / MPRIS) -> (optional) vocal separation ->
faster-whisper with word timestamps -> line segmentation or alignment of known
text -> enhanced LRC (line + word timestamps) -> disk cache.
"""

__version__ = "0.1.0"


def main() -> None:
    """Console entry point (uv wires `lyrigen` to this)."""
    from lyrigen.cli import main as cli_main

    cli_main()
