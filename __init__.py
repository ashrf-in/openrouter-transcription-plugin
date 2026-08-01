"""OpenRouter speech-to-text plugin.

Registers a :class:`TranscriptionProvider` that routes audio through
OpenRouter's JSON/base64 ``/audio/transcriptions`` endpoint. Unlike the
built-in ``groq``/``openai`` backends (which upload ``multipart/form-data``
via the OpenAI SDK), OpenRouter's transcription API is JSON-only and accepts
base64 audio in ``input_audio`` — so it cannot reuse the built-in path and
lives here as a standalone plugin (the documented extension surface for new
STT engines).

Installation::

    hermes plugins install ashrf-in/openrouter-transcription-plugin

Activate with ``stt.provider: openrouter`` in config.yaml.
"""

from __future__ import annotations

from .openrouter.provider import OpenRouterTranscriptionProvider


def register(ctx) -> None:
    """Register the OpenRouter STT backend with the plugin context."""
    ctx.register_transcription_provider(OpenRouterTranscriptionProvider())
