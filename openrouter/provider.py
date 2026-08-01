"""OpenRouter transcription provider.

OpenRouter's ``POST /api/v1/audio/transcriptions`` endpoint accepts **only** a
JSON body with the audio supplied as base64 in ``input_audio`` — it is not
compatible with the OpenAI SDK's multipart ``audio.transcriptions.create()``
that the built-in ``groq``/``openai`` backends use. Implemented with stdlib
``urllib`` so the plugin adds no new dependency.

Per-provider config is read from the ``stt.openrouter`` namespace::

    stt:
      provider: openrouter
      openrouter:
        model: microsoft/mai-transcribe-1.5   # any OpenRouter STT model id
        fallback_model: openai/whisper-large-v3 # optional single fallback model
        api_key: ""                            # falls back to OPENROUTER_API_KEY
        base_url: ""                           # falls back to OpenRouter
        language: ""                           # ISO-639-1; auto-detect by default

The dispatcher forwards ``model``/``language`` into :meth:`transcribe`; the
top-level ``model`` argument (caller override) wins over the config model.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent.transcription_provider import TranscriptionProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/mai-transcribe-1.5"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Map common container/extension aliases to a format string OpenRouter accepts
# (wav, mp3, flac, m4a, ogg, webm, aac).
_FORMAT_ALIASES = {"oga": "ogg", "opus": "ogg", "mpeg": "mp3", "mpga": "mp3"}


class OpenRouterTranscriptionProvider(TranscriptionProvider):
    """Speech-to-text via OpenRouter's JSON+base64 transcription endpoint."""

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def display_name(self) -> str:
        return "OpenRouter STT"

    # -- config helpers ----------------------------------------------------

    def _config(self) -> Dict[str, Any]:
        """Return the ``stt.openrouter`` config dict ({} on any failure)."""
        try:
            from tools.transcription_tools import _load_stt_config

            cfg = _load_stt_config()
            section = cfg.get("openrouter") if isinstance(cfg, dict) else None
            return section if isinstance(section, dict) else {}
        except Exception as exc:  # noqa: BLE001 — config read is best-effort
            logger.debug("Could not load stt.openrouter config: %s", exc)
            return {}

    def _api_key(self) -> Optional[str]:
        cfg = self._config()
        if cfg.get("api_key"):
            return str(cfg["api_key"])
        try:
            from hermes_cli.config import get_env_value

            value = get_env_value("OPENROUTER_API_KEY")
            if value:
                return value
        except Exception:
            pass
        return os.getenv("OPENROUTER_API_KEY")

    # -- ABC surface -------------------------------------------------------

    def is_available(self) -> bool:
        return bool(self._api_key())

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {"id": "microsoft/mai-transcribe-1.5", "display": "Microsoft MAI-Transcribe 1.5"},
            {"id": "openai/whisper-large-v3", "display": "Whisper Large v3"},
            {"id": "openai/gpt-4o-transcribe", "display": "GPT-4o Transcribe"},
        ]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "OpenRouter STT",
            "badge": "paid",
            "tag": "Transcription via OpenRouter (e.g. MAI-Transcribe 1.5)",
            "env_vars": [
                {
                    "key": "OPENROUTER_API_KEY",
                    "prompt": "OpenRouter API key",
                    "url": "https://openrouter.ai/keys",
                },
            ],
        }

    def transcribe(
        self,
        file_path: str,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            return {
                "success": False,
                "transcript": "",
                "provider": "openrouter",
                "error": "OpenRouter STT requires stt.openrouter.api_key or OPENROUTER_API_KEY",
            }

        cfg = self._config()
        primary_model = model or cfg.get("model") or DEFAULT_MODEL
        fallback_model = cfg.get("fallback_model")
        models = [str(primary_model)]
        if fallback_model and str(fallback_model) not in models:
            models.append(str(fallback_model))
        base_url = (cfg.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        url = f"{base_url}/audio/transcriptions"
        lang = (language or cfg.get("language") or "").strip()

        fmt = Path(file_path).suffix.lstrip(".").lower() or "wav"
        fmt = _FORMAT_ALIASES.get(fmt, fmt)

        try:
            with open(file_path, "rb") as audio_file:
                audio_b64 = base64.b64encode(audio_file.read()).decode("ascii")
        except OSError as e:
            return {
                "success": False,
                "transcript": "",
                "provider": "openrouter",
                "error": f"Could not read audio file: {e}",
            }

        errors: List[str] = []
        for model_id in models:
            payload: Dict[str, Any] = {
                "model": model_id,
                "input_audio": {"data": audio_b64, "format": fmt},
            }
            if lang:
                payload["language"] = lang

            req = Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )

            try:
                with urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                transcript_text = ""
                if isinstance(data, dict):
                    transcript_text = (data.get("text") or "").strip()
                if not transcript_text:
                    raise RuntimeError("OpenRouter returned an empty transcript")
                logger.info(
                    "Transcribed %s via OpenRouter (%s, %d chars)",
                    Path(file_path).name, model_id, len(transcript_text),
                )
                return {
                    "success": True,
                    "transcript": transcript_text,
                    "provider": "openrouter",
                    "model": model_id,
                }
            except HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8")[:300]
                except Exception:
                    pass
                errors.append(f"{model_id}: HTTP {e.code}: {detail or e.reason}")
            except URLError as e:
                errors.append(f"{model_id}: connection error: {e.reason}")
            except Exception as e:  # noqa: BLE001 — continue to configured fallback
                logger.warning("OpenRouter transcription failed for %s: %s", model_id, e)
                errors.append(f"{model_id}: {e}")

        return {
            "success": False,
            "transcript": "",
            "provider": "openrouter",
            "error": "; ".join(errors),
        }
