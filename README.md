# OpenRouter Transcription Plugin

Speech-to-text plugin for Hermes Agent that routes audio through OpenRouter's JSON/base64 `/audio/transcriptions` endpoint. This supports models like Microsoft MAI-Transcribe 1.5, Whisper Large v3, and GPT-4o Transcribe.

Unlike the built-in Groq/OpenAI backends (which use `multipart/form-data` via the OpenAI SDK), OpenRouter's transcription API is JSON-only and requires base64 audio — so it lives as a standalone plugin.

## Installation

```bash
hermes plugins install ashrf-in/openrouter-transcription-plugin
hermes plugins enable transcription-openrouter
```

## Configuration

Set your API key in `~/.hermes/.env` or `config.yaml`:

```bash
# In .env
OPENROUTER_API_KEY=your-key-here
```

Then select the provider:

```yaml
stt:
  provider: openrouter
  openrouter:
    model: microsoft/mai-transcribe-1.5  # any OpenRouter STT model id
    fallback_model: openai/whisper-large-v3 # optional single fallback model
    base_url: ""                          # defaults to https://openrouter.ai/api/v1
    language: ""                          # ISO-639-1 (e.g. "en"); auto-detect by default
```

## Supported Models

Any STT-compatible model available on OpenRouter, including:

- `microsoft/mai-transcribe-1.5` (default)
- `openai/whisper-large-v3`
- `openai/gpt-4o-transcribe`

If `fallback_model` is configured, the primary model is tried first and the
fallback is tried once only when the primary request fails or returns an empty
transcript. If it is omitted, the plugin makes one request as before.

## Requirements

- `OPENROUTER_API_KEY` environment variable or configured in `stt.openrouter.api_key`
- No additional Python dependencies (uses stdlib `urllib`)
