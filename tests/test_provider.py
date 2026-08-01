import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from openrouter.provider import OpenRouterTranscriptionProvider


class Response:
    def __init__(self, payload):
        # Use real UTF-8 bytes rather than ASCII-escaped JSON so the test
        # exercises the provider's wire decoding.
        self.payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self.payload


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.audio = tempfile.NamedTemporaryFile(suffix=".ogg", delete=False)
        self.audio.write(b"test audio")
        self.audio.close()
        self.provider = OpenRouterTranscriptionProvider()
        self.provider._api_key = lambda: "test-key"

    def tearDown(self):
        Path(self.audio.name).unlink(missing_ok=True)

    def test_single_model_does_not_retry(self):
        self.provider._config = lambda: {"model": "primary"}
        with patch("openrouter.provider.urlopen", return_value=Response({"text": "ok"})) as call:
            result = self.provider.transcribe(self.audio.name)
        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "primary")
        self.assertEqual(call.call_count, 1)

    def test_fallback_is_used_once_after_primary_failure(self):
        self.provider._config = lambda: {
            "model": "primary",
            "fallback_model": "fallback",
        }
        failure = HTTPError("https://example.test", 503, "unavailable", {}, io.BytesIO(b"down"))
        with patch(
            "openrouter.provider.urlopen",
            side_effect=[failure, Response({"text": "fallback result"})],
        ) as call:
            result = self.provider.transcribe(self.audio.name)
        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "fallback")
        self.assertEqual(call.call_count, 2)
        payloads = [json.loads(c.args[0].data.decode("utf-8")) for c in call.call_args_list]
        self.assertEqual([p["model"] for p in payloads], ["primary", "fallback"])

    def test_empty_primary_transcript_uses_fallback(self):
        self.provider._config = lambda: {
            "model": "primary",
            "fallback_model": "fallback",
        }
        with patch(
            "openrouter.provider.urlopen",
            side_effect=[Response({"text": ""}), Response({"text": "usable"})],
        ) as call:
            result = self.provider.transcribe(self.audio.name)
        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "fallback")
        self.assertEqual(call.call_count, 2)
    def test_unicode_transcript_is_preserved_without_mojibake(self):
        expected = "Привет, мир — ёжик; 日本語; café"
        self.provider._config = lambda: {"model": "primary"}
        with patch(
            "openrouter.provider.urlopen",
            return_value=Response({"text": expected}),
        ):
            result = self.provider.transcribe(self.audio.name)
        self.assertTrue(result["success"])
        self.assertEqual(result["transcript"], expected)
        self.assertNotIn("Рџ", result["transcript"])
        self.assertNotIn("�", result["transcript"])


if __name__ == "__main__":
    unittest.main()
