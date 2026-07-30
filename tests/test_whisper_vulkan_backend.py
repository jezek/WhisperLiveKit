import json

import numpy as np

from whisperlivekit.local_agreement.backends import WhisperVulkanASR
from whisperlivekit.local_agreement.whisper_online import _normalize_backend_choice


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_normalize_backend_choice_accepts_whisper_vulkan():
    assert _normalize_backend_choice("whisper-vulkan", None, False, False) == "whisper-vulkan"


def test_whisper_vulkan_defaults_to_image_local_server(monkeypatch):
    monkeypatch.delenv("WHISPER_VULKAN_SERVER_URL", raising=False)
    backend = WhisperVulkanASR("sk")
    assert backend.model == "http://127.0.0.1:8080/inference"


def test_whisper_vulkan_posts_wav_and_parses_words(monkeypatch):
    captured = {}
    payload = {
        "segments": [{
            "start": 0.0,
            "end": 0.4,
            "words": [{"start": 0.0, "end": 0.4, "word": " ahoj", "probability": 0.9}],
        }]
    }

    def fake_urlopen(req, timeout):
        captured["req"] = req
        captured["timeout"] = timeout
        return _Response(payload)

    monkeypatch.setattr("whisperlivekit.local_agreement.backends.request.urlopen", fake_urlopen)
    backend = WhisperVulkanASR("sk")
    result = backend.transcribe(np.zeros(1600, dtype=np.float32))
    tokens = backend.ts_words(result)

    assert captured["req"].full_url == "http://127.0.0.1:8080/inference"
    assert captured["req"].data.startswith(b"------wlk-whisper-vulkan")
    assert b'filename="chunk.wav"' in captured["req"].data
    assert b"RIFF" in captured["req"].data
    assert captured["timeout"] == 120.0
    assert [(token.start, token.end, token.text) for token in tokens] == [(0.0, 0.4, " ahoj")]
