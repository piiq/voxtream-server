import io
import time
import wave
from contextlib import ExitStack

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voxtream_server.app import app


@pytest.fixture
def calls():
    return []


@pytest.fixture
def client(monkeypatch, tmp_path, calls):
    def generate(voice, text, language):
        chunks = [text] if isinstance(text, str) else text
        for chunk in chunks:
            if chunk is None:
                time.sleep(0.01)
                continue
            calls.append((voice.name, chunk, language))
            yield np.repeat(np.array([0.5, -0.5], dtype="<f4"), 960)

    (tmp_path / "test.wav").touch()
    monkeypatch.setenv("TTS_VOICES_DIR", str(tmp_path))
    monkeypatch.setenv("TTS_DEFAULT_VOICE", "test")
    monkeypatch.delenv("TTS_WARMUP_LANGUAGES", raising=False)
    monkeypatch.setattr(
        "voxtream_server.engine.load_model",
        lambda: (
            generate,
            ["en", "ru", "fr", "cmn"],
            {"en": "Hello."},
        ),
    )
    with TestClient(app) as session:
        calls.clear()
        yield session


def test_speech(client, calls):
    assert client.get("/metrics").json()["last_first_audio_ms"] is None
    assert client.get("/healthz").json()["sample_rate"] == 24000
    assert client.get("/v1/voices").json() == {"default": "test", "voices": ["test"]}
    body = {
        "input": "Привет!",
        "voice": "test",
        "model": "voxtream3",
        "response_format": "pcm",
    }
    response = client.post("/v1/audio/speech", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert (
        np.frombuffer(response.content, dtype="<i2").tolist()
        == [16383] * 960 + [-16383] * 960
    )
    assert calls == [("test.wav", "Привет!", "auto")]
    assert client.get("/metrics").json()["completed"] == 1


def test_model_languages(client, calls):
    assert client.get("/v1/languages").json()["languages"] == ["en", "ru", "fr", "cmn"]
    body = {"input": "Bonjour", "language": "fr", "response_format": "pcm"}
    response = client.post("/v1/audio/speech", json=body)
    assert response.status_code == 200 and response.content
    assert calls == [("test.wav", "Bonjour", "fr")]


def test_wav(client):
    response = client.post(
        "/v1/audio/speech", json={"input": "Hello!", "response_format": "wav"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(response.content)) as file:
        assert file.getframerate() == 24000
        assert file.getnchannels() == 1
        assert file.getsampwidth() == 2
        assert (
            np.frombuffer(file.readframes(1920), dtype="<i2").tolist()
            == [16383] * 960 + [-16383] * 960
        )


@pytest.mark.parametrize(
    "fmt, mime, container, codec",
    [
        ("opus", "audio/ogg", "OGG", "OPUS"),
        ("mp3", "audio/mpeg", "MP3", "MPEG_LAYER_III"),
    ],
)
def test_compressed_audio(client, fmt, mime, container, codec):
    response = client.post(
        "/v1/audio/speech", json={"input": "Hello!", "response_format": fmt}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == mime
    with sf.SoundFile(io.BytesIO(response.content)) as recording:
        assert recording.format == container
        assert recording.subtype == codec
        assert recording.samplerate == 24000
        assert recording.channels == 1
        samples = recording.read()
        assert len(samples) == 1920
        assert np.any(samples)


@pytest.mark.parametrize(
    "body, status",
    [
        ({"input": "  "}, 422),
        ({"input": "Hi", "voice": "../x"}, 400),
        ({"input": "Hi", "voice": ""}, 400),
        ({"input": "Hi", "language": "xx"}, 400),
        ({"input": "Hi", "speed": 2}, 422),
    ],
)
def test_invalid_requests(client, body, status):
    assert client.post("/v1/audio/speech", json=body).status_code == status


def test_websocket_streams_before_end_of_text(client, calls):
    with client.websocket_connect("/voxtream") as ws:
        ws.send_json({"event": "init", "full_stream": True})
        assert ws.receive_json()["dtype"] == "float32"
        for word in ("Доброе ", "утро!"):
            ws.send_json({"event": "text", "chunk": word})
            assert np.frombuffer(ws.receive_bytes(), dtype="<f4")[0] == 0.5
        assert calls == [("test.wav", "Доброе ", "auto"), ("test.wav", "утро!", "auto")]
        ws.send_json({"event": "eot"})
        assert ws.receive_json() == {"type": "eos"}


@pytest.mark.parametrize("language", ["ru", "cmn"])
def test_websocket_complete_text(client, calls, language):
    with client.websocket_connect("/voxtream") as ws:
        ws.send_json({"event": "init", "text": "Hello!", "language": language})
        assert ws.receive_json()["sample_rate"] == 24000
        assert np.frombuffer(ws.receive_bytes(), dtype="<f4")[0] == 0.5
        assert ws.receive_json() == {"type": "eos"}

    assert calls == [("test.wav", "Hello!", language)]


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"language": "xx"}, "Unknown language. See /v1/languages."),
        ({"full_stream": "false"}, "full_stream must be true or false"),
        ({"voice": "missing"}, "Unknown voice. See /v1/voices."),
        ({"lang": "fr"}, "Unknown init fields: lang"),
    ],
)
def test_invalid_init(client, calls, fields, message):
    with client.websocket_connect("/voxtream") as ws:
        ws.send_json({"event": "init", "text": "Hello", **fields})
        assert ws.receive_json() == {"type": "error", "message": message}
    assert not calls


def test_disconnect_releases_worker(client):
    with client.websocket_connect("/voxtream") as ws:
        ws.send_json({"event": "init", "full_stream": True, "text": "Hi"})
        ws.receive_json()
        ws.receive_bytes()
    assert client.post(
        "/v1/audio/speech", json={"input": "Next", "response_format": "pcm"}
    ).is_success


def test_full_queue(client):
    with ExitStack() as stack:
        for _ in range(4):
            ws = stack.enter_context(client.websocket_connect("/voxtream"))
            ws.send_json({"event": "init", "full_stream": True, "text": "Hi"})
            assert ws.receive_json()["type"] == "config"
        assert client.get("/metrics").json()["pending"] == 4
        response = client.post(
            "/v1/audio/speech", json={"input": "Hello", "response_format": "pcm"}
        )
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"
    assert client.get("/metrics").json()["pending"] == 0
