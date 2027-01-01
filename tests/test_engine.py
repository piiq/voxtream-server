import asyncio
from pathlib import Path

import numpy as np
import pytest

from voxtream_server.engine import Busy, Engine


async def test_queue_and_cancellation():
    finished = []

    def generate(voice, text, language):
        try:
            yield np.ones(1)
        finally:
            finished.append(text)

    engine = Engine(
        {"test": Path("test.wav")}, "test", generate, ["en"], {"en": "Hello"}
    )

    async def speak(text):
        return [frame async for frame in engine.stream("test", text, "en")]

    with engine.worker:
        active = engine.stream("test", "first", "en")
        await anext(active)
        waiting = [
            asyncio.create_task(speak(word)) for word in ("second", "third", "fourth")
        ]
        await asyncio.sleep(0)
        with pytest.raises(Busy):
            await speak("fifth")
        waiting[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting[1]
        await active.aclose()
        await asyncio.gather(waiting[0], waiting[2])

    assert finished == ["first", "second", "fourth"]
    assert engine.pending == 0
    assert engine.completed == 2


@pytest.mark.parametrize(
    "setting, expected",
    [
        (None, [("Hello", "en")]),
        ("fr, en", [("Bonjour", "fr"), ("Hello", "en")]),
    ],
)
async def test_warmup_languages(monkeypatch, setting, expected):
    calls = []

    def generate(voice, text, language):
        calls.append((text, language))
        yield np.ones(1)

    if setting is None:
        monkeypatch.delenv("TTS_WARMUP_LANGUAGES", raising=False)
    else:
        monkeypatch.setenv("TTS_WARMUP_LANGUAGES", setting)
    engine = Engine(
        {"test": Path("test.wav")},
        "test",
        generate,
        ["en", "fr"],
        {"en": "Hello", "fr": "Bonjour"},
    )
    with engine.worker:
        await engine.warmup()
    assert calls == expected
    assert engine.completed == 0
    assert engine.first_audio_ms is None


@pytest.mark.parametrize(
    "setting, error", [("xx", "Unknown language"), ("fr", "No warmup text")]
)
async def test_invalid_warmup_language(monkeypatch, setting, error):
    def generate(voice, text, language):
        pytest.fail("unexpected inference")

    monkeypatch.setenv("TTS_WARMUP_LANGUAGES", setting)
    engine = Engine(
        {"test": Path("test.wav")}, "test", generate, ["en", "fr"], {"en": "Hello"}
    )
    with engine.worker, pytest.raises(ValueError, match=error):
        await engine.warmup()


async def test_silent_warmup_fails(monkeypatch):
    monkeypatch.setenv("TTS_WARMUP_LANGUAGES", "en")

    def generate(voice, text, language):
        yield np.zeros(1920)

    engine = Engine(
        {"test": Path("test.wav")}, "test", generate, ["en"], {"en": "Hello"}
    )
    with engine.worker, pytest.raises(RuntimeError, match="no usable speech"):
        await engine.warmup()
