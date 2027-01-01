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

    engine = Engine({"test": Path("test.wav")}, "test", generate, ["en"])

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


async def test_silent_warmup_fails():
    def generate(voice, text, language):
        yield np.zeros(1920)

    engine = Engine({"test": Path("test.wav")}, "test", generate, ["en"])
    with engine.worker, pytest.raises(RuntimeError, match="no usable speech"):
        await engine.warmup()
