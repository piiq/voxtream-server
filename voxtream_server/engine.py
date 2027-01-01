"""Run VoXtream inference on one worker thread per server process."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain
from pathlib import Path
from time import monotonic

import numpy as np

SAMPLE_RATE = 24_000
Text = str | Iterator[str | None]
Generate = Callable[[Path, Text, str], Generator[np.ndarray]]


class InvalidInput(ValueError):
    """A request error that can be reported to the client."""


def load_model() -> tuple[Generate, list[str], dict[str, str]]:
    """Load the model once and cache prompt encodings by reference WAV path."""
    from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig  # ty: ignore[import-not-found]
    from voxtream.resources import find_file  # ty: ignore[import-not-found]
    from voxtream.utils.text.language_detection import LanguageDetector  # ty: ignore[import-not-found]

    def config(name: str):
        return json.loads(Path(find_file(f"configs/{name}.json")).read_text())

    settings = SpeechGeneratorConfig(**config("generator"))
    if settings.mimi_sr != SAMPLE_RATE:
        raise RuntimeError(f"Unexpected sample rate: {settings.mimi_sr}")

    model = SpeechGenerator(settings, config("speaking_rate"))
    detector = LanguageDetector(model.languages)
    detector.load()
    texts = json.loads(Path(find_file("assets/default_texts.json")).read_text())
    encode = lru_cache(maxsize=16)(model.encode_prompt)

    def generate(voice: Path, text: Text, language: str) -> Generator[np.ndarray]:
        if language == "auto":
            if isinstance(text, str):
                first = text
            else:
                # The socket always supplies a non-empty first chunk before polling.
                first = next(text)
                text = chain([first], text)
            detection = detector.detect(first)
            if detection.error:
                raise InvalidInput(detection.error)
            language = detection.language
            if isinstance(text, str):
                text = detection.spans
        for frame, _ in model.generate_stream(
            prompt_audio_path=voice,
            prompt_encoding=encode(voice),
            text=text,
            language=language,
        ):
            yield np.asarray(frame, dtype="<f4").reshape(-1)

    return generate, model.languages, texts["languages"]


class Busy(Exception):
    """The worker and all three waiting slots are occupied."""


class Engine:
    """Serialize utterances because the decoder shares state across audio frames."""

    def __init__(
        self,
        voices: dict[str, Path],
        default: str,
        generate: Generate,
        languages: list[str],
        warmup_texts: dict[str, str],
    ):
        self.voices = voices
        self.default = default
        self.languages = languages
        self.warmup_texts = warmup_texts
        self.generate = generate
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.lock = asyncio.Lock()
        self.pending = 0
        self.completed = 0
        self.first_audio_ms: int | None = None

    @classmethod
    def from_env(cls):
        """Discover WAV files and validate the default voice before loading weights."""
        directory = Path(os.getenv("TTS_VOICES_DIR", "/voices"))
        voices = {path.stem: path for path in sorted(directory.glob("*.wav"))}
        if not voices:
            raise ValueError(f"No WAV voices found in {directory}")
        default = os.getenv("TTS_DEFAULT_VOICE", next(iter(voices)))
        if default not in voices:
            raise ValueError(f"Missing default voice {default!r} in {directory}")
        return cls(voices, default, *load_model())

    def validate(self, voice: str, language: str):
        """Check both selectors before accepting text or reserving the decoder."""
        if not isinstance(voice, str) or voice not in self.voices:
            raise InvalidInput("Unknown voice. See /v1/voices.")
        if language != "auto" and language not in self.languages:
            raise InvalidInput("Unknown language. See /v1/languages.")

    async def warmup(self):
        """Warm the default voice and each configured language before serving requests."""
        for code in os.getenv("TTS_WARMUP_LANGUAGES", "en").split(","):
            language = code.strip()
            if language not in self.languages:
                raise ValueError(
                    f"Unknown language in TTS_WARMUP_LANGUAGES: {language!r}"
                )
            text = self.warmup_texts.get(language)
            if not text:
                raise ValueError(f"No warmup text for {language!r}")
            frames = self.stream(self.default, text, language)
            peaks = [np.max(np.abs(frame)) async for frame in frames]
            if not np.isfinite(peaks).all() or max(peaks) < 0.001:
                raise RuntimeError(f"Warmup produced no usable speech for {language}")
        self.completed = 0
        self.first_audio_ms = None

    async def stream(
        self, voice: str, text: Text, language: str
    ) -> AsyncGenerator[np.ndarray]:
        """Yield mono float32 frames. Call aclose() on early exit to release the worker."""
        if self.pending >= 4:
            raise Busy
        self.pending += 1
        start = monotonic()
        loop = asyncio.get_running_loop()
        try:
            async with self.lock:
                frames = self.generate(self.voices[voice], text, language)
                try:
                    frame = await loop.run_in_executor(self.worker, next, frames, None)
                    if frame is None:
                        raise RuntimeError("No audio produced")
                    self.first_audio_ms = round((monotonic() - start) * 1000)
                    while frame is not None:
                        yield frame
                        frame = await loop.run_in_executor(
                            self.worker, next, frames, None
                        )
                    self.completed += 1
                finally:
                    # Even on cancellation, close on the same thread before the next job.
                    await loop.run_in_executor(self.worker, frames.close)
        finally:
            self.pending -= 1
