"""VoXtream uses float32. The HTTP speech API uses signed 16-bit PCM."""

import io
import subprocess
import wave

import numpy as np

from .engine import SAMPLE_RATE

MEDIA_TYPES = {
    "pcm": "audio/pcm",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
}


def pcm(frame: np.ndarray) -> bytes:
    """Clip normalized samples and encode them as signed little-endian PCM16."""
    return (np.clip(frame, -1, 1) * 32767).astype("<i2").tobytes()


def wav(data: bytes) -> bytes:
    """Wrap mono PCM16 samples in a WAV header at the model sample rate."""
    output = io.BytesIO()
    with wave.open(output, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(data)
    return output.getvalue()


def compress(data: bytes, fmt: str) -> bytes:
    """Encode a complete PCM recording as MP3 or Ogg Opus with FFmpeg."""
    codec = {"mp3": "libmp3lame", "opus": "libopus"}[fmt]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        "pipe:0",
        "-c:a",
        codec,
        "-f",
        fmt,
        "pipe:1",
    ]
    return subprocess.check_output(command, input=wav(data))
