"""HTTP and WebSocket speech synthesis with a shared VoXtream model."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from . import audio
from .engine import SAMPLE_RATE, Busy, Engine, InvalidInput

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and check speech output before accepting requests."""
    engine = Engine.from_env()
    with engine.worker:
        await engine.warmup()
        app.state.engine = engine
        yield


app = FastAPI(title="VoXtream", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/healthz")
def health():
    """Report readiness and the audio sample rate in Hz."""
    return {"status": "ok", "sample_rate": SAMPLE_RATE}


@app.get("/metrics")
def metrics(request: Request):
    """Report request counts and time to first audio, including queue time."""
    engine = request.app.state.engine
    return {
        "pending": engine.pending,
        "completed": engine.completed,
        "last_first_audio_ms": engine.first_audio_ms,
    }


@app.get("/v1/voices")
def voices(request: Request):
    """List the voice names available at startup and the default selection."""
    engine = request.app.state.engine
    return {"default": engine.default, "voices": list(engine.voices)}


@app.get("/v1/languages")
def languages(request: Request):
    """List language codes accepted by the loaded model."""
    return {"languages": request.app.state.engine.languages}


class Speech(BaseModel):
    """Request speech in a named voice. Omit language to detect it from the input."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: Literal["voxtream3"] = "voxtream3"
    input: str = Field(min_length=1, max_length=4096)
    voice: str | None = None
    language: str = Field(
        default="auto", description="Use auto or a code from /v1/languages."
    )
    response_format: Literal["pcm", "wav", "mp3", "opus"] = "mp3"
    speed: Literal[1] = 1


async def speech_frames(request: Request, body: Speech):
    """Request the first frame before sending headers so a full queue returns HTTP 503."""
    engine: Engine = request.app.state.engine
    voice = engine.default if body.voice is None else body.voice
    async with aclosing(engine.stream(voice, body.input, body.language)) as frames:
        try:
            engine.validate(voice, body.language)
            first = await anext(frames)
        except InvalidInput as exc:
            raise HTTPException(400, str(exc)) from exc
        except Busy:
            raise HTTPException(
                503, "Speech queue full", headers={"Retry-After": "1"}
            ) from None

        async def chunks():
            yield audio.pcm(first)
            async for frame in frames:
                yield audio.pcm(frame)

        yield chunks()


@app.post(
    "/v1/audio/speech",
    response_class=Response,
    responses={200: {"content": {mime: {} for mime in audio.MEDIA_TYPES.values()}}},
)
async def speech(
    body: Speech, chunks: Annotated[AsyncGenerator[bytes], Depends(speech_frames)]
):
    """Stream signed 16-bit PCM or return a complete WAV, MP3 or Ogg Opus recording."""
    fmt = body.response_format
    media_type = audio.MEDIA_TYPES[fmt]
    if fmt == "pcm":
        return StreamingResponse(chunks, media_type=media_type)
    data = b"".join([chunk async for chunk in chunks])
    if fmt == "wav":
        data = audio.wav(data)
    else:
        data = await asyncio.to_thread(audio.compress, data, fmt)
    return Response(data, media_type=media_type)


async def receive(socket: WebSocket) -> dict:
    """Allow 30 seconds for each incoming JSON object."""
    try:
        async with asyncio.timeout(30):
            message = await socket.receive_json()
    except TimeoutError as exc:
        raise InvalidInput("No input for 30 seconds") from exc
    except (ValueError, KeyError) as exc:
        raise InvalidInput("Expected a JSON text message") from exc
    if isinstance(message, dict):
        return message
    raise InvalidInput("Expected a JSON object")


async def text_chunk(socket: WebSocket) -> str | None:
    """Return the next text fragment with spaces intact, or None at end of text."""
    message = await receive(socket)
    if message.get("event") == "eot":
        return None
    if message.get("event") != "text" or not isinstance(message.get("chunk"), str):
        raise InvalidInput("Expected text or eot")
    return message["chunk"]


def stream_text(
    first: str, socket: WebSocket, loop: asyncio.AbstractEventLoop
) -> Iterator[str | None]:
    """Feed the synchronous decoder while the event loop reads the next message.

    Yield None between messages so the decoder can speak buffered text. End the
    iterator when the client sends eot.
    """
    yield first
    while True:
        pending = asyncio.run_coroutine_threadsafe(text_chunk(socket), loop)
        try:
            while not pending.done():
                yield None
            chunk = pending.result()
        finally:
            pending.cancel()
        if chunk is None:
            return
        yield chunk


@app.websocket("/voxtream")
async def voxtream(socket: WebSocket):
    """Stream one utterance as float32 audio between config and eos messages."""
    await socket.accept()
    engine: Engine = socket.app.state.engine
    try:
        init = await receive(socket)
        if init.get("event") != "init":
            raise InvalidInput("Expected init")
        unknown = init.keys() - {"event", "language", "voice", "text", "full_stream"}
        if unknown:
            raise InvalidInput(f"Unknown init fields: {', '.join(sorted(unknown))}")
        voice = init.get("voice", engine.default)
        language = init.get("language", "auto")
        engine.validate(voice, language)
        streaming = init.get("full_stream", False)
        if not isinstance(streaming, bool):
            raise InvalidInput("full_stream must be true or false")
        await socket.send_json(
            {
                "type": "config",
                "sample_rate": SAMPLE_RATE,
                "dtype": "float32",
                "channels": 1,
            }
        )
        first = init.get("text")
        if streaming and first in (None, ""):
            first = await text_chunk(socket)
        if not isinstance(first, str) or not first.strip():
            raise InvalidInput("Expected non-empty text")
        text = (
            stream_text(first, socket, asyncio.get_running_loop())
            if streaming
            else first
        )
        async with aclosing(engine.stream(voice, text, language)) as frames:
            async for frame in frames:
                await socket.send_bytes(frame.tobytes())
        await socket.send_json({"type": "eos"})
    except WebSocketDisconnect:
        return
    except Busy:
        await socket.close(code=1013, reason="Speech queue full")
        return
    except InvalidInput as exc:
        await socket.send_json({"type": "error", "message": str(exc)})
    except Exception:
        logger.exception("Synthesis failed")
        await socket.send_json({"type": "error", "message": "Synthesis failed"})
    await socket.close()
