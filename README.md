# VoXtream Server

VoXtream Server turns text into speech using [VoXtream3](https://github.com/herimor/voxtream). Send a complete passage over HTTP or stream text and audio over WebSocket.

## Voice cloning

Save a short reference recording as `voices/speaker.wav`. Use `"voice": "speaker"` in requests to clone that voice without training. For model training, see the [upstream guide](https://github.com/herimor/voxtream#training).

## Run

```sh
mkdir -p data/nltk_data
docker run -d --restart unless-stopped \
  --user "$(id -u):$(id -g)" -p 127.0.0.1:8792:8792 \
  -v "$PWD/voices:/voices:ro" -v "$PWD/data:/data" \
  ghcr.io/piiq/voxtream-server
```

Add `--gpus all` after `docker run` to use an NVIDIA GPU.

Set `TTS_WARMUP_LANGUAGES` to a comma-separated list of language codes (default `en`). At startup, the server synthesizes a sample in each language using the default voice.

## API endpoints

- `POST /v1/audio/speech` generates `mp3` (default), `wav`, `opus` or streaming `pcm` (24 kHz mono PCM16).
- `GET /v1/voices` lists voice names and the default voice.
- `GET /v1/languages` lists supported language codes.
- `WebSocket /voxtream` accepts text chunks and streams audio.
- `GET /healthz` reports readiness and sample rate.
- `GET /metrics` reports pending and completed requests and time to first audio.
- `GET /openapi.json` returns the HTTP API schema.

Set `language` explicitly for short prompts. Automatic detection uses the full text or the first streamed chunk.

For [Telegram voice messages](https://core.telegram.org/bots/api#sendvoice), set `"response_format": "opus"` and upload the returned Ogg file as `voice.ogg` with `sendVoice`.

## HTTP example

```sh
curl -fsS http://127.0.0.1:8792/v1/audio/speech \
  --json '{
    "model": "voxtream3",
    "input": "Good morning!",
    "voice": "speaker",
    "language": "en",
    "response_format": "wav"
  }' \
  -o speech.wav
```

## WebSocket example

Connect to `ws://127.0.0.1:8792/voxtream` and send each line as a separate message. Read 24 kHz mono float32 audio frames between `config` and `eos`.

```jsonl
{ "event": "init", "voice": "speaker", "language": "fr", "full_stream": true }
{ "event": "text", "chunk": "Bonjour, " }
{ "event": "text", "chunk": "comment allez-vous ?" }
{ "event": "eot" }
```

## Security

Run the server in a trusted environment. It has no authentication or rate limiting. Anyone who can reach the API can generate speech with any mounted voice. Keep it on localhost or restrict access through a private network or an authenticated reverse proxy.

## License

The [server code](LICENSE) and [upstream VoXtream code](https://github.com/herimor/voxtream#license) are licensed under MIT. The [VoXtream3 model weights](https://huggingface.co/herimor/voxtream3) are licensed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
