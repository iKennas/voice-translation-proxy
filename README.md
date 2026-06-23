# voice-translation-proxy

WebSocket proxy that accepts streaming PCM audio and returns transcript segments. Hooks into an external STT/translation API when configured; otherwise returns level-based stubs for local testing.

I needed something thinner than running Whisper in-process on a laptop mic stream.

## Stack

- FastAPI + WebSockets
- `sounddevice` listed for client-side capture scripts (server accepts raw bytes)
- Optional Docker deploy

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8100
```

## WebSocket protocol

Connect to `ws://localhost:8100/ws/stream`

- Send binary frames: PCM16 mono, 16 kHz (configurable via `SAMPLE_RATE`)
- Receive JSON: `{ "seq", "text", "language", "translated", "confidence" }`
- Send `{"event":"flush"}` as text to process remaining buffer

## Remote STT

Set in `.env`:

```
TRANSLATION_API_URL=https://your-provider.example
TRANSLATION_API_KEY=...
```

Expects `POST /transcribe` with multipart `audio` field.

## Docker

```bash
docker compose up --build
```

## Tests

```bash
pytest
```

## License

MIT
