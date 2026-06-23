"""FastAPI WebSocket proxy for streaming voice transcription."""

from __future__ import annotations

import json
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.audio import chunk_pcm16
from app.transcription import TranscriptionService

app = FastAPI(title="Voice Translation Proxy", version="0.1.0")
service = TranscriptionService()


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "remote_api": bool(service.api_url)})


@app.websocket("/ws/stream")
async def stream_audio(websocket: WebSocket):
    await websocket.accept()
    sample_rate = int(os.getenv("SAMPLE_RATE", "16000"))
    chunk_ms = int(os.getenv("CHUNK_MS", "500"))
    buffer = b""

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"]:
                buffer += message["bytes"]
                # Process in chunk_ms windows
                bytes_per_chunk = int(sample_rate * chunk_ms / 1000) * 2
                while len(buffer) >= bytes_per_chunk:
                    frame, buffer = buffer[:bytes_per_chunk], buffer[bytes_per_chunk:]
                    for chunk in chunk_pcm16(frame, sample_rate, chunk_ms):
                        segment = await service.transcribe_chunk(chunk)
                        if segment.text:
                            await websocket.send_text(
                                json.dumps(
                                    {
                                        "seq": segment.sequence,
                                        "text": segment.text,
                                        "language": segment.language,
                                        "translated": segment.translated,
                                        "confidence": segment.confidence,
                                    }
                                )
                            )
            elif "text" in message and message["text"]:
                data = json.loads(message["text"])
                if data.get("event") == "flush" and buffer:
                    for chunk in chunk_pcm16(buffer, sample_rate, chunk_ms):
                        segment = await service.transcribe_chunk(chunk)
                        await websocket.send_text(json.dumps({"seq": segment.sequence, "text": segment.text}))
                    buffer = b""
    except WebSocketDisconnect:
        pass
