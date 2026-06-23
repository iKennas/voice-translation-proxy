"""Streaming speech-to-text with optional translation."""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from app.audio import AudioChunk


@dataclass
class TranscriptSegment:
    text: str
    language: str
    translated: str | None
    sequence: int
    confidence: float


class TranscriptionService:
    """Pluggable STT — uses remote API when configured, else energy-based stub."""

    def __init__(self):
        self.api_url = os.getenv("TRANSLATION_API_URL", "").rstrip("/")
        self.api_key = os.getenv("TRANSLATION_API_KEY", "")

    async def transcribe_chunk(self, chunk: AudioChunk) -> TranscriptSegment:
        if self.api_url:
            return await self._remote(chunk)
        return self._local_stub(chunk)

    async def _remote(self, chunk: AudioChunk) -> TranscriptSegment:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=30.0) as client:
            res = await client.post(
                f"{self.api_url}/transcribe",
                headers=headers,
                files={"audio": ("chunk.pcm", chunk.to_pcm16_bytes(), "application/octet-stream")},
                data={"sample_rate": str(chunk.sample_rate)},
            )
            res.raise_for_status()
            data = res.json()

        return TranscriptSegment(
            text=data.get("text", ""),
            language=data.get("language", "unknown"),
            translated=data.get("translated"),
            sequence=chunk.sequence,
            confidence=float(data.get("confidence", 0.9)),
        )

    def _local_stub(self, chunk: AudioChunk) -> TranscriptSegment:
        level = chunk.rms_level()
        if level < 0.01:
            text = ""
        else:
            text = f"[audio level {level:.3f}]"
        return TranscriptSegment(
            text=text,
            language="en",
            translated=None,
            sequence=chunk.sequence,
            confidence=0.5 if text else 0.0,
        )
