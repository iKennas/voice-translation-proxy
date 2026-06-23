"""Audio capture and chunking utilities."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

DEFAULT_SAMPLE_RATE = 16000


@dataclass
class AudioChunk:
    samples: np.ndarray
    sample_rate: int
    sequence: int

    @property
    def duration_ms(self) -> float:
        return len(self.samples) / self.sample_rate * 1000

    def to_pcm16_bytes(self) -> bytes:
        clipped = np.clip(self.samples, -1.0, 1.0)
        ints = (clipped * 32767).astype(np.int16)
        return ints.tobytes()

    def rms_level(self) -> float:
        if len(self.samples) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(self.samples))))


def chunk_pcm16(data: bytes, sample_rate: int, chunk_ms: int = 500) -> list[AudioChunk]:
    """Split raw PCM16 mono bytes into fixed-duration chunks."""
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    frame_size = int(sample_rate * chunk_ms / 1000)
    chunks: list[AudioChunk] = []
    seq = 0
    for start in range(0, len(samples), frame_size):
        frame = samples[start : start + frame_size]
        if len(frame) == 0:
            continue
        chunks.append(AudioChunk(frame, sample_rate, seq))
        seq += 1
    return chunks


def pcm16_from_float(samples: np.ndarray) -> bytes:
    return AudioChunk(samples, DEFAULT_SAMPLE_RATE, 0).to_pcm16_bytes()
