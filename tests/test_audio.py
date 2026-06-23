import numpy as np
import pytest

from app.audio import AudioChunk, chunk_pcm16, pcm16_from_float


def test_chunk_pcm16_splits_frames():
    sr = 16000
    samples = np.zeros(sr, dtype=np.float32)  # 1 second silence
    pcm = pcm16_from_float(samples)
    chunks = chunk_pcm16(pcm, sr, chunk_ms=500)
    assert len(chunks) == 2
    assert all(isinstance(c, AudioChunk) for c in chunks)


def test_rms_silence():
    chunk = AudioChunk(np.zeros(100), 16000, 0)
    assert chunk.rms_level() == 0.0


@pytest.mark.asyncio
async def test_transcription_stub():
    from app.transcription import TranscriptionService

    svc = TranscriptionService()
    chunk = AudioChunk(np.random.uniform(-0.1, 0.1, 8000), 16000, 0)
    seg = await svc.transcribe_chunk(chunk)
    assert seg.sequence == 0
