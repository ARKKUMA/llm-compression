"""Modality loaders. Everything becomes a list of fixed-size byte chunks,
mirroring the paper's setup (2048-byte chunks by default).

  * text  : enwik8/enwik9 slice -> byte chunks
            (download http://mattmahoney.net/dc/enwik8.zip yourself)
  * image : grayscale patches, rows concatenated -> bytes
            (works with ImageNet val dir, CIFAR, or any image folder)
  * audio : 16-bit PCM samples -> bytes (LibriSpeech flac via soundfile)
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

CHUNK_SIZE = 2048


def chunk_bytes(data: bytes, chunk_size: int = CHUNK_SIZE,
                n_chunks: int | None = None, seed: int = 0) -> list[bytes]:
    chunks = [data[i:i + chunk_size]
              for i in range(0, len(data) - chunk_size + 1, chunk_size)]
    if n_chunks is not None and n_chunks < len(chunks):
        rng = random.Random(seed)
        chunks = rng.sample(chunks, n_chunks)
    return chunks


# ---------------- text ----------------

def load_text_chunks(path: str, max_bytes: int | None = 10_000_000,
                     chunk_size: int = CHUNK_SIZE,
                     n_chunks: int | None = None) -> list[bytes]:
    data = Path(path).read_bytes()
    if max_bytes:
        data = data[:max_bytes]
    return chunk_bytes(data, chunk_size, n_chunks)


# ---------------- image ----------------

def load_image_patch_chunks(image_dir: str, chunk_size: int = CHUNK_SIZE,
                            n_chunks: int = 500, patch_h: int = 32,
                            seed: int = 0) -> list[bytes]:
    """Random grayscale patches of shape (patch_h, chunk_size // patch_h),
    flattened row-major to exactly chunk_size bytes (paper: 32x64 patches)."""
    from PIL import Image
    patch_w = chunk_size // patch_h
    files = [p for p in Path(image_dir).rglob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise FileNotFoundError(f"no images under {image_dir}")
    rng = random.Random(seed)
    chunks: list[bytes] = []
    while len(chunks) < n_chunks:
        img = Image.open(rng.choice(files)).convert("L")
        a = np.asarray(img)
        if a.shape[0] < patch_h or a.shape[1] < patch_w:
            continue
        y = rng.randrange(a.shape[0] - patch_h + 1)
        x = rng.randrange(a.shape[1] - patch_w + 1)
        chunks.append(a[y:y + patch_h, x:x + patch_w].tobytes())
    return chunks


# ---------------- audio ----------------

def load_audio_chunks(audio_dir: str, chunk_size: int = CHUNK_SIZE,
                      n_chunks: int = 500, seed: int = 0) -> list[bytes]:
    """16-bit PCM byte chunks from .flac/.wav files (LibriSpeech-style)."""
    import soundfile as sf
    files = [p for p in Path(audio_dir).rglob("*")
             if p.suffix.lower() in {".flac", ".wav"}]
    if not files:
        raise FileNotFoundError(f"no audio under {audio_dir}")
    rng = random.Random(seed)
    chunks: list[bytes] = []
    while len(chunks) < n_chunks:
        audio, _sr = sf.read(rng.choice(files), dtype="int16")
        raw = audio.tobytes()
        if len(raw) < chunk_size:
            continue
        start = rng.randrange(len(raw) - chunk_size + 1)
        chunks.append(raw[start:start + chunk_size])
    return chunks
