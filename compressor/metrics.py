"""Compression-rate metrics (paper's definitions) and in-context curves.

raw rate      = compressed_bits / (8 * raw_bytes)          (lower is better)
adjusted rate = (compressed_bits + 8 * model_bytes) / (8 * raw_bytes)

The adjusted rate charges the compressor for shipping the model itself (fp16
weights), which is what makes it deteriorate beyond an optimal model size for
a fixed dataset size — the scaling-law effect this project reproduces.
"""
from __future__ import annotations

import numpy as np


def raw_rate(total_bits: float, total_bytes: int) -> float:
    return total_bits / (8.0 * total_bytes)


def adjusted_rate(total_bits: float, total_bytes: int, model_bytes: int) -> float:
    return (total_bits + 8.0 * model_bytes) / (8.0 * total_bytes)


def aggregate(chunk_results: list[dict], chunk_size: int) -> dict:
    total_bits = float(sum(r["bits"] for r in chunk_results))
    total_bytes = chunk_size * len(chunk_results)
    return {
        "n_chunks": len(chunk_results),
        "total_bytes": total_bytes,
        "total_bits": total_bits,
        "raw_rate": raw_rate(total_bits, total_bytes),
        "bits_per_byte": total_bits / total_bytes,
    }


def in_context_curve(chunk_results: list[dict], n_bins: int = 64) -> np.ndarray:
    """Mean bits per token as a function of relative position in the chunk.
    Shows the in-context learning effect: later positions compress better.
    Token counts differ per chunk, so curves are binned by relative position."""
    bins = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    for r in chunk_results:
        ptb = r["per_token_bits"]
        pos = np.minimum((np.arange(len(ptb)) / len(ptb) * n_bins).astype(int),
                         n_bins - 1)
        np.add.at(bins, pos, ptb)
        np.add.at(counts, pos, 1)
    return bins / np.maximum(counts, 1)


# ---------------- classical baselines ----------------

def baseline_rates(chunks: list[bytes], modality: str = "text") -> dict:
    """Per-chunk compression with classical codecs (paper's comparison set).
    Compressing chunk-wise (not the concatenation) matches the LLM setting."""
    import gzip
    import lzma

    total = sum(len(c) for c in chunks)
    out = {
        "gzip": sum(len(gzip.compress(c, 9)) for c in chunks) / total,
        "lzma2": sum(len(lzma.compress(c)) for c in chunks) / total,
    }
    if modality == "image":
        import io
        from PIL import Image
        n = 0
        for c in chunks:
            a = np.frombuffer(c, dtype=np.uint8).reshape(32, -1)
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            n += buf.getbuffer().nbytes
        out["png"] = n / total
    if modality == "audio":
        import io
        import soundfile as sf
        n = 0
        for c in chunks:
            a = np.frombuffer(c, dtype=np.int16)
            buf = io.BytesIO()
            sf.write(buf, a, 16000, format="FLAC")
            n += buf.getbuffer().nbytes
        out["flac"] = n / total
    return out
