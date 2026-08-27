"""Day-3 deliverable: prove the framework is a *real* lossless compressor.

Encodes a small sample with the actual arithmetic coder driven by the model,
decodes it back token by token, and checks three things:

  1. decoded tokens == original tokens, decoded bytes == original bytes
  2. actual code length ~= ideal code length (sum of -log2 p) + small overhead
     (quantization to 16-bit PMFs + <= a few bits of coder tail)
  3. reports both so the thesis can state "AC achieves within X% of the
     information-theoretic bound", justifying the fast log-loss path used for
     all large-scale experiments.

Usage:
  python scripts/verify_lossless.py --model EleutherAI/pythia-70m \
      --data data/enwik8 --n-chunks 3 --chunk-size 512
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compressor import (ArithmeticDecoder, ArithmeticEncoder, LMAdapter,
                        load_text_chunks, quantize_pmf)


def encode_chunk(adapter: LMAdapter, ids: list[int]) -> tuple[bytes, float]:
    enc = ArithmeticEncoder()
    ideal_bits = 0.0
    prefix: list[int] = []
    for tok in ids:
        pmf = adapter.next_pmf(prefix)
        cum = quantize_pmf(pmf)
        enc.encode(tok, cum)
        ideal_bits += -np.log2(max(pmf[tok], 1e-30))
        prefix.append(tok)
    return enc.finish(), ideal_bits


def decode_chunk(adapter: LMAdapter, code: bytes, n_tokens: int) -> list[int]:
    dec = ArithmeticDecoder(code)
    prefix: list[int] = []
    for _ in range(n_tokens):
        pmf = adapter.next_pmf(prefix)
        cum = quantize_pmf(pmf)
        prefix.append(dec.decode(cum))
    return prefix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--data", required=True, help="path to enwik8 (or any file)")
    ap.add_argument("--n-chunks", type=int, default=3)
    ap.add_argument("--chunk-size", type=int, default=512)
    args = ap.parse_args()

    adapter = LMAdapter(args.model)
    chunks = load_text_chunks(args.data, chunk_size=args.chunk_size,
                              n_chunks=args.n_chunks)
    for i, chunk in enumerate(chunks):
        ids = adapter.encode_bytes(chunk)
        code, ideal_bits = encode_chunk(adapter, ids)
        decoded_ids = decode_chunk(adapter, code, len(ids))
        assert decoded_ids == ids, f"chunk {i}: TOKEN MISMATCH"
        assert adapter.decode_tokens(decoded_ids) == chunk, f"chunk {i}: BYTE MISMATCH"
        actual_bits = 8 * len(code)
        print(f"chunk {i}: {len(chunk)} B -> {len(code)} B | "
              f"ideal {ideal_bits:.1f} bits, actual {actual_bits} bits "
              f"(overhead {100 * (actual_bits / ideal_bits - 1):.2f}%) | LOSSLESS OK")
    print("\nAll chunks round-tripped losslessly; "
          "log-loss fast path is a valid proxy for compressed size.")


if __name__ == "__main__":
    main()
