"""Fast-path evaluation of one model on text chunks + classical baselines.

Usage:
python scripts/run_text.py --model Qwen/Qwen2.5-0.5B --data data/text/enwik8 --n-chunks 488 --out results/qwen05b_enwik8.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compressor import (LMAdapter, baseline_rates, evaluate_model_on_chunks,
                        load_text_chunks)
from compressor.data import CHUNK_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-bytes", type=int, default=10_000_000)
    ap.add_argument("--n-chunks", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    chunks = load_text_chunks(args.data, args.max_bytes, args.chunk_size,
                              args.n_chunks)
    print(f"{len(chunks)} chunks x {args.chunk_size} B")
    print("baselines:", baseline_rates(chunks, "text"))

    adapter = LMAdapter(args.model)
    agg = evaluate_model_on_chunks(adapter, chunks, args.chunk_size,
                                   args.out, args.batch_size)
    print(f"{args.model}: raw_rate={agg['raw_rate']:.4f} "
          f"adjusted_rate={agg['adjusted_rate']:.4f} "
          f"({agg['wall_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
