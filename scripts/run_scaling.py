"""Day-4 main experiment: Pythia suite scaling sweep on one modality.

Same tokenizer and training data across the whole suite -> clean measurement
of where the adjusted compression rate turns around as model size grows.

Usage:
  python scripts/run_scaling.py --data data/enwik8 --n-chunks 488 \
      --out-dir results/scaling_text
  (add --models ... to override; 12GB VRAM handles up to 2.8b in fp16)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compressor import LMAdapter, evaluate_model_on_chunks, load_text_chunks
from compressor.data import CHUNK_SIZE

PYTHIA = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
          "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
          "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="*", default=PYTHIA)
    ap.add_argument("--n-chunks", type=int, default=488)  # ~1MB at 2048B
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", default="results/scaling")
    args = ap.parse_args()

    chunks = load_text_chunks(args.data, chunk_size=args.chunk_size,
                              n_chunks=args.n_chunks)
    summary = []
    for name in args.models:
        adapter = LMAdapter(name, dtype=torch.float16)
        out = Path(args.out_dir) / f"{name.split('/')[-1]}.json"
        agg = evaluate_model_on_chunks(adapter, chunks, args.chunk_size,
                                       str(out), args.batch_size)
        summary.append({k: agg[k] for k in
                        ("model", "n_params", "raw_rate", "adjusted_rate")})
        print(summary[-1])
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    Path(args.out_dir, "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
