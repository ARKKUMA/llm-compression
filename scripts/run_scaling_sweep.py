"""Main scaling experiment: Pythia suite x nested data scales, one pass each.

Key efficiency trick: the 0.1MB / 1MB / 10MB slices are *prefixes* of the same
enwik8 stream, and chunks are compressed independently. So each model is
evaluated ONCE on the largest scale's chunk list (kept in file order), and the
smaller scales' numbers are aggregated from the per-chunk results of the
corresponding prefix — a >10x saving over re-running per scale.

Outputs per model: results/<out-dir>/<model>.json with per-scale metrics.
Combined:          results/<out-dir>/summary.json  (input for plot_scaling.py)
Baselines:         results/<out-dir>/baselines.json (gzip/LZMA2 per scale)

Usage (L20; ~1-2h with --large):
  python scripts/run_scaling_sweep.py --data data/text/enwik8 \
      --out-dir results/scaling_text            # 70m..2.8b
  python scripts/run_scaling_sweep.py --data data/text/enwik8 \
      --out-dir results/scaling_text --large    # + 6.9b, 12b
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compressor import LMAdapter, baseline_rates, load_text_chunks
from compressor.data import CHUNK_SIZE
from compressor.metrics import adjusted_rate, aggregate, in_context_curve

PYTHIA = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
          "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
          "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]
PYTHIA_LARGE = ["EleutherAI/pythia-6.9b", "EleutherAI/pythia-12b"]

SCALES_MB = [0.1, 1.0, 10.0]  # nested prefixes of the same file


def scale_metrics(chunk_results: list[dict], n_chunks: int, chunk_size: int,
                  model_bytes: int) -> dict:
    sub = chunk_results[:n_chunks]
    agg = aggregate(sub, chunk_size)
    agg["adjusted_rate"] = adjusted_rate(agg["total_bits"], agg["total_bytes"],
                                         model_bytes)
    agg["tokens_per_byte"] = (sum(r["n_tokens"] for r in sub)
                              / agg["total_bytes"])
    agg["in_context_curve"] = in_context_curve(sub).tolist()
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--large", action="store_true",
                    help="also run pythia-6.9b and 12b (needs ~28GB VRAM)")
    ap.add_argument("--scales-mb", nargs="*", type=float, default=SCALES_MB)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", default="results/scaling_text")
    args = ap.parse_args()

    models = args.models or (PYTHIA + (PYTHIA_LARGE if args.large else []))
    scales = sorted(args.scales_mb)
    scale_bytes = [int(s * 1_000_000) for s in scales]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ordered chunks of the largest prefix; smaller scales = list prefixes
    chunks = load_text_chunks(args.data, max_bytes=scale_bytes[-1],
                              chunk_size=args.chunk_size, n_chunks=None)
    n_per_scale = [b // args.chunk_size for b in scale_bytes]
    print(f"{len(chunks)} chunks total; per-scale counts: {n_per_scale}")

    # classical baselines per scale (cheap, do once)
    baselines = {f"{s}MB": baseline_rates(chunks[:n], "text")
                 for s, n in zip(scales, n_per_scale)}
    (out_dir / "baselines.json").write_text(json.dumps(baselines, indent=2))
    print("baselines:", baselines)

    summary = []
    for name in models:
        t0 = time.time()
        adapter = LMAdapter(name, dtype=torch.float16)
        results = []
        for i in range(0, len(chunks), args.batch_size):
            batch = [adapter.encode_bytes(c)
                     for c in chunks[i:i + args.batch_size]]
            results.extend(adapter.chunk_bits(batch))
        entry = {
            "model": name,
            "n_params": adapter.info.n_params,
            "param_bytes_fp16": adapter.info.param_bytes_fp16,
            "wall_seconds": time.time() - t0,
            "scales": {f"{s}MB": scale_metrics(results, n, args.chunk_size,
                                               adapter.info.param_bytes_fp16)
                       for s, n in zip(scales, n_per_scale)},
        }
        (out_dir / f"{name.split('/')[-1]}.json").write_text(
            json.dumps(entry, indent=2))
        summary.append(entry)
        # incremental write: a crash/OOM on a later model loses nothing
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        largest = entry["scales"][f"{scales[-1]}MB"]
        print(f"{name}: raw={largest['raw_rate']:.4f} "
              f"bpb={largest['bits_per_byte']:.4f} "
              f"({entry['wall_seconds']:.0f}s)")
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir}/summary.json — "
          f"next: python scripts/plot_scaling.py --in-dir {out_dir}")


if __name__ == "__main__":
    main()
