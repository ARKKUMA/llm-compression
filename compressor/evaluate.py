"""Orchestration: run one model over one set of byte chunks (fast path)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .metrics import adjusted_rate, aggregate, in_context_curve
from .models import LMAdapter


def evaluate_model_on_chunks(adapter: LMAdapter, chunks: list[bytes],
                             chunk_size: int, out_json: str | None = None,
                             batch_size: int = 8) -> dict:
    t0 = time.time()
    results = []
    for i in range(0, len(chunks), batch_size):
        batch = [adapter.encode_bytes(c) for c in chunks[i:i + batch_size]]
        results.extend(adapter.chunk_bits(batch))
    agg = aggregate(results, chunk_size)
    agg.update({
        "model": adapter.info.name,
        "n_params": adapter.info.n_params,
        "adjusted_rate": adjusted_rate(agg["total_bits"], agg["total_bytes"],
                                       adapter.info.param_bytes_fp16),
        "tokens_per_byte": sum(r["n_tokens"] for r in results) / agg["total_bytes"],
        "in_context_curve": in_context_curve(results).tolist(),
        "wall_seconds": time.time() - t0,
    })
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(agg, indent=2))
    return agg
