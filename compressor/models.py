"""Model adapter: any HuggingFace causal LM as a predictive compressor.

Two paths, matching the two-tier evaluation strategy:

  * ``chunk_bits`` — FAST path. One batched forward pass per chunk, returns the
    ideal code length in bits (= negative log2-likelihood). Used for all
    large-scale experiments. By Shannon / arithmetic-coding optimality this is
    the compressed size up to a few bits of coder overhead.

  * ``next_pmf`` — SLOW path. Step-wise next-token distribution for driving the
    real arithmetic coder in verify_lossless.py. fp32 on a fixed device so the
    encoder and decoder see bit-identical probabilities.

Byte <-> token mapping: raw bytes are decoded via latin-1 into a string whose
code points are exactly the byte values (0..255), then tokenized with the
model's own tokenizer. Modern byte-level BPE tokenizers (GPT-2/NeoX/Llama/Qwen)
encode any such string losslessly, so bytes -> tokens -> bytes round-trips.
This mirrors the paper's use of the LM tokenizer as "pre-compression".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def bytes_to_text(data: bytes) -> str:
    return data.decode("latin-1")


def text_to_bytes(text: str) -> bytes:
    return text.encode("latin-1")


@dataclass
class ModelInfo:
    name: str
    n_params: int
    param_bytes_fp16: int  # for the adjusted compression rate


class LMAdapter:
    def __init__(self, model_name: str, device: str | None = None,
                 dtype: torch.dtype = torch.float32):
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype).to(self.device).eval()
        self.bos_id = (self.tokenizer.bos_token_id
                       if self.tokenizer.bos_token_id is not None
                       else self.tokenizer.eos_token_id)
        n = sum(p.numel() for p in self.model.parameters())
        self.info = ModelInfo(model_name, n, 2 * n)

    # ---------- byte/token mapping ----------

    def encode_bytes(self, data: bytes) -> list[int]:
        return self.tokenizer.encode(bytes_to_text(data), add_special_tokens=False)

    def decode_tokens(self, ids: list[int]) -> bytes:
        return text_to_bytes(self.tokenizer.decode(ids, skip_special_tokens=False))

    # ---------- FAST path: ideal code length ----------

    @torch.no_grad()
    def chunk_bits(self, batch_ids: list[list[int]]) -> list[dict]:
        """Ideal code length per chunk, conditioning each token on all previous
        ones (first token conditioned on BOS). Returns bits and the
        per-position bit curve for in-context-learning plots."""
        results = []
        for ids in batch_ids:  # ragged; loop is fine, model call dominates
            x = torch.tensor([[self.bos_id] + ids], device=self.device)
            logits = self.model(x).logits[0, :-1].float()  # predict ids[0..]
            logp = torch.log_softmax(logits, dim=-1)
            tgt = torch.tensor(ids, device=self.device)
            token_bits = (-logp[torch.arange(len(ids)), tgt] / np.log(2.0))
            results.append({
                "bits": float(token_bits.sum()),
                "per_token_bits": token_bits.cpu().numpy(),
                "n_tokens": len(ids),
            })
        return results

    # ---------- SLOW path: step-wise PMF for real AC ----------

    @torch.no_grad()
    def next_pmf(self, prefix_ids: list[int]) -> np.ndarray:
        """fp32 next-token PMF given BOS + prefix. Deterministic for a fixed
        device; used by both AC encoder and decoder."""
        x = torch.tensor([[self.bos_id] + prefix_ids], device=self.device)
        logits = self.model(x).logits[0, -1].float()
        return torch.softmax(logits, dim=-1).cpu().numpy()
