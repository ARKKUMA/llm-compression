# LLM Compression Framework

Unified framework for compression-based evaluation of foundation models,
after Delétang et al., *Language Modeling Is Compression* (ICLR 2024).

## Design

Four pluggable modules:

| Module | File | Role |
|---|---|---|
| Model adapter | `compressor/models.py` | any HF causal LM; byte↔token mapping via latin-1 + the model's own BPE |
| Data loaders | `compressor/data.py` | text / image patches / 16-bit PCM audio → uniform byte chunks (default 2048 B) |
| Arithmetic coder | `compressor/coding.py` | 32-bit integer AC over 16-bit-quantized model PMFs |
| Metrics | `compressor/metrics.py` | raw & adjusted compression rate, in-context curves, gzip/LZMA2/PNG/FLAC baselines |

**Two-tier evaluation** (the trick that makes a one-week timeline work):
all large-scale numbers come from the fast path (`chunk_bits`: one batched
forward pass, ideal code length = −log₂ likelihood); the real arithmetic coder
is only used by `scripts/verify_lossless.py` to prove, on small samples, that
actual encode→decode round-trips are lossless and within ~1% of the ideal
length. That verification licenses using log-loss as the compressed size
everywhere else — which is exactly the equivalence the paper is about.

## Setup

```bash
pip install torch transformers numpy pillow soundfile
mkdir -p data && cd data
wget http://mattmahoney.net/dc/enwik8.zip && unzip enwik8.zip   # 100MB text
# image dir: any folder of jpg/png (ImageNet val subset, or CIFAR exported)
# audio dir: LibriSpeech dev-clean (flac)
```

## Usage

```bash
# correctness first (Day 3 in the plan) — CPU-fine, minutes with pythia-70m
python scripts/verify_lossless.py --model EleutherAI/pythia-70m \
    --data data/enwik8 --n-chunks 3 --chunk-size 512

# single model on text + baselines
python scripts/run_text.py --model Qwen/Qwen2.5-0.5B \
    --data data/enwik8 --n-chunks 488 --out results/qwen05b.json

# main experiment: Pythia scaling sweep (Day 4; run on the L20)
python scripts/run_scaling.py --data data/enwik8 --out-dir results/scaling_text
```

Image/audio: swap `load_text_chunks` for `load_image_patch_chunks` /
`load_audio_chunks` in a copy of `run_text.py` (loaders already share the
chunk interface; ~10 lines).

## Notes & pitfalls

- **Determinism**: encoder and decoder must run on the same device with the
  same dtype; `next_pmf` forces fp32 logits for this reason. Verify on the
  machine you'll report on.
- **Chunk-wise baselines**: gzip/LZMA2 are applied per 2048-B chunk, not to the
  concatenated file, matching the LLM's per-chunk setting (this is why gzip
  looks worse here than on whole files — say so in the thesis).
- **Adjusted rate** charges fp16 model weights against the compressed size;
  with ~1 MB of evaluation data it will be dominated by model size, which is
  the point — report both raw and adjusted, and note dataset size explicitly.
- **VRAM**: fp16 Pythia-2.8B fits in 12 GB; run 6.9B+ on the 48 GB card or skip.
