from .coding import ArithmeticDecoder, ArithmeticEncoder, quantize_pmf
from .data import chunk_bytes, load_audio_chunks, load_image_patch_chunks, load_text_chunks
from .metrics import adjusted_rate, aggregate, baseline_rates, in_context_curve, raw_rate


def __getattr__(name):  # lazy: torch/transformers only when actually needed
    if name == "LMAdapter":
        from .models import LMAdapter
        return LMAdapter
    if name == "evaluate_model_on_chunks":
        from .evaluate import evaluate_model_on_chunks
        return evaluate_model_on_chunks
    raise AttributeError(name)
