"""Integer arithmetic coding over model-predicted PMFs.

Standard 32-bit register arithmetic coder (Witten/Neal/Cleary style, following
the structure popularised by Nayuki's reference implementation). The encoder
and decoder must be driven by *identical* probability sequences — i.e. the same
model, same dtype (fp32), same device — otherwise decoding diverges.

PMFs from the model are quantized to integer frequencies summing to 2**PMF_BITS,
with every symbol clamped to frequency >= 1 so any token remains decodable.
"""
from __future__ import annotations

import numpy as np

CODE_BITS = 32
FULL = (1 << CODE_BITS) - 1          # 0xFFFFFFFF
HALF = 1 << (CODE_BITS - 1)
QUARTER = 1 << (CODE_BITS - 2)
PMF_BITS = 20                        # frequency precision per step
# NB: must stay well below CODE_BITS - 2 so intervals never collapse; with a
# ~50k vocab, 16 bits would waste ~77% of frequency mass on the >=1 floor.
PMF_TOTAL = 1 << PMF_BITS


def quantize_pmf(probs: np.ndarray) -> np.ndarray:
    """float PMF -> integer cumulative frequency table of length V+1.

    Guarantees: cum[0] == 0, cum[-1] == PMF_TOTAL, all per-symbol freqs >= 1.
    Deterministic given identical float input.
    """
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    v = p.size
    if v >= PMF_TOTAL:
        raise ValueError(f"vocab {v} >= PMF_TOTAL {PMF_TOTAL}; raise PMF_BITS")
    s = p.sum()
    p = np.full(v, 1.0 / v) if s <= 0 else p / s
    freqs = np.floor(p * (PMF_TOTAL - v)).astype(np.int64) + 1  # each >= 1
    # distribute the remainder to the largest-probability symbols
    remainder = PMF_TOTAL - int(freqs.sum())
    if remainder > 0:
        top = np.argsort(-p)[:remainder]
        freqs[top] += 1
    elif remainder < 0:  # cannot happen with floor(), kept as a guard
        raise RuntimeError("quantization overflow")
    cum = np.zeros(v + 1, dtype=np.int64)
    np.cumsum(freqs, out=cum[1:])
    return cum


class BitWriter:
    def __init__(self):
        self._bits: list[int] = []

    def write(self, bit: int):
        self._bits.append(bit)

    def __len__(self):
        return len(self._bits)

    def to_bytes(self) -> bytes:
        bits = self._bits + [0] * (-len(self._bits) % 8)
        out = bytearray()
        for i in range(0, len(bits), 8):
            byte = 0
            for b in bits[i:i + 8]:
                byte = (byte << 1) | b
            out.append(byte)
        return bytes(out)


class BitReader:
    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    def read(self) -> int:
        """Returns 0 past the end (standard AC convention)."""
        if self._pos >= 8 * len(self._data):
            self._pos += 1
            return 0
        byte = self._data[self._pos >> 3]
        bit = (byte >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return bit


class ArithmeticEncoder:
    def __init__(self):
        self.low = 0
        self.high = FULL
        self.pending = 0
        self.out = BitWriter()

    def _emit(self, bit: int):
        self.out.write(bit)
        for _ in range(self.pending):
            self.out.write(bit ^ 1)
        self.pending = 0

    def encode(self, symbol: int, cum: np.ndarray):
        total = int(cum[-1])
        span = self.high - self.low + 1
        self.high = self.low + (span * int(cum[symbol + 1])) // total - 1
        self.low = self.low + (span * int(cum[symbol])) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return self.out.to_bytes()


class ArithmeticDecoder:
    def __init__(self, data: bytes):
        self.reader = BitReader(data)
        self.low = 0
        self.high = FULL
        self.code = 0
        for _ in range(CODE_BITS):
            self.code = (self.code << 1) | self.reader.read()

    def decode(self, cum: np.ndarray) -> int:
        total = int(cum[-1])
        span = self.high - self.low + 1
        value = ((self.code - self.low + 1) * total - 1) // span
        symbol = int(np.searchsorted(cum, value, side="right")) - 1
        self.high = self.low + (span * int(cum[symbol + 1])) // total - 1
        self.low = self.low + (span * int(cum[symbol])) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.code = (self.code << 1) | self.reader.read()
        return symbol
