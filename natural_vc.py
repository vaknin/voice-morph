"""
Voice Morph's DSP engine (the fallback when the RVC voice models are not installed): your
own voice, higher and smaller.

It changes only pitch and formants (the resonances that make a voice sound big or small),
so the words, accent and intonation are yours. Rubber Band (R3 engine, real-time mode,
short window) shifts the pitch and scales the formants on 20 ms blocks.

Measured 7 Dec on a HyperX SoloCast recording (DNSMOS overall, source 2.68): Rubber Band
2.40 (boy 14) / 2.23 (girl 12), Praat PSOLA 2.29 / 2.40 offline, our streamed WORLD vocoder
1.86 / 1.65.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pylibrb as rb

SR = 16000
BLOCK = 320                 # 20 ms per process() call
# Formant scale per semitone of pitch shift: teen targets measured as +8.7 st with formants
# x1.10 (boy, 14) and +19.5 st with x1.18 (girl, 14), from an adult man.
FORMANT_PER_SEMITONE = 0.009


class Voice(NamedTuple):
    name: str
    key: float  # semitones: the default, and the slider's range
    lo: float
    hi: float


class NaturalEngine:
    CHUNK = BLOCK
    OUT_SR = SR  # the daemon upsamples it for playback
    voices = {"shift": Voice("Pitch shift", 9.0, 0.0, 24.0)}

    def __init__(self) -> None:
        self.key = 0.0
        self.reset()

    def set_key(self, semitones: float) -> None:
        self.key = float(semitones)
        self._apply_key()

    def reset(self) -> None:
        opts = (rb.Option.PROCESS_REALTIME | rb.Option.ENGINE_FINER
                | rb.Option.FORMANT_PRESERVED | rb.Option.WINDOW_SHORT)
        self.stretcher = rb.RubberBandStretcher(sample_rate=SR, channels=1, options=opts)
        self._apply_key()

    def _apply_key(self) -> None:
        ratio = 2.0 ** (self.key / 12.0)
        self.stretcher.pitch_scale = ratio
        # Rubber Band's formant scale applies on top of the pitch shift (1 / pitch scale
        # keeps the original formants), so the wanted formant scale is divided by it.
        # Setting the wanted scale itself moved formants by pitch x formant (7 Dec: x3.5
        # for a girl's voice, "sounds like an alien").
        self.stretcher.formant_scale = (1.0 + FORMANT_PER_SEMITONE * self.key) / ratio

    def process_chunk(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float32)
        self.stretcher.process(x[None, :].copy())
        n = self.stretcher.available()
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(self.stretcher.retrieve(n)[0], dtype=np.float32)

    def render(self, x: np.ndarray) -> np.ndarray:
        """Convert a recorded take (16 kHz) from a fresh state; returns 16 kHz audio."""
        self.reset()
        x = np.concatenate([np.asarray(x, dtype=np.float32), np.zeros(SR // 2, dtype=np.float32)])
        out = [self.process_chunk(x[i:i + BLOCK]) for i in range(0, len(x) - BLOCK + 1, BLOCK)]
        self.reset()
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
