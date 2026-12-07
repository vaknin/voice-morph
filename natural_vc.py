"""
Voice Morph's engine: your own voice, higher and smaller.

It changes only pitch and formants (the resonances that make a voice sound big or small),
so the words, accent and intonation are yours. Rubber Band (R3 engine, real-time mode,
short window) shifts the pitch and scales the formants on 20 ms blocks.

Measured 7 Dec on a HyperX SoloCast recording (DNSMOS overall, source 2.68): Rubber Band
2.40 (boy 14) / 2.23 (girl 12), Praat PSOLA 2.29 / 2.40 offline, our streamed WORLD vocoder
1.86 / 1.65. The pitch ratio is target / your median pitch, which WORLD's DIO tracker
measures on loud voiced frames only (room noise read as pitch would drag it down).
"""

from __future__ import annotations

import collections
import math

import numpy as np
import pylibrb as rb
import pyworld as pw

SR = 16000
BLOCK = 320                 # 20 ms per process() call
TRACK = 3200                # pitch-track the speaker every 200 ms
VOICED_RMS = 10 ** (-45 / 20)
DEFAULT_USER_F0 = 110.0
USER_F0_FRAMES = 1500       # median over the last 15 s of voiced 10 ms frames
MIN_FRAMES = 100            # 1 s of voiced speech before trusting the median
RETUNE_SEMITONES = 0.25     # move the pitch ratio only when it changes this much


class NaturalEngine:
    CHUNK = BLOCK

    def __init__(self) -> None:
        self.target_f0 = 220.0
        self.formant = 1.15
        # The speaker's pitch is kept across ON/OFF: it is the same person.
        self.user_f0: collections.deque[float] = collections.deque(maxlen=USER_F0_FRAMES)
        self.reset()

    def set_target(self, target_f0: float, formant: float) -> None:
        self.target_f0 = float(target_f0)
        self.formant = float(formant)
        self.stretcher.formant_scale = self.formant
        self._retune(force=True)

    def reset(self) -> None:
        opts = (rb.Option.PROCESS_REALTIME | rb.Option.ENGINE_FINER
                | rb.Option.FORMANT_PRESERVED | rb.Option.WINDOW_SHORT)
        self.stretcher = rb.RubberBandStretcher(
            sample_rate=SR, channels=1, options=opts, initial_pitch_scale=self._ratio())
        self.stretcher.formant_scale = self.formant
        self.track = np.zeros(0, dtype=np.float64)

    def _user_f0(self) -> float:
        return float(np.median(self.user_f0)) if len(self.user_f0) >= MIN_FRAMES else DEFAULT_USER_F0

    def _ratio(self) -> float:
        return self.target_f0 / self._user_f0()

    def _retune(self, force: bool = False) -> None:
        ratio = self._ratio()
        if force or abs(12 * math.log2(ratio / self.stretcher.pitch_scale)) >= RETUNE_SEMITONES:
            self.stretcher.pitch_scale = ratio

    def _track_pitch(self, x: np.ndarray) -> None:
        self.track = np.concatenate([self.track, x.astype(np.float64)])
        if len(self.track) < TRACK:
            return
        y, self.track = self.track, np.zeros(0, dtype=np.float64)
        f0, t = pw.dio(y, SR, f0_floor=60.0, f0_ceil=500.0, frame_period=10.0)
        f0 = pw.stonemask(y, f0, t, SR)
        centre = (t * SR).astype(int)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 160), 320)[centre]
        loud = np.sqrt(np.mean(frames * frames, axis=1)) > VOICED_RMS
        self.user_f0.extend(f0[(f0 > 0) & loud].tolist())
        self._retune()

    def process_chunk(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float32)
        self._track_pitch(x)
        self.stretcher.process(x[None, :].copy())
        n = self.stretcher.available()
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(self.stretcher.retrieve(n)[0], dtype=np.float32)
