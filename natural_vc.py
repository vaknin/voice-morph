"""
Voice Morph's "natural" engine: your own voice, higher and smaller.

It changes only pitch and formants (the resonances that make a voice sound big or small),
so the words, accent and intonation are yours. WORLD (pyworld) analyses each 20 ms block
into pitch, spectral envelope and aperiodicity; the pitch contour is scaled (shape kept), the
envelope is stretched along frequency, and a streaming port of WORLD's synthesis turns the
frames back into sound.

Delay: LOOKAHEAD (pitch tracking needs a little future) + one block + a 2 ms pulse lead.
"""

from __future__ import annotations

import collections

import numpy as np
import pyworld as pw
from scipy.signal import lfilter

SR = 16000
FRAME = 80             # 5 ms analysis frames
BLOCK = 320            # 20 ms per process() call
CONTEXT = 3200         # 200 ms analysed per block (300 ms gave the same output, 13% slower)
LOOKAHEAD = 640        # 40 ms: frames closer than this to the newest sample are not final yet
FFT = 1024
PRE = 32               # samples of each pulse response kept before the pulse (2 ms)
F0_FLOOR, F0_CEIL = 60.0, 500.0
NOISE_F0 = 500.0       # pulse rate for unvoiced frames (noise only), as WORLD does
DEFAULT_USER_F0 = 110.0
USER_F0_FRAMES = 3000  # running median of the speaker's pitch over the last 15 s voiced


class NaturalEngine:
    CHUNK = BLOCK

    def __init__(self) -> None:
        self.pitch_ratio_target = 2.0  # target median F0 / speaker median F0 is computed live
        self.target_f0 = 220.0
        self.formant = 1.15
        self.reset()

    # -- parameters -------------------------------------------------------------

    def set_target(self, target_f0: float, formant: float) -> None:
        self.target_f0 = float(target_f0)
        self.formant = float(formant)

    def _pitch_ratio(self) -> float:
        user = float(np.median(self.user_f0)) if len(self.user_f0) > 200 else DEFAULT_USER_F0
        return self.target_f0 / user

    # -- state --------------------------------------------------------------------

    def reset(self) -> None:
        self.inbuf = np.zeros(CONTEXT, dtype=np.float64)
        self.n_in = 0                       # samples received
        self.next_frame = 0                 # absolute index of the next frame to analyse
        self.frames: list[tuple[float, np.ndarray, np.ndarray]] = []  # (f0, sp, ap) by frame
        self.frame0 = 0                     # absolute frame index of self.frames[0]
        self.phase = 0.0
        self.syn_pos = 0                    # samples whose pulses are placed
        self.out = np.zeros(FFT * 4, dtype=np.float64)
        self.out_start = -PRE               # absolute sample index of self.out[0]
        self.emitted = -PRE                 # next output sample to hand out
        self.user_f0: collections.deque[float] = collections.deque(maxlen=USER_F0_FRAMES)
        self.rng = np.random.default_rng(0)
        self.dc_zi = np.zeros(1)

    # -- processing -----------------------------------------------------------------

    def process_chunk(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64)
        self.inbuf = np.concatenate([self.inbuf, x])[-CONTEXT:]
        self.n_in += len(x)
        self._analyse()
        self._synthesise()
        return self._emit()

    def _analyse(self) -> None:
        last = (self.n_in - LOOKAHEAD) // FRAME  # frames up to here are final
        if last < self.next_frame:
            return
        start = self.n_in - len(self.inbuf)      # a multiple of FRAME (blocks are)
        f0, t = pw.dio(self.inbuf, SR, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL,
                       frame_period=FRAME * 1000 / SR)
        f0 = pw.stonemask(self.inbuf, f0, t, SR)
        first_rel = max(0, self.next_frame - start // FRAME)
        last_rel = min(len(f0) - 1, last - start // FRAME)
        if last_rel < first_rel:
            return
        sel = slice(first_rel, last_rel + 1)
        f0s, ts = np.ascontiguousarray(f0[sel]), np.ascontiguousarray(t[sel])
        sp = pw.cheaptrick(self.inbuf, f0s, ts, SR, f0_floor=F0_FLOOR, fft_size=FFT)
        ap = pw.d4c(self.inbuf, f0s, ts, SR, fft_size=FFT)
        self.user_f0.extend(f0s[f0s > 0].tolist())
        ratio, a = self._pitch_ratio(), self.formant
        if abs(a - 1.0) > 1e-3:
            bins = np.arange(sp.shape[1])
            src = np.minimum(bins / a, bins[-1])
            lo = np.floor(src).astype(int)
            hi = np.minimum(lo + 1, bins[-1])
            w = src - lo
            sp = sp[:, lo] * (1 - w) + sp[:, hi] * w
            ap = ap[:, lo] * (1 - w) + ap[:, hi] * w
        for i in range(len(f0s)):
            self.frames.append((f0s[i] * ratio, sp[i], ap[i]))
        self.next_frame = start // FRAME + last_rel + 1

    def _synthesise(self) -> None:
        """Place pulses up to the newest analysed frame (WORLD's synthesis, streamed)."""
        end = (self.frame0 + len(self.frames) - 1) * FRAME
        if end <= self.syn_pos:
            return
        n = end - self.syn_pos
        pos = self.syn_pos + np.arange(n)
        fidx = pos / FRAME - self.frame0
        i0 = np.floor(fidx).astype(int)
        frac = fidx - i0
        f0_frames = np.array([f[0] for f in self.frames])
        fa, fb = f0_frames[i0], f0_frames[np.minimum(i0 + 1, len(self.frames) - 1)]
        voiced = np.where(frac < 0.5, fa, fb) > 0
        f0 = np.where((fa > 0) & (fb > 0), fa * (1 - frac) + fb * frac, np.maximum(fa, fb))
        f0 = np.where(voiced, f0, NOISE_F0)
        phase = self.phase + np.cumsum(2 * np.pi * f0 / SR)
        wraps = np.nonzero(np.diff(np.floor(np.concatenate([[self.phase], phase]) / (2 * np.pi))))[0]
        self.phase = float(phase[-1] % (2 * np.pi))
        self.syn_pos = end
        if len(wraps):
            self._add_pulses(pos[wraps], phase[wraps], f0[wraps], voiced[wraps], fidx[wraps])
        # Frames older than the next pulse's neighbours are no longer needed.
        keep_from = int(np.floor(self.syn_pos / FRAME)) - self.frame0 - 1
        if keep_from > 0:
            del self.frames[:keep_from]
            self.frame0 += keep_from

    def _add_pulses(self, at, phase, f0, voiced, fidx) -> None:
        # Sub-sample pulse position from how far past the wrap the phase already is.
        frac_shift = (phase % (2 * np.pi)) / (2 * np.pi * f0 / SR)
        idx = np.clip(np.rint(fidx).astype(int), 0, len(self.frames) - 1)
        sp = np.stack([self.frames[i][1] for i in idx])
        ap = np.stack([self.frames[i][2] for i in idx])
        ap = np.clip(ap, 0.001, 0.999) ** 2
        ap = np.where(voiced[:, None], ap, 1.0)
        guard = 1e-16
        periodic = _min_phase(np.log(sp * (1 - ap) + guard) / 2)
        w = np.arange(FFT // 2 + 1) * 2 * np.pi / FFT
        periodic = periodic * np.exp(1j * w[None, :] * frac_shift[:, None])
        periodic = np.fft.irfft(periodic, FFT, axis=1)
        periodic[~voiced] = 0.0
        noise_len = np.maximum(1, np.rint(SR / f0)).astype(int)
        noise = self.rng.standard_normal((len(at), FFT))
        noise[np.arange(FFT)[None, :] >= noise_len[:, None]] = 0.0
        aperiodic = np.fft.irfft(_min_phase(np.log(sp * ap + guard) / 2) * np.fft.rfft(noise, axis=1),
                                 FFT, axis=1)
        resp = periodic * np.sqrt(noise_len)[:, None] + aperiodic
        # Keep PRE samples before the pulse (wrapped tail of the minimum-phase response).
        resp = np.concatenate([resp[:, -PRE:], resp[:, : FFT - PRE]], axis=1)
        need = int(at[-1]) - PRE + FFT - self.out_start
        if need > len(self.out):
            self.out = np.concatenate([self.out, np.zeros(need - len(self.out) + FFT)])
        for p, r in zip(at, resp):
            o = int(p) - PRE - self.out_start
            self.out[o : o + FFT] += r

    def _emit(self) -> np.ndarray:
        ready = self.syn_pos - PRE  # pulses after this can still add to earlier samples ≤ PRE
        n = ready - self.emitted
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        o = self.emitted - self.out_start
        y = self.out[o : o + n].copy()
        self.emitted = ready
        drop = self.emitted - self.out_start
        self.out = np.concatenate([self.out[drop:], np.zeros(drop)])
        self.out_start = self.emitted
        # DC blocker: the minimum-phase pulses carry a little DC.
        y, self.dc_zi = lfilter([1.0, -1.0], [1.0, -0.995], y, zi=self.dc_zi)
        return y.astype(np.float32)


def _min_phase(log_amp: np.ndarray) -> np.ndarray:
    """Minimum-phase spectrum (rfft bins) from log amplitudes, via the folded cepstrum."""
    c = np.fft.irfft(log_amp, FFT, axis=1)
    c[:, 1 : FFT // 2] *= 2.0
    c[:, FFT // 2 + 1 :] = 0.0
    return np.exp(np.fft.rfft(c, axis=1))
