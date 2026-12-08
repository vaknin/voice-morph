"""
Voice Morph's RVC engine: your words, accent and intonation in a teenager's voice.

RVC (Retrieval-based Voice Conversion, v2) keeps what you say (HuBERT content features of
your voice) and how you say it (your pitch contour, measured by RMVPE and shifted up to the
target), and re-synthesises it with a model trained on a teenager's voice. It runs as
ONNX models on the CPU (onnxruntime), streaming like RVC's own realtime GUI and w-okada's
voice changer: every BLOCK of new audio, HuBERT and the generator see the block plus CONTEXT
seconds of the past, the generator synthesises only the new block plus a crossfade
overlap, and SOLA (best-overlap search + crossfade) joins the blocks.

Delay: BLOCK + 60 ms (crossfade and SOLA search) + the compute time of one block; the two
stages (HuBERT+RMVPE, generator) run on two threads, so each only has to finish within
one block. Model files (hubert.onnx, rmvpe.onnx, rmvpe_mel.npy and per voice
<voice>_B<ms>_C<ms>_X<ms>.onnx, the generator exported for this BLOCK/CONTEXT/XFADE) live in
~/.local/share/voicemorph/rvc (Windows: %LOCALAPPDATA%\\voicemorph\\rvc).

Measured 8 Dec on a 63 s Hebrew clip (kurage, boy 14; DNSMOS overall, official offline RVC
3.24): context 1.0 s with block 0.25 s 3.20, block 0.2 s 3.17; context 0.3/0.5 s 3.09/3.10
and Hebrew transcription errors up (CER 16%/11% vs 8%); int8 HuBERT 3.00 (CER 18%); a 100 ms
crossfade, loudness mixing and a pitch median filter brought nothing. Pitch contour kept
(RMVPE log-F0 correlation 0.99).
"""

from __future__ import annotations

import collections
import math
import os
import queue
import sys
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import medfilt, resample_poly

SR = 16000                   # input (HuBERT and RMVPE run at 16 kHz)
OUT_SR = 48000               # output: the generator's 40 kHz, resampled
UP = OUT_SR // SR
CHUNK_SAMPLES = 320          # the daemon's 20 ms blocks
BLOCK_S = 0.25               # new audio per inference
CONTEXT_S = 1.0              # past audio HuBERT sees in front of the block
THREADS = 6                  # onnxruntime intra-op threads, per stage (no spinning)
HUBERT = "hubert.onnx"       # fp32: int8 costs Hebrew intelligibility
XFADE_S = 0.05               # SOLA crossfade
SEARCH = 160                 # 10 ms SOLA search
F0_MEDIAN = 0                # median-filter length (10 ms frames) on the pitch track; 0 = off
# Blocks queued in the two stages before blocks are skipped (come out as silence). A slow
# block or two only delays the voice, which the jitter buffer takes back in the next pause;
# skipping loses syllables, so it is kept for a machine that stays too slow.
MAX_BACKLOG = 4

# Voices: model file stem -> description. Licences/credits: see README in the model folder.
VOICES = {
    "kurage": "boy (Kikoto Kurage, CV: Kikyo Hiroto)",
    "shigure": "boy (Tokina Shigure, CV: Marukoro)",
    "tsukuyomi": "girl (Tsukuyomi-chan, CV: Rei Yumesaki)",
    "amitaro": "girl (Amitaro)",
}
DEFAULT_VOICE = "kurage"

# Speaker pitch, as in natural_vc: median of loud voiced 10 ms frames over the last 15 s.
DEFAULT_USER_F0 = 110.0
USER_F0_FRAMES = 1500
MIN_FRAMES = 50
RETUNE_SEMITONES = 0.25

# Input gate: silence between words is zeroed before RVC, which otherwise turns breath
# and room noise into a voiced "aah". It must never cut into words: soft consonants and
# word ends ("li" in "sheli") sit only 5-10 dB above a quiet microphone's noise floor.
# So it opens at floor + 10 dB (at least OPEN_MIN_DB), stays open down to floor + 4 dB,
# holds HOLD_FRAMES after that, and opens PREROLL_FRAMES early for the soft onset.
OPEN_MIN_DB = -62.0
ABOVE_FLOOR = 10.0 ** (10.0 / 20.0)
STAY_ABOVE_FLOOR = 10.0 ** (4.0 / 20.0)
HOLD_FRAMES = 20             # 10 ms frames
PREROLL_FRAMES = 6
FLOOR_RISE = 1.0012          # per 10 ms frame (~1 dB/s), falls at once
F0_MIN, F0_MAX = 50.0, 1100.0
MEL_MIN, MEL_MAX = 1127 * math.log(1 + F0_MIN / 700), 1127 * math.log(1 + F0_MAX / 700)


def model_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "voicemorph" / "rvc"


def _session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # No busy-waiting between ops: with other programs (or our other stage) busy, spinning
    # threads only steal the cores the working threads need.
    so.add_session_config_entry("session.intra_op.allow_spinning", os.environ.get("VM_RVC_SPIN", "0"))
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class RVCEngine:
    CHUNK = CHUNK_SAMPLES
    OUT_SR = OUT_SR

    def __init__(self, voice: str = DEFAULT_VOICE, block_s: float = BLOCK_S,
                 context_s: float = CONTEXT_S, threads: int = THREADS,
                 hubert: str = HUBERT, xfade_s: float = XFADE_S,
                 f0_median: int = F0_MEDIAN, threaded: bool = True) -> None:
        self.dir = model_dir()
        self.block = int(round(block_s * 100)) * 160
        self.context = int(round(context_s * 100)) * 160
        self.xfade = int(round(xfade_s * 100)) * 160
        # Output runs at OUT_SR: UP output samples per input sample.
        self.oblock, self.oxfade, self.osearch = UP * self.block, UP * self.xfade, UP * SEARCH
        self.f0_median = f0_median
        self.threads = threads
        self.win = self.context + self.xfade + SEARCH + self.block
        self.p_len = self.win // 160
        self.ret = (self.block + self.xfade + SEARCH) // 160
        fe = self.block + 800  # RMVPE input: block + 50 ms, padded to its 32-frame grid
        self.f0_len = 5120 * ((fe - 1) // 5120 + 1) - 160
        self.hubert = _session(self.dir / hubert, threads)
        self.rmvpe = _session(self.dir / "rmvpe.onnx", threads)
        self.mel_basis = np.load(self.dir / "rmvpe_mel.npy")
        self.hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
        cents = 20 * np.arange(360) + 1997.3794084376191
        self.cents = np.pad(cents, (4, 4)).astype(np.float32)
        t = np.linspace(0.0, 1.0, self.oxfade, dtype=np.float32)
        self.fade_in = np.sin(0.5 * np.pi * t) ** 2
        self.fade_out = 1.0 - self.fade_in
        self.target_f0 = 220.0
        self.key = 0.0
        self.user_f0: collections.deque[float] = collections.deque(maxlen=USER_F0_FRAMES)
        self.floor = 10.0 ** (OPEN_MIN_DB / 20.0) / ABOVE_FLOOR
        self.voice = ""
        self.gen = None
        self.lock = threading.Lock()        # stage 1 state (input history, pitch cache)
        self.synth_lock = threading.Lock()  # stage 2 state (generator, SOLA tail)
        self.out_lock = threading.Lock()
        self.threaded = threaded
        self.generation = 0
        # First runs of an ONNX session are slow (memory planning); doing them now keeps
        # them from stalling the first words into a skipped block.
        self.hubert.run(None, {"x": np.zeros((1, self.win), dtype=np.float32)})
        self._f0(np.zeros(self.f0_len, dtype=np.float32))
        self.set_model(voice)
        self.reset()
        self.jobs: queue.Queue = queue.Queue()
        self.synth_jobs: queue.Queue = queue.Queue()
        if threaded:
            # Two stages on two threads: HuBERT+RMVPE of block k+1 run while the generator
            # renders block k, so each stage only has to finish within one block.
            threading.Thread(target=self._analyse_worker, daemon=True, name="rvc-analyse").start()
            threading.Thread(target=self._synth_worker, daemon=True, name="rvc-synth").start()

    # -- interface shared with NaturalEngine ----------------------------------------

    def speaker_f0(self) -> float | None:
        return self._user_f0() if len(self.user_f0) >= MIN_FRAMES else None

    def seed_speaker_f0(self, f0: float) -> None:
        if 50.0 <= f0 <= 400.0:
            self.user_f0.extend([float(f0)] * MIN_FRAMES)
            self._retune(force=True)

    def set_target(self, target_f0: float, formant: float = 1.0) -> None:
        """formant is ignored: the voice model sets the vocal tract."""
        self.target_f0 = float(target_f0)
        self._retune(force=True)

    def set_model(self, name: str) -> None:
        if name not in VOICES:
            raise ValueError(f"unknown RVC voice {name!r}")
        if name == self.voice:
            return
        gen = _session(self.dir / f"{name}_B{self.block // 16}_C{self.context // 16}_X{self.xfade // 16}.onnx", self.threads)
        dim = gen.get_inputs()[0].shape[-1]
        gen.run(None, {  # warm-up, as in __init__
            "feats": np.zeros((1, self.p_len, dim), dtype=np.float32),
            "p_len": np.array([self.p_len], dtype=np.int64),
            "pitch": np.ones((1, self.p_len), dtype=np.int64),
            "pitchf": np.zeros((1, self.p_len), dtype=np.float32),
            "sid": np.array([0], dtype=np.int64),
        })
        with self.synth_lock:
            self.gen, self.voice = gen, name

    def reset(self) -> None:
        with self.lock, self.synth_lock, self.out_lock:
            self.generation += 1
            self.skipped = 0  # blocks skipped because the machine fell behind
            self.pending = np.zeros(0, dtype=np.float32)
            self.output: collections.deque[np.ndarray] = collections.deque()
            self.input_wav = np.zeros(self.win, dtype=np.float32)
            self.cache_pitch = np.ones(1024, dtype=np.int64)
            self.cache_pitchf = np.zeros(1024, dtype=np.float32)
            self.sola = np.zeros(self.oxfade, dtype=np.float32)
            self.silent = True
            self.hold = 0  # gate frames left open after the voice fell under the floor

    def process_chunk(self, block: np.ndarray) -> np.ndarray:
        """Feed any number of 16 kHz samples; returns whatever converted audio is ready
        (at OUT_SR: UP * BLOCK samples per finished block, or nothing). With threaded=True the conversion
        runs on a worker thread, so this returns at once."""
        x = np.asarray(block, dtype=np.float32)
        with self.out_lock:
            self.pending = np.concatenate([self.pending, x])
            ready = []
            while len(self.pending) >= self.block:
                ready.append(self.pending[:self.block])
                self.pending = self.pending[self.block:]
            gen = self.generation
        if not self.threaded:
            outs = [self._convert(b) for b in ready]
            return np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)
        for b in ready:
            self.jobs.put((gen, b))
        with self.out_lock:
            if not self.output:
                return np.zeros(0, dtype=np.float32)
            out = np.concatenate(self.output)
            self.output.clear()
        return out

    # -- internals ---------------------------------------------------------------------

    def _analyse_worker(self) -> None:
        while True:
            gen, b = self.jobs.get()
            if gen != self.generation:
                continue
            # Falling behind (machine busy): skip the networks for this block; it comes out
            # as silence in its place, so the delay does not grow.
            behind = self.jobs.qsize() + self.synth_jobs.qsize() >= MAX_BACKLOG
            self.skipped += behind
            self.synth_jobs.put((gen, self._analyse(b, skip=behind)))

    def _synth_worker(self) -> None:
        while True:
            gen, job = self.synth_jobs.get()
            if gen != self.generation:
                continue
            y = self._synth(job)
            with self.out_lock:
                if gen == self.generation:
                    self.output.append(y)

    def _user_f0(self) -> float:
        return float(np.median(self.user_f0)) if len(self.user_f0) >= MIN_FRAMES else DEFAULT_USER_F0

    def _retune(self, force: bool = False) -> None:
        key = 12.0 * math.log2(self.target_f0 / self._user_f0())
        if force or abs(key - self.key) >= RETUNE_SEMITONES:
            self.key = key

    def _gate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Zero the pauses between words (10 ms frames, 40 ms RMS window); returns the
        gated audio and the mask of loud frames (for measuring the speaker's pitch)."""
        p = np.pad(x, (240, 240))
        sq = np.cumsum(np.concatenate([[0.0], p.astype(np.float64) ** 2]))
        idx = np.arange(len(x) // 160) * 160  # window start in the padded signal
        rms = np.sqrt((sq[idx + 640] - sq[idx]) / 640)
        base = 10.0 ** (OPEN_MIN_DB / 20.0)
        loud = np.empty(len(rms), dtype=bool)
        keep = np.zeros(len(rms), dtype=bool)
        for i, r in enumerate(rms):
            self.floor = max(1e-5, min(float(r), self.floor * FLOOR_RISE))
            loud[i] = r >= max(base, self.floor * ABOVE_FLOOR)
            if loud[i]:
                keep[max(0, i - PREROLL_FRAMES): i + 1] = True
                self.hold = HOLD_FRAMES
            elif self.hold and r >= self.floor * STAY_ABOVE_FLOOR:
                keep[i] = True
                self.hold = HOLD_FRAMES
            elif self.hold:
                keep[i] = True
                self.hold -= 1
        mask = np.zeros(len(x), dtype=np.float32)
        mask[: len(keep) * 160] = np.repeat(keep, 160)
        return x * mask, loud

    def _f0(self, x: np.ndarray) -> np.ndarray:
        """RMVPE pitch (Hz, 0 = unvoiced) per 10 ms frame of x."""
        p = np.pad(x, (512, 512), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(p, 1024)[::160]
        mag = np.abs(np.fft.rfft(frames * self.hann, axis=1)).astype(np.float32)
        mel = np.log(np.maximum(self.mel_basis @ mag.T, 1e-5))[None]
        n = mel.shape[-1]
        mel = np.pad(mel, ((0, 0), (0, 0), (0, 32 * ((n - 1) // 32 + 1) - n)))
        sal = self.rmvpe.run(None, {"mel": mel})[0][0, :n]
        centre = np.argmax(sal, axis=1)
        sal = np.pad(sal, ((0, 0), (4, 4)))
        idx = centre[:, None] + np.arange(9)
        s = np.take_along_axis(sal, idx, axis=1)
        cents = (s * self.cents[idx]).sum(1) / s.sum(1)
        cents[sal.max(1) <= 0.03] = 0
        f0 = 10 * 2 ** (cents / 1200)
        f0[f0 == 10] = 0
        return f0.astype(np.float32)

    def _convert(self, block: np.ndarray) -> np.ndarray:
        return self._synth(self._analyse(block))

    def _analyse(self, block: np.ndarray, skip: bool = False) -> dict | None:
        """Stage 1: gate, pitch (RMVPE), content (HuBERT). None = silence."""
        with self.lock:
            x, loud = self._gate(block)
            w = self.input_wav
            w[:-self.block] = w[self.block:]
            w[-self.block:] = x
            shift = self.block // 160
            self.cache_pitch[:-shift] = self.cache_pitch[shift:]
            self.cache_pitchf[:-shift] = self.cache_pitchf[shift:]
            # Silence in the block and the overlap it crossfades into: no inference.
            if skip or not w[-(self.block + self.xfade + SEARCH):].any():
                self.cache_pitch[-shift:] = 1
                self.cache_pitchf[-shift:] = 0
                return None
            f0 = self._f0(w[-self.f0_len:])
            if self.f0_median > 1:
                f0 = medfilt(f0, self.f0_median).astype(np.float32)
            new = f0[3:-1][-shift:]
            voiced = new[(new > 0) & loud[: len(new)]]
            if len(voiced):
                self.user_f0.extend(voiced.tolist())
                self._retune()
            uv = f0 == 0
            if (~uv).any():
                f0[uv] = np.interp(np.flatnonzero(uv), np.flatnonzero(~uv), f0[~uv])
            f0 = f0 * 2 ** (self.key / 12)
            mel = 1127 * np.log(1 + f0 / 700)
            m = mel > 0
            mel[m] = (mel[m] - MEL_MIN) * 254 / (MEL_MAX - MEL_MIN) + 1
            coarse = np.rint(np.clip(mel, 1, 255)).astype(np.int64)
            self.cache_pitch[4 - len(f0):] = coarse[3:-1]
            self.cache_pitchf[4 - len(f0):] = f0[3:-1]

            feats = self.hubert.run(None, {"x": w[None]})[0]
            feats = np.repeat(np.concatenate([feats, feats[:, -1:]], 1), 2, axis=1)[:, : self.p_len]
            if feats.shape[1] < self.p_len:
                feats = np.pad(feats, ((0, 0), (0, self.p_len - feats.shape[1]), (0, 0)), mode="edge")
            return {
                "feats": feats.astype(np.float32),
                "pitch": self.cache_pitch[None, -self.p_len:].copy(),
                "pitchf": self.cache_pitchf[None, -self.p_len:].copy(),
            }

    def _synth(self, job: dict | None) -> np.ndarray:
        """Stage 2: generator, 40 -> 48 kHz, SOLA crossfade."""
        with self.synth_lock:
            xf = self.oxfade
            if job is None:
                out = np.zeros(self.oblock, dtype=np.float32)
                if not self.silent:
                    out[:xf] = self.sola * self.fade_out
                self.silent = True
                self.sola[:] = 0
                return out
            self.silent = False
            audio = self.gen.run(None, {
                "feats": job["feats"],
                "p_len": np.array([self.p_len], dtype=np.int64),
                "pitch": job["pitch"],
                "pitchf": job["pitchf"],
                "sid": np.array([0], dtype=np.int64),
            })[0].reshape(-1)
            y = resample_poly(audio, 6, 5).astype(np.float32)  # 40 kHz -> 48 kHz

            # SOLA: find where the new audio best continues the previous block's tail.
            seg = y[: xf + self.osearch]
            nom = np.correlate(seg, self.sola, "valid")
            sq = np.cumsum(np.concatenate([[0.0], seg.astype(np.float64) ** 2]))
            den = np.sqrt(sq[xf:] - sq[:-xf] + 1e-8)
            off = int(np.argmax(nom / den))
            y = y[off:]
            y[:xf] = y[:xf] * self.fade_in + self.sola * self.fade_out
            self.sola = y[self.oblock: self.oblock + xf].copy()
            return y[: self.oblock].copy()
