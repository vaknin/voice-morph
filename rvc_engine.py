"""
Voice Morph's RVC engine: your words, accent and intonation in another voice.

RVC (Retrieval-based Voice Conversion, v2) keeps what you say (HuBERT content features of
your voice) and how you say it (your pitch contour, measured by RMVPE and shifted up to the
target), and re-synthesises it with a model trained on the other voice. It runs as
ONNX models on the CPU (OpenVINO, which ran the generator ~35% and HuBERT ~30% faster than
onnxruntime here), streaming like RVC's own realtime GUI and w-okada's voice changer: every
BLOCK of new audio, HuBERT and the generator see the block plus CONTEXT seconds of the past,
the generator synthesises only the new block plus a crossfade overlap, and SOLA
(best-overlap search + crossfade) joins the blocks.

Delay: BLOCK + 60 ms (crossfade and SOLA search) + the compute time of one block (~0.3 s on a
Ryzen 7 5700U) + the player's margin; ~1 s in all. All three networks run one after the
other on one worker thread with all THREADS. The compute per block barely depends on the
block (HuBERT and the generator see the whole 1 s context every time): 0.5 s blocks keep it
at ~60% of real time on that laptop; 0.25/0.35 s blocks took 80-110% and lost audio.
Model files (hubert.onnx, rmvpe.onnx, rmvpe_mel.npy and, per voice, <id>_B<ms>_C<ms>_X<ms>.onnx, the
generator exported for this BLOCK/CONTEXT/XFADE) live in ~/.local/share/voicemorph/rvc
(Windows: %LOCALAPPDATA%\\voicemorph\\rvc).

The key is fixed (set_key, the app's slider): the voice never drifts with the speaker's
pitch. Measured 8 Dec on a 63 s Hebrew clip (DNSMOS overall, official offline RVC 3.24):
context 1.0 s with block 0.25 s 3.20; context 0.3/0.5 s 3.09/3.10 and Hebrew transcription
errors up (CER 16%/11% vs 8%); with 0.5 s blocks context 1.5 s measured the same as 1.0 s and
2.0 s worse (3.15); int8 HuBERT 3.00 (CER 18%); a 100 ms crossfade, loudness mixing, a pitch
median filter and +12/+18 dB of input gain (the model's output level and quality do not
depend on it) brought nothing. Streamed pitch matches whole-file RMVPE (median 0.02
semitones, 2% of voiced frames over 1 semitone off).
"""

from __future__ import annotations

import collections
import math
import os
import queue
import sys
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np
import openvino as ov
import pylibrb as rb
from scipy.signal import butter, resample_poly, sosfilt

SR = 16000                   # input (HuBERT and RMVPE run at 16 kHz)
OUT_SR = 48000               # output: the generator's own rate (Voice.sr), resampled
UP = OUT_SR // SR
CHUNK_SAMPLES = 320          # the daemon's 20 ms blocks
BLOCK_S = 0.5                # new audio per inference
CONTEXT_S = 1.0              # past audio HuBERT sees in front of the block
THREADS = 8                  # OpenVINO inference threads
HUBERT = "hubert.onnx"       # fp32: int8 costs Hebrew intelligibility
XFADE_S = 0.05               # SOLA crossfade
SEARCH = 160                 # 10 ms SOLA search
# Blocks queued before blocks are skipped (come out unconverted, as the dry input). A slow
# block or two only delays the voice, which the jitter buffer takes back in the next quiet
# stretch; skipping is kept for a machine that stays too slow.
MAX_BACKLOG = 4


class Voice(NamedTuple):
    name: str    # shown in the app
    sr: int      # the generator's output rate
    key: float   # semitones: where it measured best for an adult man's voice (~80 Hz)
    lo: float    # the slider's range: where it stays natural
    hi: float


# The voices, in the app's order; those whose model file is installed are offered. A voice
# is in this list only if it measured like Kurage on Aviv's 63 s Hebrew clip (his voice
# ~80 Hz): DNSMOS, DNSMOS of every 2 s stretch (mean and 10th percentile) and Hebrew CER.
# Licences and credits: README in the model folder.
VOICES = {
    # Kikoto Kurage (CV: Kikyo Hiroto). Swept at +3..+18: +12 (output ~160 Hz) scored best
    # and most even (DNSMOS 3.29, local mean 2.91, 10th percentile 2.59, CER 5.6%).
    "kurage": Voice("Teen boy", 40000, 12.0, 9.0, 15.0),
}

# No input gate: every sound of the input goes through the voice model, breaths, laughs,
# coughs and the room included. The voice model only re-voices speech: for laughs, coughs,
# sighs, a held "mmm" or noise its HuBERT features are nothing it has learned, and it goes
# (nearly) silent; on Aviv's 63 s Hebrew clip official offline RVC left 2.5 s of a sound
# between two words out, with every voice model. Where the model's output is FILL_FROM_DB or
# more under the input, the input shifted to the same key by Rubber Band (formants scaled
# with it) is mixed in, all of it from FILL_FULL_DB down: those sounds come through at the
# voice's pitch, not re-voiced, and nothing goes missing (skipped blocks too). Measured on
# the clip (key +12): 7% of loud frames filled; DNSMOS 3.26 and CER 5.9% with the room's
# steady noise filled too, the same as without it; a fill from -12 dB measured the same.
FILL_FROM_DB = -20.0
FILL_FULL_DB = -30.0
# Input high-pass: breath blasts and bumps on the microphone are mostly below 50 Hz; the model
# drops them, so the dry fill played them back as a muddy rumble (on the 63 s clip, 2/3 of
# the filled frames). Measured: DNSMOS 3.10 -> 3.27, filled frames 20% -> 7%.
HIGHPASS_HZ = 80.0
SHIFT_CONTEXT = 1600  # 100 ms of input in front of what is shifted
FORMANT_PER_SEMITONE = 0.009  # as natural_vc
F0_MIN, F0_MAX = 50.0, 1100.0
MEL_MIN, MEL_MAX = 1127 * math.log(1 + F0_MIN / 700), 1127 * math.log(1 + F0_MAX / 700)


def model_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "voicemorph" / "rvc"


class _Net:
    """An ONNX model compiled by OpenVINO for this CPU, in full float32 precision."""

    def __init__(self, path: Path, threads: int) -> None:
        model = ov.Core().compile_model(str(path), "CPU", {
            "INFERENCE_NUM_THREADS": threads,
            "INFERENCE_PRECISION_HINT": "f32",
            "PERFORMANCE_HINT": "LATENCY",
        })
        self.request = model.create_infer_request()

    def run(self, feeds: dict) -> np.ndarray:
        """The model's first output."""
        return self.request.infer(feeds)[0]


class RVCEngine:
    CHUNK = CHUNK_SAMPLES
    OUT_SR = OUT_SR

    def __init__(self, voice: str | None = None, block_s: float = BLOCK_S, context_s: float = CONTEXT_S,
                 threads: int = THREADS, xfade_s: float = XFADE_S, threaded: bool = True) -> None:
        self.dir = model_dir()
        self.threads = threads
        self.block = int(round(block_s * 100)) * 160
        self.context = int(round(context_s * 100)) * 160
        self.xfade = int(round(xfade_s * 100)) * 160
        # Output runs at OUT_SR: UP output samples per input sample.
        self.oblock, self.oxfade, self.osearch = UP * self.block, UP * self.xfade, UP * SEARCH
        self.win = self.context + self.xfade + SEARCH + self.block
        self.p_len = self.win // 160
        fe = self.block + 800  # RMVPE input: block + 50 ms, padded to its 32-frame grid
        self.f0_len = 5120 * ((fe - 1) // 5120 + 1) - 160
        self.hubert = _Net(self.dir / HUBERT, threads)
        self.rmvpe = _Net(self.dir / "rmvpe.onnx", threads)
        self.mel_basis = np.load(self.dir / "rmvpe_mel.npy")
        self.hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
        cents = 20 * np.arange(360) + 1997.3794084376191
        self.cents = np.pad(cents, (4, 4)).astype(np.float32)
        t = np.linspace(0.0, 1.0, self.oxfade, dtype=np.float32)
        self.fade_in = np.sin(0.5 * np.pi * t) ** 2
        self.fade_out = 1.0 - self.fade_in
        self.hp_sos = butter(4, HIGHPASS_HZ, "highpass", fs=SR, output="sos")
        self.shape = f"_B{self.block // 16}_C{self.context // 16}_X{self.xfade // 16}"
        self.voices = {i: v for i, v in VOICES.items() if (self.dir / f"{i}{self.shape}.onnx").exists()}
        if not self.voices:
            raise FileNotFoundError(f"no voice model for {self.shape} in {self.dir}")
        self.voice = voice if voice in self.voices else next(iter(self.voices))
        self.key = self.voices[self.voice].key
        self.gen, self.gen_sr = self._load(self.voice), self.voices[self.voice].sr
        self.voice_lock = threading.Lock()  # one voice loads at a time
        self.lock = threading.Lock()        # analysis state (input history, pitch cache)
        self.synth_lock = threading.Lock()  # synthesis state (generator, SOLA tail)
        self.out_lock = threading.Lock()
        self.threaded = threaded
        self.generation = 0
        # First runs of a compiled model are slow (memory planning); doing them now keeps
        # them from stalling the first words into a skipped block.
        self.hubert.run({"x": np.zeros((1, self.win), dtype=np.float32)})
        self._f0(np.zeros(self.f0_len, dtype=np.float32))
        self.reset()
        self.jobs: queue.Queue = queue.Queue()
        if threaded:
            threading.Thread(target=self._worker, daemon=True, name="rvc").start()

    # -- interface -------------------------------------------------------------------

    def set_voice(self, voice: str) -> None:
        """Switch to another installed voice. Loading its model takes a second or two; audio
        keeps flowing in the old voice meanwhile."""
        with self.voice_lock:
            if voice == self.voice:
                return
            gen = self._load(voice)
            with self.synth_lock:
                self.gen, self.gen_sr, self.voice = gen, self.voices[voice].sr, voice

    def set_key(self, semitones: float) -> None:
        """Transpose the speaker's pitch by a fixed number of semitones (the app's slider)."""
        self.key = float(semitones)

    def _load(self, voice: str) -> _Net:
        gen = _Net(self.dir / f"{voice}{self.shape}.onnx", self.threads)
        # The first run of a compiled model is slow (memory planning); doing it now keeps it
        # from stalling the first words into a skipped block.
        gen.run({
            "feats": np.zeros((1, self.p_len, 768), dtype=np.float32),
            "p_len": np.array([self.p_len], dtype=np.int64),
            "pitch": np.ones((1, self.p_len), dtype=np.int64),
            "pitchf": np.zeros((1, self.p_len), dtype=np.float32),
            "sid": np.array([0], dtype=np.int64),
        })
        return gen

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
            self.hp_zi = np.zeros((2, 2))

    def render(self, x: np.ndarray) -> np.ndarray:
        """Convert a whole recording (16 kHz) with the live pipeline, from a fresh state, as
        fast as the machine goes; returns it at OUT_SR, aligned with x. Leaves the engine
        reset for live use."""
        self.reset()
        lead = self.xfade + SEARCH  # the output runs this much behind the input
        m = len(x)
        n = -(-(m + lead) // self.block) * self.block
        x = np.pad(np.asarray(x, dtype=np.float32), (0, n - m))
        try:
            y = np.concatenate([self._convert(x[i:i + self.block]) for i in range(0, n, self.block)])
        finally:
            self.reset()
        return y[UP * lead: UP * (lead + m)]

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

    def _worker(self) -> None:
        while True:
            gen, b = self.jobs.get()
            if gen != self.generation:
                continue
            # Falling behind (machine busy): skip the networks for this block; the dry input
            # comes out in its place, so the delay does not grow without end.
            behind = self.jobs.qsize() >= MAX_BACKLOG
            self.skipped += behind
            y = self._synth(self._analyse(b, skip=behind))
            with self.out_lock:
                if gen == self.generation:
                    self.output.append(y)

    def _f0(self, x: np.ndarray) -> np.ndarray:
        """RMVPE pitch (Hz, 0 = unvoiced) per 10 ms frame of x."""
        p = np.pad(x, (512, 512), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(p, 1024)[::160]
        mag = np.abs(np.fft.rfft(frames * self.hann, axis=1)).astype(np.float32)
        mel = np.log(np.maximum(self.mel_basis @ mag.T, 1e-5))[None]
        n = mel.shape[-1]
        mel = np.pad(mel, ((0, 0), (0, 0), (0, 32 * ((n - 1) // 32 + 1) - n)))
        sal = self.rmvpe.run({"mel": mel})[0, :n]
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
        """Stage 1: pitch (RMVPE), content (HuBERT). None = digital silence; only the dry
        input when skipped."""
        with self.lock:
            w = self.input_wav
            w[:-self.block] = w[self.block:]
            block, self.hp_zi = sosfilt(self.hp_sos, block, zi=self.hp_zi)
            w[-self.block:] = block
            shift = self.block // 160
            self.cache_pitch[:-shift] = self.cache_pitch[shift:]
            self.cache_pitchf[:-shift] = self.cache_pitchf[shift:]
            # The input the generator re-voices (block, crossfade, search), with 100 ms in
            # front so the upsampling filter and the pitch shifter have settled there.
            n = self.block + self.xfade + SEARCH
            dry = w[-(n + SHIFT_CONTEXT):].copy()
            # Digital silence (a muted microphone) in the block and the overlap it
            # crossfades into: no inference.
            if not dry[SHIFT_CONTEXT:].any():
                self.cache_pitch[-shift:] = 1
                self.cache_pitchf[-shift:] = 0
                return None
            if skip:
                self.cache_pitch[-shift:] = 1
                self.cache_pitchf[-shift:] = 0
                return {"dry": dry}
            f0 = self._f0(w[-self.f0_len:])
            # Unvoiced frames stay unvoiced (pitch 0: a noise source only), as in offline RVC;
            # RVC's realtime GUI interpolates pitch through them, which put a voiced buzz
            # under consonants and breaths (Hebrew CER 8.4% -> 5.3% without it).
            f0 = f0 * 2 ** (self.key / 12)
            mel = 1127 * np.log(1 + f0 / 700)
            m = mel > 0
            mel[m] = (mel[m] - MEL_MIN) * 254 / (MEL_MAX - MEL_MIN) + 1
            coarse = np.rint(np.clip(mel, 1, 255)).astype(np.int64)
            self.cache_pitch[4 - len(f0):] = coarse[3:-1]
            self.cache_pitchf[4 - len(f0):] = f0[3:-1]

            feats = self.hubert.run({"x": w[None]})
            feats = np.repeat(np.concatenate([feats, feats[:, -1:]], 1), 2, axis=1)[:, : self.p_len]
            if feats.shape[1] < self.p_len:
                feats = np.pad(feats, ((0, 0), (0, self.p_len - feats.shape[1]), (0, 0)), mode="edge")
            return {
                "feats": feats.astype(np.float32),
                "pitch": self.cache_pitch[None, -self.p_len:].copy(),
                "pitchf": self.cache_pitchf[None, -self.p_len:].copy(),
                "dry": dry,
            }

    def _fill(self, y: np.ndarray, dry: np.ndarray, src: np.ndarray) -> np.ndarray:
        """Mix the input shifted to the key (src, 16 kHz) into y wherever the voice model left
        a sound out: per 10 ms (40 ms RMS windows of y and of the input as dry, at OUT_SR),
        none while y is within FILL_FROM_DB of the input's level, all of it at FILL_FULL_DB."""
        f = UP * 160
        n = len(y) // f
        idx = np.arange(n) * f
        def rms(v: np.ndarray) -> np.ndarray:
            sq = np.cumsum(np.concatenate([[0.0], np.pad(v, (3 * f // 2, 3 * f // 2)).astype(np.float64) ** 2]))
            return np.sqrt((sq[idx + 4 * f] - sq[idx]) / (4 * f)) + 1e-7
        level = rms(dry)
        d = 20 * np.log10(rms(y) / level)
        g = np.clip((FILL_FROM_DB - d) / (FILL_FROM_DB - FILL_FULL_DB), 0.0, 1.0)
        if not g.any():
            return y
        gain = np.interp(np.arange(len(y)), idx + f // 2, g).astype(np.float32)
        return y + gain * self._shifted(src)

    def _shifted(self, x: np.ndarray) -> np.ndarray:
        """x (16 kHz, SHIFT_CONTEXT in front) shifted by the key with Rubber Band, formants
        scaled with it, time-aligned, at OUT_SR without the context."""
        st = rb.RubberBandStretcher(sample_rate=SR, channels=1,
                                    options=rb.Option.ENGINE_FINER | rb.Option.FORMANT_PRESERVED)
        ratio = 2.0 ** (self.key / 12.0)
        st.pitch_scale = ratio
        st.formant_scale = (1.0 + FORMANT_PER_SEMITONE * self.key) / ratio
        st.set_expected_input_duration(len(x))
        st.study(x[None], final=True)
        st.process(x[None], final=True)
        y = st.retrieve(st.available())[0]
        return resample_poly(y, UP, 1)[UP * SHIFT_CONTEXT:].astype(np.float32)

    def _synth(self, job: dict | None) -> np.ndarray:
        """Stage 2: generator, 40 -> 48 kHz, dry fill, SOLA crossfade."""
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
            dry = resample_poly(job["dry"], UP, 1)[UP * SHIFT_CONTEXT:].astype(np.float32)
            if "feats" in job:
                audio = self.gen.run({
                    "feats": job["feats"],
                    "p_len": np.array([self.p_len], dtype=np.int64),
                    "pitch": job["pitch"],
                    "pitchf": job["pitchf"],
                    "sid": np.array([0], dtype=np.int64),
                }).reshape(-1)
                g = math.gcd(OUT_SR, self.gen_sr)
                y = self._fill(resample_poly(audio, OUT_SR // g, self.gen_sr // g).astype(np.float32), dry, job["dry"])
            else:
                y = self._shifted(job["dry"])  # skipped: the machine fell behind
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
