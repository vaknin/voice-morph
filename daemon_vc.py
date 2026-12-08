#!/usr/bin/env python3
"""
Voice Morph engine daemon: one switch.

OFF (the default): no virtual microphone is in use, nothing records the microphone, and
the default microphone is whatever the user chose.

ON: makes the virtual microphone the default, records the real microphone, shifts the
voice's pitch and formants (natural_vc.py: the words, accent and intonation stay yours) and
plays the result into the virtual microphone (see vm_audio.py for Linux/PipeWire and
Windows/VB-Audio Virtual Cable). Turning OFF (or quitting, or losing the parent app) puts
everything back.

Controlled over stdin/stdout newline-delimited JSON by the Rust `voicemorph` app.
stdout carries JSON events only; logs go to stderr.

Commands (stdin):
  {"cmd": "get_state"}
  {"cmd": "set_on", "on": true}
  {"cmd": "set_listen", "on": true}   # hear the new voice on the speakers/headphones
  {"cmd": "set_voice", "voice": {"age": 14.0, "girl": 0.0, "pitch": 0.0}}
  {"cmd": "quit"}

Events (stdout):
  {"type": "state", "on": bool, "listen": bool, "status": "loading|off|starting|on|error",
   "voice": {"age": float, "girl": float, "pitch": float}, "mic": str, "virtual_mic": str,
   "all_apps": bool, "error": str}
  {"type": "level", "in_db": float, "out_db": float, "load": float, "underruns": int,
   "buffer_ms": int}
  {"type": "error", "message": str}
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

# Keep stdout pure JSON for IPC; redirect any third-party prints to stderr.
_ORIG_STDOUT = sys.stdout
sys.stdout = sys.stderr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import vm_audio  # noqa: E402

GATE_DB = -50.0
VIRTUAL_MIC_NAME = "CABLE Output" if sys.platform == "win32" else "Voice Morph Microphone"
# The speaker's measured median pitch, so the first words after a restart are already
# shifted right (measuring takes a few seconds of speech).
SPEAKER_FILE = (
    Path(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    / "voicemorph" / "speaker.json"
)
PRESETS_FILE = SPEAKER_FILE.with_name("presets.json")
TAKE_MAX_S = 60
# Optional hooks: executables run when the microphone starts and stops being used (ON, Hear
# myself or Record), e.g. to pause heavy background jobs, since the voice model needs the CPU.
# "session-stop" also runs at start-up, in case the last run was killed while in use.
HOOK_DIR = SPEAKER_FILE.parent / "hooks"


def load_presets() -> list[dict[str, Any]]:
    try:
        raw = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        return [{"name": str(p["name"]), "voice": clamp_voice(p["voice"])} for p in raw]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save_presets(presets: list[dict[str, Any]]) -> None:
    try:
        PRESETS_FILE.parent.mkdir(parents=True, exist_ok=True)
        PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        log(f"save presets: {exc}")


_EMIT_LOCK = threading.Lock()


def emit(event: dict[str, Any]) -> None:
    line = json.dumps(event, separators=(",", ":"))
    with _EMIT_LOCK:
        try:
            _ORIG_STDOUT.write(line + "\n")
            _ORIG_STDOUT.flush()
        except BrokenPipeError:
            pass


def log(msg: str) -> None:
    sys.stderr.write(f"[daemon_vc] {msg}\n")
    sys.stderr.flush()


def run_hook(name: str) -> None:
    path = HOOK_DIR / name
    if not os.access(path, os.X_OK):
        return
    try:
        res = subprocess.run([str(path)], capture_output=True, text=True, timeout=15, check=False)
        if res.returncode:
            log(f"hook {name} exited {res.returncode}: {res.stderr.strip()[-300:]}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"hook {name}: {exc}")


# The sliders. Age 12-16 and Boy-Girl pick a target pitch and formant scale between six real
# teen voices: median pitch of one speaker each in Samromur Children (CC BY 4.0), formant
# scale relative to an adult man. Interpolated along age, then between boy and girl (pitch
# in log space). Pitch moves the target by semitones on top.
TARGETS = {  # (gender, age): (median pitch Hz, formant scale)
    ("boy", 12): (269.0, 1.15), ("boy", 14): (132.0, 1.10), ("boy", 16): (115.0, 1.05),
    ("girl", 12): (239.0, 1.20), ("girl", 14): (246.0, 1.18), ("girl", 16): (254.0, 1.15),
}
DEFAULT_VOICE = {"age": 14.0, "girl": 0.0, "pitch": 0.0}
VOICE_RANGES = {"age": (12.0, 16.0), "girl": (0.0, 1.0), "pitch": (-4.0, 4.0)}


def clamp_voice(raw: Any) -> dict[str, float]:
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key, (lo, hi) in VOICE_RANGES.items():
        try:
            out[key] = min(hi, max(lo, float(raw.get(key, DEFAULT_VOICE[key]))))
        except (TypeError, ValueError):
            out[key] = DEFAULT_VOICE[key]
    return out


def voice_target(voice: dict[str, float]) -> tuple[float, float]:
    """(target median pitch in Hz, formant scale) for the slider values."""
    def along_age(gender: str) -> tuple[float, float]:
        age = voice["age"]
        lo = 12 if age <= 14 else 14
        t = (age - lo) / 2.0
        (f_lo, s_lo), (f_hi, s_hi) = TARGETS[(gender, lo)], TARGETS[(gender, lo + 2)]
        return math.log(f_lo) * (1 - t) + math.log(f_hi) * t, s_lo * (1 - t) + s_hi * t

    (bf, bs), (gf, gs) = along_age("boy"), along_age("girl")
    g = voice["girl"]
    log_f0 = bf * (1 - g) + gf * g + voice["pitch"] / 12.0 * math.log(2.0)
    return math.exp(log_f0), bs * (1 - g) + gs * g


RVC_BOY, RVC_GIRL = "kurage", "amitaro"


def rvc_voice(voice: dict[str, float]) -> str:
    """The RVC voice model for the Boy/Girl slider; age and pitch only move the pitch."""
    return RVC_GIRL if voice["girl"] >= 0.5 else RVC_BOY


class NoiseGate:
    """Silences the output between words (room hiss), with a hold so word ends survive.

    Opens at GATE_DB or 8 dB above the microphone's own noise floor, whichever is higher:
    USB microphones often hiss louder than -50 dBFS. The floor follows the quietest blocks
    at once and rises only ~1.3 dB/s, so the pauses between words keep it down."""

    HOLD_S = 0.3
    RAMP = 160  # 10 ms
    ABOVE_FLOOR = 10.0 ** (8.0 / 20.0)
    FLOOR_RISE = 1.003  # per 20 ms block

    def __init__(self, threshold_db: float) -> None:
        self.base = 10.0 ** (threshold_db / 20.0)
        self.floor = self.base / self.ABOVE_FLOOR
        self.hold = 0
        self.gain = 0.0

    def apply(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        rms = float(np.sqrt(np.mean(x * x)))
        self.floor = min(rms, self.floor * self.FLOOR_RISE) if rms > 1e-6 else self.floor
        if rms >= max(self.base, self.floor * self.ABOVE_FLOOR):
            self.hold = int(self.HOLD_S * vm_audio.SR)
        else:
            self.hold = max(0, self.hold - len(x))
        target = 1.0 if self.hold > 0 else 0.0
        if target == self.gain:
            return x if target else np.zeros_like(x)
        n = min(len(x), self.RAMP)
        g = np.full(len(x), target, dtype=np.float32)
        g[:n] = np.linspace(self.gain, target, n, dtype=np.float32)
        self.gain = target
        return x * g


def _db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return max(-96.0, 20.0 * math.log10(rms))


class VoiceMorphDaemon:
    def __init__(self) -> None:
        self.voice = dict(DEFAULT_VOICE)
        self.engine = None
        self.engine_name = "dsp"
        self.engine_lock = threading.Lock()
        self.cmd_lock = threading.Lock()

        self.on = False
        self.listen = False
        self.want_on = False
        self.want_listen = False
        self.status = "loading"
        self.error = ""
        self.mic_desc = ""

        self.session = None
        self.monitor = None
        self.process_thread: threading.Thread | None = None
        self.session_stop = threading.Event()
        self.stop_event = threading.Event()

        # A/B and takes. "bypass" plays your real voice instead of the changed one, but only
        # to you (Hear myself, take playback); the virtual mic always gets the changed voice.
        self.bypass = False
        self.recording = False
        self.take_changed: list[np.ndarray] = []
        self.take_original: list[np.ndarray] = []
        self.player = None
        self.presets = load_presets()

        vm_audio.raise_priority()
        # A previous run may have been killed while ON: start from a clean OFF.
        vm_audio.undo_system_changes()
        run_hook("session-stop")

    # -- state ---------------------------------------------------------------

    def emit_state(self) -> None:
        emit({
            "type": "state",
            "on": self.on,
            "listen": self.listen,
            "status": self.status,
            "voice": self.voice,
            "bypass": self.bypass,
            "recording": self.recording,
            "take_s": round(sum(len(b) for b in self.take_changed) / vm_audio.OUT_SR, 1),
            "playing": self.player is not None and self.player.active(),
            "presets": self.presets,
            "mic": self.mic_desc,
            "virtual_mic": VIRTUAL_MIC_NAME,
            "all_apps": sys.platform != "win32",  # Linux moves apps that picked a mic by name
            "engine": self.engine_name,
            "error": self.error,
        })

    def _load_engine(self) -> None:
        try:
            engine = None
            try:
                # RVC (a neural voice model) when its model files are installed; the DSP
                # engine otherwise, or if RVC fails to load.
                import rvc_engine

                if (rvc_engine.model_dir() / "hubert.onnx").exists():
                    engine = rvc_engine.RVCEngine(voice=rvc_voice(self.voice))
            except Exception as exc:
                log(f"RVC engine unavailable, using DSP: {exc}")
            if engine is None:
                from natural_vc import NaturalEngine

                engine = NaturalEngine()
            self.engine_name = "rvc" if hasattr(engine, "set_model") else "dsp"
            log(f"engine: {self.engine_name}")
            try:
                engine.seed_speaker_f0(float(json.loads(SPEAKER_FILE.read_text())["f0"]))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        except Exception as exc:
            self.status, self.error = "error", f"Could not load the voice engine: {exc}"
            self.emit_state()
            return
        with self.cmd_lock:
            self.engine = engine
            self.status = "off"
            self.set_voice(self.voice)
            self._apply()
            self.emit_state()

    # -- commands --------------------------------------------------------------

    def set_voice(self, raw: Any) -> None:
        self.voice = clamp_voice(raw)
        if self.engine is not None:
            if self.engine_name == "rvc":
                # Loads a model file on a switch: outside engine_lock, so audio keeps flowing.
                self.engine.set_model(rvc_voice(self.voice))
            with self.engine_lock:
                self.engine.set_target(*voice_target(self.voice))
        self.emit_state()

    def set_on(self, on: bool) -> None:
        self.want_on = on
        self._apply()

    def set_listen(self, on: bool) -> None:
        self.want_listen = on
        self._apply()

    def set_bypass(self, on: bool) -> None:
        self.bypass = on
        if self.player is not None and self.player.active():
            self.play_take(True)  # restart the take in the other version
        else:
            self.emit_state()

    def record(self, on: bool) -> None:
        if on:
            self.play_take(False)
            self.take_changed, self.take_original = [], []
        self.recording = on
        self._apply()

    def play_take(self, on: bool) -> None:
        if self.player is not None:
            self.player.stop()
            self.player = None
        if on and self.take_changed:
            if self.recording:
                self.recording = False
                self._apply()
            take = np.concatenate(self.take_original if self.bypass else self.take_changed)
            self.player = vm_audio.play(take, on_done=self._take_done)
        self.emit_state()

    def _take_done(self) -> None:
        """A take finished playing, or recording filled up: update capture and the UI."""
        with self.cmd_lock:
            self._apply()

    def save_preset(self, name: str) -> None:
        name = name.strip()[:40]
        if not name:
            return
        self.presets = [p for p in self.presets if p["name"] != name] + [{"name": name, "voice": dict(self.voice)}]
        save_presets(self.presets)
        self.emit_state()

    def delete_preset(self, name: str) -> None:
        self.presets = [p for p in self.presets if p["name"] != name]
        save_presets(self.presets)
        self.emit_state()

    def _apply(self) -> None:
        """Bring the audio in line with want_on (virtual mic) and want_listen (monitor).
        Either needs the microphone recorded; only ON touches the system's devices."""
        if self.engine is None:  # still loading; _load_engine calls this again
            self.emit_state()
            return
        need = self.want_on or self.want_listen or self.recording
        if self.session is not None and (not need or self.session.virtual_mic != self.want_on):
            self._stop_session()
        if need and self.session is None:
            self._start_session(virtual_mic=self.want_on)
        if self.want_listen and self.monitor is None and self.session is not None:
            try:
                self.monitor = vm_audio.open_monitor()
            except Exception as exc:
                log(f"monitor failed: {exc}")
                self.want_listen = False
                emit({"type": "error", "message": f"Could not play to your speakers: {exc}"})
        elif not self.want_listen and self.monitor is not None:
            monitor, self.monitor = self.monitor, None
            monitor.close()
        self.on = self.session is not None and self.session.virtual_mic
        self.listen = self.monitor is not None
        if self.status != "error" or self.on or self.listen:
            self.status = "on" if self.on else "off"
        self.emit_state()

    def _start_session(self, virtual_mic: bool) -> None:
        if virtual_mic:
            self.status, self.error = "starting", ""
            self.emit_state()
        with self.engine_lock:
            self.engine.reset()
        run_hook("session-start")
        blocks: queue.Queue = queue.Queue(maxsize=50)  # ~1 s of 20 ms blocks
        try:
            self.session = vm_audio.open_session(blocks, virtual_mic)
        except Exception as exc:
            log(f"start failed: {exc}")
            self.session = None
            run_hook("session-stop")
            self.want_on = self.want_listen = False
            self.status, self.error = "error", f"Could not turn on: {exc}"
            return
        self.error = ""
        self.mic_desc = self.session.mic
        self.session_stop.clear()
        self.process_thread = threading.Thread(
            target=self._process_loop, args=(blocks, self.session), daemon=True
        )
        self.process_thread.start()

    def _stop_session(self) -> None:
        self.session_stop.set()
        if self.session is not None:
            self.session.close()  # ends capture, which ends the processing loop
            self.session = None
        if self.process_thread is not None:
            self.process_thread.join(timeout=2.0)
            self.process_thread = None
        run_hook("session-stop")
        f0 = self.engine.speaker_f0()
        if f0 is not None:
            try:
                SPEAKER_FILE.parent.mkdir(parents=True, exist_ok=True)
                SPEAKER_FILE.write_text(json.dumps({"f0": round(f0, 1)}))
            except OSError as exc:
                log(f"save speaker pitch: {exc}")

    # -- audio ---------------------------------------------------------------------

    def _process_loop(self, blocks: queue.Queue, session) -> None:
        from scipy.signal import lfilter

        # The RVC engine gates its own input between words and renders at OUT_SR; the DSP
        # engine's 16 kHz output needs the noise gate and upsampling.
        dsp = self.engine.OUT_SR != vm_audio.OUT_SR
        gate = NoiseGate(GATE_DB)
        up_out = vm_audio.Upsampler()
        up_dry = vm_audio.Upsampler()  # your own voice, for A/B and takes
        # DC blocker (one-pole high-pass, ~13 Hz). Laptop microphones can carry a DC offset
        # (this laptop's: -35 dBFS over a -63 dBFS noise floor) that would bias the pitch
        # analysis and hold the noise gate open.
        dc_b = np.array([1.0, -1.0])
        dc_a = np.array([1.0, -0.995])
        dc_zi = np.zeros(1)
        block_ms = vm_audio.BLOCK * 1000.0 / vm_audio.SR
        last_emit = 0.0
        load = 0.0
        while True:
            samples = blocks.get()
            if samples is None or self.session_stop.is_set():
                if samples is None and not self.session_stop.is_set():
                    log("microphone capture ended")
                    emit({"type": "error", "message": "The microphone stopped; turn Voice Morph off and on."})
                return
            samples, dc_zi = lfilter(dc_b, dc_a, samples, zi=dc_zi)
            samples = samples.astype(np.float32)
            t0 = time.perf_counter()
            with self.engine_lock:
                out = self.engine.process_chunk(samples)
            load = 0.8 * load + 0.2 * ((time.perf_counter() - t0) * 1000.0 / block_ms)
            if dsp and len(out):
                out = up_out.process(gate.apply(out))
            out = np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)
            dry = up_dry.process(samples)
            if session.virtual_mic:
                session.output.push(out)
            monitor = self.monitor
            if monitor is not None:
                monitor.output.push(dry if self.bypass else out)
            if self.recording:
                self.take_changed.append(out)
                self.take_original.append(dry)
                if len(self.take_original) * vm_audio.BLOCK >= TAKE_MAX_S * vm_audio.SR:
                    self.recording = False  # full: stop and let the UI know
                    threading.Thread(target=self._take_done, daemon=True).start()
            now = time.monotonic()
            if now - last_emit >= 0.15:
                last_emit = now
                emit({
                    "type": "level",
                    "in_db": round(_db(samples), 1),
                    "out_db": round(_db(out) if len(out) else -96.0, 1),
                    "load": round(load, 2),
                    "underruns": session.output.underruns,
                    "buffer_ms": session.output.target_ms,
                })

    # -- main ----------------------------------------------------------------------

    def _stdin_loop(self) -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            cmd = msg.get("cmd")
            if cmd == "quit":
                break
            with self.cmd_lock:
                try:
                    if cmd == "get_state":
                        self.emit_state()
                    elif cmd == "set_on":
                        self.set_on(bool(msg.get("on")))
                    elif cmd == "set_listen":
                        self.set_listen(bool(msg.get("on")))
                    elif cmd == "set_voice":
                        self.set_voice(msg.get("voice"))
                    elif cmd == "set_bypass":
                        self.set_bypass(bool(msg.get("on")))
                    elif cmd == "record":
                        self.record(bool(msg.get("on")))
                    elif cmd == "play_take":
                        self.play_take(bool(msg.get("on")))
                    elif cmd == "save_preset":
                        self.save_preset(str(msg.get("name", "")))
                    elif cmd == "delete_preset":
                        self.delete_preset(str(msg.get("name", "")))
                except Exception as exc:
                    log(f"{cmd} failed: {exc}")
                    emit({"type": "error", "message": str(exc)})
        self.stop_event.set()

    def run(self) -> None:
        self.emit_state()
        threading.Thread(target=self._load_engine, daemon=True).start()
        threading.Thread(target=self._stdin_loop, daemon=True).start()
        try:
            while not self.stop_event.wait(0.2):
                pass
        finally:
            with self.cmd_lock:
                self.want_on = self.want_listen = False
                if self.engine is not None:
                    self._apply()
                vm_audio.undo_system_changes()


if __name__ == "__main__":
    import signal

    daemon = VoiceMorphDaemon()
    signal.signal(signal.SIGTERM, lambda *_: daemon.stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: daemon.stop_event.set())
    daemon.run()
