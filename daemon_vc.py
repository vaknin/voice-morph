#!/usr/bin/env python3
"""
Voice Morph engine daemon: one switch.

OFF (the default): no virtual microphone is in use, nothing records the microphone, and
the default microphone is whatever the user chose.

ON: makes the virtual microphone the default, records the real microphone, converts the
voice (rvc_engine.py, or natural_vc.py's pitch and formant shift) and
plays the result into the virtual microphone (see vm_audio.py for Linux/PipeWire and
Windows/VB-Audio Virtual Cable). Turning OFF (or quitting, or losing the parent app) puts
everything back.

Controlled over stdin/stdout newline-delimited JSON by the Rust `voicemorph` app.
stdout carries JSON events only; logs go to stderr.

Commands (stdin):
  {"cmd": "get_state"}
  {"cmd": "set_on", "on": true}
  {"cmd": "set_listen", "on": true}   # hear the new voice on the speakers/headphones
  {"cmd": "set_voice", "voice": {"id": "kurage", "semitones": 12.0}}  # either may be left out
  {"cmd": "record", "on": true}       # record a take of your voice
  {"cmd": "play_take", "on": true}    # play the take in the current voice
  {"cmd": "quit"}

Events (stdout):
  {"type": "state", "on": bool, "listen": bool, "status": "loading|off|starting|on|error",
   "voice": {"id": str, "semitones": float, "keys": {id: semitones}},
   "voices": [{"id": str, "name": str, "min": float, "max": float}],
   "recording": bool, "take_s": float, "rendering": bool,
   "playing": bool, "mic": str, "virtual_mic": str, "all_apps": bool, "engine": str,
   "error": str}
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

VIRTUAL_MIC_NAME = "CABLE Output" if sys.platform == "win32" else "Voice Morph Microphone"
CONFIG_DIR = (
    Path(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    / "voicemorph"
)
TAKE_MAX_S = 60
# Optional hooks: executables run when the microphone starts and stops being used (ON, Hear
# myself or Record), e.g. to pause heavy background jobs, since the voice model needs the CPU.
# "session-stop" also runs at start-up, in case the last run was killed while in use.
HOOK_DIR = CONFIG_DIR / "hooks"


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


def clamp_voice(raw: Any, voices: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    """The voice as the app keeps it: which of the engine's voices, and how many semitones
    your pitch is moved ("keys" remembers that for every voice). Neither moves by itself.
    Each voice has its own range, where it measured natural for an adult man's voice. raw
    may name only a voice (it comes back at the pitch it was left at) or only a pitch."""
    raw = raw if isinstance(raw, dict) else {}
    vid = next(i for i in (raw.get("id"), prev.get("id"), next(iter(voices))) if i in voices)

    def fit(i: str, st: Any) -> float:
        v = voices[i]
        ok = isinstance(st, (int, float)) and not isinstance(st, bool) and math.isfinite(st)
        return min(v.hi, max(v.lo, round(float(st if ok else v.key) * 2) / 2))

    keys = {i: fit(i, st) for src in (prev.get("keys"), raw.get("keys")) if isinstance(src, dict)
            for i, st in src.items() if i in voices}
    mine = raw.get("id", vid) == vid  # a pitch sent for a voice that is gone is not this one's
    keys[vid] = fit(vid, raw.get("semitones", keys.get(vid)) if mine else keys.get(vid))
    return {"id": vid, "semitones": keys[vid], "keys": keys}


def _db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return max(-96.0, 20.0 * math.log10(rms))


class VoiceMorphDaemon:
    def __init__(self) -> None:
        self.voice: dict[str, Any] = {}  # as asked for, until the engine's voices are known
        self.voices: list[dict[str, Any]] = []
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

        # A take: your own voice recorded (16 kHz), converted with the current voice each
        # time it is played, so one take can be heard at any pitch.
        self.recording = False
        self.take: list[np.ndarray] = []
        self.take_id = 0
        self.player = None
        self.render_want: tuple[int, str, float] | None = None  # (take, voice, semitones) to convert
        self.rendering = False
        self.render_hooked = False  # the session-start hook ran for a conversion
        self.render_wake = threading.Event()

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
            "voices": self.voices,
            "recording": self.recording,
            "take_s": round(sum(len(b) for b in self.take) / vm_audio.SR, 1),
            "rendering": self.rendering or self.render_want is not None,
            "playing": self.player is not None and self.player.active(),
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
                    engine = rvc_engine.RVCEngine(voice=self.voice.get("id"))
            except Exception as exc:
                log(f"RVC engine unavailable, using DSP: {exc}")
            if engine is None:
                from natural_vc import NaturalEngine

                engine = NaturalEngine()
            self.engine_name = "dsp" if type(engine).__name__ == "NaturalEngine" else "rvc"
            log(f"engine: {self.engine_name}")
        except Exception as exc:
            self.status, self.error = "error", f"Could not load the voice engine: {exc}"
            self.emit_state()
            return
        with self.cmd_lock:
            self.engine = engine
            self.voices = [{"id": i, "name": v.name, "min": v.lo, "max": v.hi} for i, v in engine.voices.items()]
            self.status = "off"
            self.set_voice(self.voice)
            self._apply()
            self.emit_state()

    # -- commands --------------------------------------------------------------

    def _push_voice(self, voice: dict[str, Any]) -> None:
        if self.engine_name == "rvc":
            # Loads a model file on a switch: outside engine_lock, so audio keeps flowing.
            self.engine.set_voice(voice["id"])
        with self.engine_lock:
            self.engine.set_key(voice["semitones"])

    def set_voice(self, raw: Any) -> None:
        if self.engine is None:
            self.voice = raw if isinstance(raw, dict) else {}
            return
        self.voice = clamp_voice(raw, self.engine.voices, self.voice)
        # While a take is being converted the engine is busy; the render loop applies the
        # voice itself, so a slider being dragged never waits for it.
        if not self.rendering:
            self._push_voice(self.voice)
        if self.player is not None or self.render_want is not None:
            self.play_take(True)  # hear the take again in the new voice
        else:
            self.emit_state()

    def set_on(self, on: bool) -> None:
        self.want_on = on
        self._apply()

    def set_listen(self, on: bool) -> None:
        self.want_listen = on
        self._apply()

    def record(self, on: bool) -> None:
        if on:
            self.play_take(False)
            self.take = []
            self.take_id += 1
        self.recording = on
        self._apply()

    def play_take(self, on: bool) -> None:
        """Convert the recorded take (your own voice) with the current voice, then play it.
        Converting needs the engine to itself: not while ON or Hear myself."""
        if self.player is not None:
            self.player.stop()
            self.player = None
        if not on or not self.take:
            self.render_want = None
            self.emit_state()
            return
        if self.recording:
            self.recording = False
            self._apply()
        if self.session is not None:
            self.render_want = None
            emit({"type": "error", "message": "Turn off ON and Hear myself to play the take."})
            self.emit_state()
            return
        self.render_want = (self.take_id, self.voice["id"], self.voice["semitones"])
        self.render_wake.set()
        self.emit_state()

    def _render_loop(self) -> None:
        """Converts takes one at a time; a newer request (another voice or pitch) replaces a pending one."""
        while True:
            self.render_wake.wait()
            self.render_wake.clear()
            with self.cmd_lock:
                want = self.render_want
                if want is None or not self.take or self.session is not None:
                    self._render_unhook()
                    continue
                x, voice = np.concatenate(self.take), dict(self.voice)
                self.rendering = True
                if not self.render_hooked:  # converting needs the CPU as much as live use
                    run_hook("session-start")
                    self.render_hooked = True
            try:
                self._push_voice(voice)
                with self.engine_lock:
                    y = self.engine.render(x)
                if self.engine.OUT_SR != vm_audio.OUT_SR:
                    y = vm_audio.Upsampler().process(y)
                y = np.clip(y, -1.0, 1.0).astype(np.float32)
            except Exception as exc:
                log(f"render failed: {exc}")
                y = None
            with self.cmd_lock:
                self.rendering = False
                if self.render_want in (None, want):  # else another conversion follows at once
                    self._render_unhook()
                if self.voice != voice:
                    self._push_voice(self.voice)
                if y is None:
                    self.render_want = None
                    emit({"type": "error", "message": "Could not convert the take."})
                elif self.render_want == want:
                    self.render_want = None
                    self.player = vm_audio.play(y, on_done=self._take_done)
                # else: the pitch moved or the take changed meanwhile; render_wake is set
                self.emit_state()

    def _render_unhook(self) -> None:
        if self.render_hooked:
            self.render_hooked = False
            if self.session is None:  # else a live session began meanwhile and owns the hook
                run_hook("session-stop")

    def _take_done(self) -> None:
        """A take finished playing, or recording filled up: update capture and the UI."""
        with self.cmd_lock:
            if self.player is not None and not self.player.active():
                self.player = None
            self._apply()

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
        self.render_want = None  # the live voice needs the engine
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

    # -- audio ---------------------------------------------------------------------

    def _process_loop(self, blocks: queue.Queue, session) -> None:
        from scipy.signal import lfilter

        # The RVC engine renders at OUT_SR; the DSP engine's 16 kHz output is upsampled.
        dsp = self.engine.OUT_SR != vm_audio.OUT_SR
        up_out = vm_audio.Upsampler()
        # DC blocker (one-pole high-pass, ~13 Hz). Laptop microphones can carry a DC offset
        # (this laptop's: -35 dBFS over a -63 dBFS noise floor) that would bias the pitch
        # analysis.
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
                out = up_out.process(out)
            out = np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)
            if session.virtual_mic:
                session.output.push(out)
            monitor = self.monitor
            if monitor is not None:
                monitor.output.push(out)
            if self.recording:
                self.take.append(samples)
                if len(self.take) * vm_audio.BLOCK >= TAKE_MAX_S * vm_audio.SR:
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
                    elif cmd == "record":
                        self.record(bool(msg.get("on")))
                    elif cmd == "play_take":
                        self.play_take(bool(msg.get("on")))
                except Exception as exc:
                    log(f"{cmd} failed: {exc}")
                    emit({"type": "error", "message": str(exc)})
        self.stop_event.set()

    def run(self) -> None:
        self.emit_state()
        threading.Thread(target=self._load_engine, daemon=True).start()
        threading.Thread(target=self._stdin_loop, daemon=True).start()
        threading.Thread(target=self._render_loop, daemon=True).start()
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
