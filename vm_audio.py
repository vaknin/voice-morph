"""
Voice Morph's audio around the engine, per platform.

A Session is one ON period: it makes the virtual microphone the default, records the real
microphone into `blocks` (160 ms float32 blocks, then None when capture ends) and plays
what is pushed to `session.output` into the virtual microphone at a steady rate.
`undo_system_changes()` puts back everything a session changed; it is safe to call at any
time, including after a crash.

Linux: PipeWire (pactl, parec, pw-cat). The virtual microphone is a virtual source that
exists only while ON; it has no output side, so no app can play sound into it.

Windows: PortAudio (WASAPI) through sounddevice. Windows cannot create a microphone without
a driver, so the virtual microphone is VB-Audio Virtual Cable: we play into "CABLE Input"
and apps record "CABLE Output". `winaudio` switches the default recording device.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000      # microphone capture: what the voice engines analyse
BLOCK = 320     # 20 ms, the engine's input step
# Everything played (virtual mic, Hear myself, takes) runs at 48 kHz: the RVC voice model
# renders up to 20 kHz, and 16 kHz output would cut it at 8 kHz, which sounds like a phone
# and dulls "s"/"sh".
OUT_SR = 48000
UP = OUT_SR // SR


class Upsampler:
    """Streaming 16 kHz -> OUT_SR: zero-stuffing and a windowed-sinc low-pass at 7.6 kHz
    (1.5 ms delay). For the DSP engine's output and the dry voice (A/B, takes)."""

    def __init__(self) -> None:
        from scipy.signal import firwin

        self._h = firwin(48 * UP, 7600, fs=OUT_SR) * UP
        self._zi = np.zeros(len(self._h) - 1)

    def process(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        z = np.zeros(len(x) * UP)
        z[::UP] = x
        y, self._zi = lfilter(self._h, 1.0, z, zi=self._zi)
        return y.astype(np.float32)


_STATE_DIR = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
PREV_SOURCE_FILE = _STATE_DIR / "voicemorph.prev-source"


def log(msg: str) -> None:
    sys.stderr.write(f"[vm_audio] {msg}\n")
    sys.stderr.flush()


def put_dropping_oldest(blocks: queue.Queue, item: Any) -> None:
    """Never block a capture thread: if the engine fell ~1 s behind, drop the oldest block."""
    while True:
        try:
            blocks.put_nowait(item)
            return
        except queue.Full:
            try:
                blocks.get_nowait()
            except queue.Empty:
                pass


# ---------------------------------------------------------------------------
# Jitter buffer
# ---------------------------------------------------------------------------
# The engine's output per block varies a little and its compute time varies with the
# machine's load, so audio is queued and released at a steady
# real-time rate. What matters for delay is the queue's *lowest* level: it only has to stay
# above zero. Like a VoIP jitter buffer (WebRTC NetEQ), the buffer keeps a safety margin
# for that lowest level and grows it after each underrun. An engine delivering in bursts
# (RVC: a block at a time) has a compute time that varies with the burst's size, so the
# margin is at least a quarter of the largest burst. Playback (re)starts a margin's time
# after audio arrives, so a bursty engine is not held back a whole extra burst; silence
# arriving before that is dropped (it would start the clock early). Whenever the lowest
# level over a window sat above the margin, the surplus is cut out of the next quiet
# stretch, so the delay settles at the minimum this machine allows. The margin never
# shrinks back: an underrun is lost sound, which matters more than its few tens of
# milliseconds of delay.

SAFETY_START = int(0.04 * OUT_SR)
SAFETY_TOP = int(0.30 * OUT_SR)
SAFETY_GROW = int(0.04 * OUT_SR)
BURST_SHARE = 4                  # margin >= largest push / BURST_SHARE
WINDOW = 3 * OUT_SR              # samples per lowest-level window
TRIM_MIN = int(0.01 * OUT_SR)    # surplus worth cutting
TRIM_FRAME = int(0.01 * OUT_SR)  # surplus is cut in 10 ms frames ...
QUIET = 10.0 ** (-50.0 / 20.0)   # ... whose peak is below -50 dBFS
JITTER_MAX = int(1.0 * OUT_SR)   # hard cap: drop the oldest audio past this backlog


class JitterBuffer:
    def __init__(self) -> None:
        self._ring = np.zeros(JITTER_MAX + SR, dtype=np.float32)
        self._read = 0
        self._count = 0
        self._primed = False
        self._safety = SAFETY_START
        self._waited = 0  # samples played as silence since audio arrived, while (re)buffering
        self._window = 0
        self._window_min = JITTER_MAX
        self._surplus = 0
        self._fade = np.linspace(1.0, 0.0, 64, dtype=np.float32)
        self._lock = threading.Lock()
        self.underruns = 0

    @property
    def target_ms(self) -> int:
        """The safety margin, in ms."""
        return self._safety * 1000 // OUT_SR

    def push(self, samples: np.ndarray) -> None:
        size = len(self._ring)
        with self._lock:
            if not self._primed and not samples.any():
                return
            self._safety = max(self._safety, min(SAFETY_TOP, len(samples) // BURST_SHARE))
            if self._surplus:
                samples = self._trim(samples)
            n = len(samples)
            overflow = self._count + n - JITTER_MAX
            if overflow > 0:
                self._read = (self._read + overflow) % size
                self._count -= overflow
            start = (self._read + self._count) % size
            first = min(n, size - start)
            self._ring[start:start + first] = samples[:first]
            self._ring[: n - first] = samples[first:]
            self._count += n

    def _trim(self, samples: np.ndarray) -> np.ndarray:
        """Drop up to the surplus from the quiet 10 ms frames of samples."""
        n = len(samples) // TRIM_FRAME
        quiet = np.abs(samples[: n * TRIM_FRAME]).reshape(n, TRIM_FRAME).max(1) < QUIET
        drop = np.flatnonzero(quiet)[: self._surplus // TRIM_FRAME]
        if not len(drop):
            return samples
        self._surplus = max(0, self._surplus - len(drop) * TRIM_FRAME)
        keep = np.ones(len(samples), dtype=bool)
        keep[(drop[:, None] * TRIM_FRAME + np.arange(TRIM_FRAME)).ravel()] = False
        return samples[keep]

    def pull(self, out: np.ndarray) -> None:
        """Fill `out` with the next samples, or silence while (re)buffering."""
        n = len(out)
        size = len(self._ring)
        with self._lock:
            if not self._primed:
                if self._count:
                    self._waited += n
                if self._waited < self._safety:
                    out[:] = 0.0
                    return
                self._primed = True
            take = min(n, self._count)
            first = min(take, size - self._read)
            out[:first] = self._ring[self._read:self._read + first]
            out[first:take] = self._ring[: take - first]
            self._read = (self._read + take) % size
            self._count -= take
            if take < n:
                # Underrun: fade the tail instead of clicking, widen the margin, re-buffer.
                tail = min(take, len(self._fade))
                if tail:
                    out[take - tail:take] *= self._fade[-tail:]
                out[take:] = 0.0
                self._primed = False
                self._safety = min(SAFETY_TOP, self._safety + SAFETY_GROW)
                self._waited = self._window = self._surplus = 0
                self._window_min = JITTER_MAX
                self.underruns += 1
                return
            self._window_min = min(self._window_min, self._count)
            self._window += n
            if self._window >= WINDOW:
                excess = self._window_min - self._safety
                self._surplus = excess if excess >= TRIM_MIN else 0
                self._window = 0
                self._window_min = JITTER_MAX


# ---------------------------------------------------------------------------
# Linux: PipeWire
# ---------------------------------------------------------------------------

VIRTUAL_SOURCE = "voicemorph_mic"
VIRTUAL_SOURCE_DESC = "Voice Morph Microphone"
WRITER_NODE = "voicemorph_writer"
# Before 0.3 the virtual mic was a null sink plus a remapped source. The sink showed up as an
# output device, so an app could play into the microphone (a page's own monitor gave
# recordings an echo). undo_system_changes still removes those modules if an old run left them.
LEGACY_SINK = "voicemorph_sink"


def pactl(*args: str) -> str:
    res = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"pactl {' '.join(args)}: {res.stderr.strip() or res.returncode}")
    return res.stdout.strip()


def _own_module_ids() -> list[str]:
    ids = []
    for line in pactl("list", "short", "modules").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and any(
            arg in parts[2]
            for arg in (f"sink_name={VIRTUAL_SOURCE}", f"sink_name={LEGACY_SINK}",
                        f"source_name={VIRTUAL_SOURCE}")
        ):
            ids.append(parts[0])
    return ids


def _source_names() -> list[str]:
    return [
        line.split("\t")[1]
        for line in pactl("list", "short", "sources").splitlines()
        if line.count("\t") >= 1
    ]


def _source_description(name: str) -> str:
    cur = None
    for line in pactl("list", "sources").splitlines():
        s = line.strip()
        if s.startswith("Name: "):
            cur = s[6:]
        elif s.startswith("Description: ") and cur == name:
            return s[13:]
    return name


def _pick_real_mic() -> str:
    """The microphone to record. A plugged-in USB microphone wins over a built-in or
    Bluetooth default (plugging one in does not make it the default, and a Bluetooth
    headset's mic drops it to phone quality); otherwise the default. Never ours or a monitor."""
    import json

    bus = {
        s["name"]: s["properties"].get("device.bus", "")
        for s in json.loads(pactl("-f", "json", "list", "sources"))
        if s["name"] != VIRTUAL_SOURCE and not s["name"].endswith(".monitor")
        and s["properties"].get("device.class") != "monitor"
    }
    if not bus:
        raise RuntimeError("No microphone found.")
    default = pactl("get-default-source")
    if default not in bus and PREV_SOURCE_FILE.exists():
        default = PREV_SOURCE_FILE.read_text().strip()
    if bus.get(default) == "usb":
        return default
    usb = [name for name, b in bus.items() if b == "usb"]
    if usb:
        return usb[0]
    return default if default in bus else next(iter(bus))


def _create_virtual_mic() -> None:
    if VIRTUAL_SOURCE not in _source_names():
        pactl(
            "load-module", "module-null-sink", "media.class=Audio/Source/Virtual",
            f"sink_name={VIRTUAL_SOURCE}", f"rate={OUT_SR}", "channels=1", "channel_map=mono",
            f'sink_properties="device.description=\\"{VIRTUAL_SOURCE_DESC}\\""',
        )


def _link_writer() -> None:
    """Link pw-cat's output port to the virtual mic once both ports exist."""
    import time

    out, inp = f"{WRITER_NODE}:output_MONO", f"{VIRTUAL_SOURCE}:input_MONO"
    deadline = time.monotonic() + 3.0
    while True:
        res = subprocess.run(["pw-link", out, inp], capture_output=True, text=True, timeout=5)
        if res.returncode == 0 or "File exists" in res.stderr:
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"Could not connect to the virtual microphone: {res.stderr.strip()}")
        time.sleep(0.05)


def _remove_virtual_mic() -> None:
    """Restore the user's default microphone, then unload our modules."""
    try:
        if pactl("get-default-source") == VIRTUAL_SOURCE and PREV_SOURCE_FILE.exists():
            prev = PREV_SOURCE_FILE.read_text().strip()
            if prev in _source_names():
                pactl("set-default-source", prev)
        PREV_SOURCE_FILE.unlink(missing_ok=True)
        for mod in reversed(_own_module_ids()):
            pactl("unload-module", mod)
    except Exception as exc:
        log(f"remove_virtual_mic: {exc}")


def _redirect_recordings() -> dict[int, str]:
    """Move every app already recording a real microphone onto the virtual mic, so the new
    voice reaches apps that picked a mic by name too. Returns {stream: original source}."""
    import json

    names = {s["index"]: s["name"] for s in json.loads(pactl("-f", "json", "list", "sources"))}
    moved = {}
    for out in json.loads(pactl("-f", "json", "list", "source-outputs")):
        src = names.get(out["source"], "")
        if (not src or src == VIRTUAL_SOURCE or src.endswith(".monitor")
                or out["properties"].get("application.name") == "VoiceMorph"):
            continue
        try:
            pactl("move-source-output", str(out["index"]), VIRTUAL_SOURCE)
            moved[out["index"]] = src
        except RuntimeError as exc:
            log(f"redirect_recordings: {exc}")
    return moved


def _restore_recordings(moved: dict[int, str]) -> None:
    for index, src in moved.items():
        try:
            pactl("move-source-output", str(index), src)
        except RuntimeError:
            pass  # that recording has ended, or its mic is gone: it follows the default


# pw-cat reads its stdin only as fast as its stream plays, so keeping just ~20 ms queued in
# the pipe makes PipeWire's clock pace the output; a clock of our own drifts from it and
# leaves whatever pw-cat did not take at start-up as extra delay.
PIPE_FILL = int(0.02 * OUT_SR) * 4  # bytes
WRITE_PERIOD = 0.005


def _pw_cat(props: str) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "pw-cat", "--playback", "--raw", f"--rate={OUT_SR}", "--channels=1", "--format=f32",
            "--latency=30ms", "-P", f"{{ application.name = VoiceMorph {props} }}", "-",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _feed(player: subprocess.Popen, source: JitterBuffer, stop: threading.Event) -> None:
    import array
    import fcntl
    import termios

    fd = player.stdin.fileno()
    queued = array.array("i", [0])
    buf = np.zeros(OUT_SR, dtype=np.float32)
    while not stop.wait(WRITE_PERIOD):
        fcntl.ioctl(fd, termios.FIONREAD, queued)
        need = (PIPE_FILL - queued[0]) // 4
        if need < 240:
            continue
        chunk = buf[:need]
        source.pull(chunk)
        try:
            player.stdin.write(chunk.tobytes())
            player.stdin.flush()
        except (BrokenPipeError, ValueError):
            return


def _close_player(player: subprocess.Popen | None) -> None:
    if player is None:
        return
    try:
        player.stdin.close()
        player.wait(timeout=1.5)
    except Exception:
        player.kill()


class PipeWireSession:
    """Records the microphone; with virtual_mic, also plays `output` into the virtual
    microphone and makes it the default (ON). Without, it only records (preview)."""

    def __init__(self, blocks: queue.Queue, virtual_mic: bool) -> None:
        self.virtual_mic = virtual_mic
        self._stop = threading.Event()
        self._capture: subprocess.Popen | None = None
        self._player: subprocess.Popen | None = None
        self._moved: dict[int, str] = {}
        self._threads: list[threading.Thread] = []
        self.output = JitterBuffer()
        try:
            mic = _pick_real_mic()
            self.mic = _source_description(mic)
            if virtual_mic:
                _create_virtual_mic()
                # Not auto-connected: WirePlumber would route a playback stream to the
                # speakers. It is linked by hand into the virtual mic's input port instead.
                self._player = _pw_cat(
                    f'node.autoconnect = false node.name = {WRITER_NODE} '
                    'media.name = "Voice Morph output"'
                )
                _link_writer()
                self._threads.append(threading.Thread(
                    target=_feed, args=(self._player, self.output, self._stop), daemon=True))
            self._capture = subprocess.Popen(
                [
                    "parec", f"--device={mic}", "--client-name=VoiceMorph",
                    "--stream-name=Voice Morph input", f"--rate={SR}", "--channels=1",
                    "--format=float32le", "--raw", "--latency-msec=20",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            self._threads.append(
                threading.Thread(target=self._capture_loop, args=(blocks,), daemon=True))
            for t in self._threads:
                t.start()
            if virtual_mic:
                # Only now that the virtual mic carries audio, make it the default.
                prev = pactl("get-default-source")
                if prev != VIRTUAL_SOURCE:
                    PREV_SOURCE_FILE.write_text(prev)
                pactl("set-default-source", VIRTUAL_SOURCE)
                self._moved = _redirect_recordings()
        except Exception:
            self.close()
            raise

    def _capture_loop(self, blocks: queue.Queue) -> None:
        nbytes = BLOCK * 4
        while not self._stop.is_set():
            data = self._capture.stdout.read(nbytes)
            if not data or len(data) < nbytes:
                break
            put_dropping_oldest(blocks, np.frombuffer(data, dtype=np.float32).copy())
        put_dropping_oldest(blocks, None)

    def close(self) -> None:
        self._stop.set()
        if self._capture is not None:
            self._capture.kill()
            self._capture.wait()
        for t in self._threads:
            if t.ident is not None:
                t.join(timeout=2.0)
        _close_player(self._player)
        if self.virtual_mic:
            _restore_recordings(self._moved)
            undo_system_changes()


class PipeWireMonitor:
    """Plays the converted voice to the default speakers/headphones ("Hear myself")."""

    def __init__(self) -> None:
        self.output = JitterBuffer()
        self._stop = threading.Event()
        self._player = _pw_cat('media.name = "Voice Morph preview" media.role = Music')
        self._thread = threading.Thread(
            target=_feed, args=(self._player, self.output, self._stop), daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        _close_player(self._player)


# ---------------------------------------------------------------------------
# Windows: WASAPI + VB-Audio Virtual Cable
# ---------------------------------------------------------------------------

CABLE_PLAYBACK = "CABLE Input"   # we play into this
CABLE_RECORDING = "CABLE Output"  # apps record this


def _wasapi_devices(sd) -> tuple[int, list[dict]]:
    for idx, api in enumerate(sd.query_hostapis()):
        if "WASAPI" in api["name"]:
            return idx, [d for d in sd.query_devices() if d["hostapi"] == idx]
    raise RuntimeError("Windows audio (WASAPI) is not available.")


class WindowsSession:
    """Records the microphone; with virtual_mic, also plays `output` into VB-Audio Virtual
    Cable and makes "CABLE Output" the default recording device (ON)."""

    def __init__(self, blocks: queue.Queue, virtual_mic: bool) -> None:
        import sounddevice as sd

        import winaudio

        self.virtual_mic = virtual_mic
        self._streams: list[Any] = []
        self._blocks = blocks
        self.output = JitterBuffer()
        # PortAudio lists devices once, at start: re-read them for plugged-in microphones.
        sd._terminate()
        sd._initialize()
        _, devices = _wasapi_devices(sd)
        cable = next(
            (d for d in devices if CABLE_PLAYBACK in d["name"] and d["max_output_channels"] > 0), None
        )
        if virtual_mic and cable is None:
            raise RuntimeError(
                "VB-Audio Virtual Cable is not installed. Run the Voice Morph installer again to install it."
            )
        # Record the user's default microphone (asked of Windows now, not PortAudio's
        # start-up snapshot), never the cable itself.
        _, mic_name = winaudio.default_capture()
        mic = next(
            (d for d in devices if d["name"] == mic_name and d["max_input_channels"] > 0), None
        )
        if mic is None or CABLE_RECORDING in mic_name:
            raise RuntimeError("No microphone found: pick one in Windows sound settings.")
        self.mic = mic_name
        wasapi = sd.WasapiSettings(auto_convert=True)
        try:
            def on_input(indata, frames, time_info, status):
                put_dropping_oldest(blocks, indata[:, 0].copy())

            def on_output(outdata, frames, time_info, status):
                self.output.pull(outdata[:, 0])

            self._streams = [
                sd.InputStream(
                    device=mic["index"], samplerate=SR, channels=1, dtype="float32",
                    blocksize=BLOCK, callback=on_input, extra_settings=wasapi,
                ),
            ]
            if virtual_mic:
                self._streams.append(sd.OutputStream(
                    device=cable["index"], samplerate=OUT_SR, channels=1, dtype="float32",
                    blocksize=960, latency="low", callback=on_output, extra_settings=wasapi,
                ))
            for s in self._streams:
                s.start()
            if virtual_mic:
                PREV_SOURCE_FILE.write_text(winaudio.default_capture()[0])
                winaudio.set_default_capture(CABLE_RECORDING)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for s in self._streams:
            s.stop()
            s.close()
        if self._streams:
            put_dropping_oldest(self._blocks, None)
        self._streams = []
        if self.virtual_mic:
            undo_system_changes()


class WindowsMonitor:
    """Plays the converted voice to the default speakers/headphones ("Hear myself")."""

    def __init__(self) -> None:
        import sounddevice as sd

        self.output = JitterBuffer()

        def on_output(outdata, frames, time_info, status):
            self.output.pull(outdata[:, 0])

        # WASAPI's own default output (PortAudio's overall default may be an MME device).
        api, _ = _wasapi_devices(sd)
        self._stream = sd.OutputStream(
            device=sd.query_hostapis(api)["default_output_device"], samplerate=OUT_SR, channels=1,
            dtype="float32", blocksize=960, latency="low", callback=on_output,
            extra_settings=sd.WasapiSettings(auto_convert=True),
        )
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


# ---------------------------------------------------------------------------

def open_session(blocks: queue.Queue, virtual_mic: bool):
    cls = WindowsSession if sys.platform == "win32" else PipeWireSession
    return cls(blocks, virtual_mic)


def open_monitor():
    return WindowsMonitor() if sys.platform == "win32" else PipeWireMonitor()


class Player:
    """Plays a recorded take once to the default speakers/headphones. stop() never waits
    for the playing thread, and on_done runs only when the take played to the end."""

    def __init__(self, samples: np.ndarray, on_done) -> None:
        self._stopped = threading.Event()
        self._done = threading.Event()
        self._proc: subprocess.Popen | None = None
        threading.Thread(target=self._run, args=(samples, on_done), daemon=True).start()

    def _run(self, samples: np.ndarray, on_done) -> None:
        try:
            if sys.platform == "win32":
                import sounddevice as sd

                sd.play(samples, OUT_SR)
                while sd.get_stream().active and not self._stopped.is_set():
                    self._stopped.wait(0.05)
            else:
                self._proc = _pw_cat('media.name = "Voice Morph take" media.role = Music')
                if self._stopped.is_set():  # stop() ran before the process existed
                    self._proc.kill()
                else:
                    self._proc.stdin.write(samples.astype(np.float32).tobytes())
                    self._proc.stdin.close()
                    self._proc.wait()
        except (OSError, ValueError) as exc:
            log(f"take playback: {exc}")
        finally:
            self._done.set()
        if not self._stopped.is_set():
            on_done()

    def active(self) -> bool:
        return not self._done.is_set()

    def stop(self) -> None:
        self._stopped.set()
        if sys.platform == "win32":
            import sounddevice as sd

            sd.stop()
        elif self._proc is not None:
            self._proc.kill()


def play(samples: np.ndarray, on_done) -> Player:
    return Player(samples, on_done)


def undo_system_changes() -> None:
    if sys.platform == "win32":
        if PREV_SOURCE_FILE.exists():
            try:
                import winaudio

                winaudio.restore_capture(PREV_SOURCE_FILE.read_text().strip())
                PREV_SOURCE_FILE.unlink(missing_ok=True)
            except Exception as exc:
                log(f"restore default microphone: {exc}")
        return
    _remove_virtual_mic()


def raise_priority() -> None:
    """Windows: real-time audio must not starve behind other work (Linux: see the app's
    systemd scope)."""
    if sys.platform == "win32":
        import ctypes

        ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS)
