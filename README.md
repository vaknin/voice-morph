# Voice Morph

A real-time voice changer with one ON/OFF button. It makes your voice sound like a teenage
boy or girl; your words, accent and intonation stay yours. Works in Zoom, Meet, Discord,
browsers and any other app that uses a microphone.

- **Boy / Girl** picks the voice; **Pitch** moves it up (younger) or down (older).
- **Hear myself** plays the new voice to your headphones; **Record** and **Play** let you
  check a take.
- **ON** creates a virtual microphone and makes it the default; **OFF** puts everything back.

## Windows (64-bit)

1. Download **VoiceMorph-Setup.exe** from the [latest release](https://github.com/vaknin/voice-morph/releases/latest).
2. Run it and click through. It also installs the virtual microphone
   ([VB-Audio Virtual Cable](https://vb-audio.com/Cable/), free) if you don't have it yet.
   If Windows asks to restart after that, restart.
3. Open **Voice Morph** from the Start menu and press **ON**.
   In Zoom, set the microphone to "Same as system" or "CABLE Output".

Windows SmartScreen may warn that the installer is from an unknown publisher (it isn't
code-signed): click **More info → Run anyway**.

## Linux (PipeWire)

Needs Rust (`cargo`), Python 3.10+, GTK 3 and WebKitGTK 4.1, and PipeWire's `pactl` and `pw-cat`.

```sh
git clone https://github.com/vaknin/voice-morph && cd voice-morph && ./install.sh
```

Then start Voice Morph from your app launcher. While ON, every app that records your
microphone gets the new voice; the "Voice Morph Microphone" exists only while ON.

## How it works

Two engines; the app picks RVC when its model files are installed, else the DSP engine.

**RVC** (`rvc_engine.py`, Linux for now): a neural voice model re-voices your speech, keeping
your words, accent and pitch contour ([RVC v2](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
run as ONNX models through OpenVINO on the CPU, streamed like RVC's realtime GUI: 0.5 s blocks
with 1 s of context, SOLA joins, 48 kHz output). Nothing is gated: sounds the model cannot
voice (laughs, coughs, breaths) pass through as they are. Delay is about 1 s, and it needs
most of an 8-core CPU. Its model files go in `~/.local/share/voicemorph/rvc/` and are not
distributed here: the public teen voice models it was tested with do not allow redistribution.

**DSP** (`natural_vc.py`): streams your microphone in 20 ms blocks through
[Rubber Band](https://breakfastquay.com/rubberband/) (R3 engine, real-time mode, via
[pylibrb](https://github.com/pawel-glomski/pylibrb)), which shifts the pitch (keeping the
shape of your intonation) and scales the formants. The shift is the target pitch over your
own median pitch, measured live with WORLD's DIO tracker
([pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder)). The target
pitches come from real 12–16-year-old speakers in
[Samrómur Children](https://huggingface.co/datasets/language-and-voice-lab/samromur_children)
(CC BY 4.0). The app is Rust (tao/wry) around a small Python engine (`daemon_vc.py`).

Optional hooks: executables `~/.config/voicemorph/hooks/session-start` and `session-stop`
run when Voice Morph starts and stops using the microphone (ON, Hear myself or Record), for
example to pause heavy background jobs while the voice model needs the CPU.

## License

Voice Morph's own code is MIT. It uses the Rubber Band Library, which is GPL-2.0-or-later,
so the Windows installer as a whole is distributed under the GPL (all source is in this
repository). Bundled fonts: Rubik and Geist Mono (SIL Open Font License). VB-Audio Virtual
Cable is a separate product by VB-Audio Software, downloaded from their site by the installer.
