# Voice Morph

A real-time voice changer with one ON/OFF button. It makes your voice sound like a teenage
boy or girl by changing only its **pitch and formants**: your words, accent and intonation
stay exactly yours. Works in Zoom, Meet, Discord, browsers and any other app that uses a
microphone. Delay is about 0.1 s, and it runs on any ordinary CPU.

- **Age** (12–16) and **Boy / Girl** pick the target voice; **Pitch** fine-tunes it.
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

`natural_vc.py` streams your microphone through [WORLD](https://github.com/mmorise/World)
([pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder)) in 20 ms
steps: it analyses pitch, spectral envelope and aperiodicity, scales the pitch contour
(keeping its shape), stretches the envelope along frequency (the formants), and
resynthesises. The target pitches come from real 12–16-year-old speakers in
[Samrómur Children](https://huggingface.co/datasets/language-and-voice-lab/samromur_children)
(CC BY 4.0). The app is Rust (tao/wry) around a small Python engine (`daemon_vc.py`).

## License

MIT. Bundled fonts: Rubik and Geist Mono (SIL Open Font License). VB-Audio Virtual Cable
is a separate product by VB-Audio Software, downloaded from their site by the installer.
