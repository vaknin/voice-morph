(() => {
  const $ = (id) => document.getElementById(id);
  let state = { on: false, status: "loading", voice: null, voices: [], mic: "", error: "" };
  // The voice (id) and pitch (semitones) the user picked and the engine may not have echoed
  // yet; the buttons and the slider show these, never an older engine state, so the slider
  // cannot jump back while being dragged.
  const pending = {};
  let sendTimer = null;
  let ws = null;
  let toastTimer = null;

  function send(cmd) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(cmd));
  }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 6000);
  }

  function render() {
    const power = $("power");
    const busy = state.status === "loading" || state.status === "starting";
    power.disabled = state.status === "loading";
    power.setAttribute("aria-pressed", String(state.on));
    power.classList.toggle("busy", busy);
    $("power-label").textContent = state.on ? "ON" : "OFF";
    $("meter").classList.toggle("visible", state.on || state.listen);
    const listen = $("listen");
    listen.disabled = state.status === "loading" || state.status === "starting";
    listen.setAttribute("aria-pressed", String(!!state.listen));

    const status = $("status");
    const hint = $("hint");
    if (state.status === "loading") {
      status.textContent = "Starting…";
      hint.textContent = "";
    } else if (state.status === "starting") {
      status.textContent = "Turning on…";
      hint.textContent = "";
    } else if (state.on) {
      status.textContent = "Voice changing is on.";
      hint.textContent = (state.all_apps
        ? "Every app recording your microphone now hears the new voice."
        : `Apps using the default microphone now hear the new voice. In Zoom pick "Same as system" or "${state.virtual_mic}".`) +
        (state.mic ? ` Listening to: ${state.mic}.` : "");
    } else if (state.status === "error") {
      status.textContent = state.error || "Something went wrong.";
      hint.textContent = "Your microphone is unchanged.";
    } else {
      status.textContent = state.listen
        ? "Previewing: only you hear the new voice. Your microphone is unchanged."
        : "Off. Your microphone is unchanged.";
      hint.textContent = "";
    }
    if (state.listen && state.status !== "error") {
      hint.textContent += (hint.textContent ? " " : "") + "Use headphones while listening, or it will echo.";
    }

    const ready = state.status !== "loading" && state.status !== "starting";
    const record = $("record");
    record.disabled = !ready;
    record.setAttribute("aria-pressed", String(!!state.recording));
    $("record-label").textContent = state.recording ? "Stop" : "Record";
    const play = $("play");
    play.disabled = !ready || !state.take_s || state.recording;
    play.setAttribute("aria-pressed", String(!!state.playing));
    $("play-label").textContent = state.rendering ? "Converting…"
      : state.playing ? "Stop" : state.take_s ? `Play ${state.take_s}s` : "Play";

    renderVoice();
  }

  function sliderText(v) {
    return `${v > 0 ? "+" : ""}${v} semitones`;
  }

  function pickVoice(id) {
    pending.id = id;
    delete pending.semitones;
    send({ cmd: "set_voice", voice: { id } });  // it comes back at the pitch it was left at
    renderVoice();
  }

  function renderVoice() {
    const voice = state.voice;
    const now = voice && state.voices.find((v) => v.id === voice.id);
    if (!now) return;  // the engine is still loading
    const box = $("voices");
    const ids = state.voices.map((v) => v.id).join();
    if (box.dataset.ids !== ids) {
      box.dataset.ids = ids;
      box.hidden = state.voices.length < 2;
      box.replaceChildren(...state.voices.map((v) => {
        const b = document.createElement("button");
        b.className = "listen t-label";
        b.dataset.id = v.id;
        b.textContent = v.name;
        b.addEventListener("click", () => pickVoice(v.id));
        return b;
      }));
    }
    const id = pending.id ?? voice.id;
    for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
    // The slider is the engine's voice; it follows once a newly picked one has loaded.
    const slider = $("semitones");
    slider.disabled = "id" in pending;
    slider.min = now.min;
    slider.max = now.max;
    if (document.activeElement !== slider) slider.value = String(pending.semitones ?? voice.semitones);
    $("semitones-val").textContent = sliderText(Number(slider.value));
  }

  function sendVoice() {
    clearTimeout(sendTimer);
    sendTimer = null;
    if ("semitones" in pending) send({ cmd: "set_voice", voice: { id: state.voice.id, semitones: pending.semitones } });
  }

  $("semitones").addEventListener("input", () => {
    pending.semitones = Number($("semitones").value);
    $("semitones-val").textContent = sliderText(pending.semitones);
    if (!sendTimer) sendTimer = setTimeout(sendVoice, 120);
  });
  $("semitones").addEventListener("change", sendVoice);

  function renderLevel(msg) {
    const pct = Math.max(0, Math.min(100, ((msg.in_db + 60) / 60) * 100));
    $("meter-fill").style.width = `${pct}%`;
    if (msg.load > 0.95) $("hint").textContent = "The computer is too busy to keep up; the voice may stutter.";
  }

  function onMessage(msg) {
    if (msg.type === "state") {
      state = { ...state, ...msg };
      if (state.voice && pending.id === state.voice.id) delete pending.id;
      if (state.voice && Math.abs(state.voice.semitones - pending.semitones) < 1e-6) delete pending.semitones;
      render();
    } else if (msg.type === "level") {
      if (state.on || state.listen) renderLevel(msg);
    } else if (msg.type === "error") {
      toast(msg.message || "Engine error");
    }
  }

  function connect() {
    ws = new WebSocket(`ws://${location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data));
      } catch {}
    };
    ws.onclose = () => setTimeout(connect, 1000);
  }

  function toggle() {
    if (state.status === "loading") return;
    send({ cmd: "set_on", on: !state.on });
  }

  $("power").addEventListener("click", toggle);
  $("listen").addEventListener("click", () => {
    if (state.status !== "loading") send({ cmd: "set_listen", on: !state.listen });
  });
  const record = () => {
    if (state.status !== "loading") send({ cmd: "record", on: !state.recording });
  };
  $("record").addEventListener("click", record);
  $("play").addEventListener("click", () => send({ cmd: "play_take", on: !(state.playing || state.rendering) }));
  document.addEventListener("keydown", (e) => {
    if (e.target !== document.body) return;
    if (e.key === " ") {
      e.preventDefault();
      toggle();
    } else if (e.key === "r" || e.key === "R") {
      record();
    }
  });

  render();
  connect();
})();
