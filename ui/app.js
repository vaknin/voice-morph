(() => {
  const $ = (id) => document.getElementById(id);
  let state = { on: false, status: "loading", voice: null, mic: "", error: "" };
  const SLIDERS = ["age", "girl", "pitch"];
  // Values the user set and the engine may not have echoed yet; a slider shows these, never
  // an older engine state, so it cannot jump back while being dragged.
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
    $("play-label").textContent = state.playing ? "Stop" : state.take_s ? `Play ${state.take_s}s` : "Play";
    $("bypass").setAttribute("aria-pressed", String(!!state.bypass));
    $("bypass-label").textContent = state.bypass ? "A/B: Real voice" : "A/B: New voice";
    renderPresets();

    renderSliders();
  }

  function renderPresets() {
    const list = $("preset-list");
    const names = (state.presets || []).map((p) => p.name).join("\n");
    if (list.dataset.names === names) return;
    list.dataset.names = names;
    list.replaceChildren(...(state.presets || []).map((p) => {
      const chip = document.createElement("span");
      chip.className = "preset t-small";
      const use = document.createElement("button");
      use.textContent = p.name;
      use.title = "Use these settings";
      use.addEventListener("click", () => {
        Object.assign(pending, p.voice);
        sendVoice();
        renderSliders();
      });
      const del = document.createElement("button");
      del.textContent = "×";
      del.title = `Delete "${p.name}"`;
      del.addEventListener("click", () => send({ cmd: "delete_preset", name: p.name }));
      chip.append(use, del);
      return chip;
    }));
  }

  function sliderText(key, v) {
    if (key === "age") return Number.isInteger(v) ? `${v}` : v.toFixed(1);
    if (key === "girl") return v <= 0.02 ? "Boy" : v >= 0.98 ? "Girl" : `${Math.round(v * 100)}% girl`;
    return v === 0 ? "0" : `${v > 0 ? "+" : ""}${v.toFixed(1)} st`;
  }

  function renderSliders() {
    if (!state.voice) return;
    for (const key of SLIDERS) {
      const v = key in pending ? pending[key] : state.voice[key];
      if (document.activeElement !== $(key)) $(key).value = String(v);
      $(`${key}-val`).textContent = sliderText(key, Number($(key).value));
    }
  }

  function sendVoice() {
    clearTimeout(sendTimer);
    sendTimer = null;
    send({ cmd: "set_voice", voice: { ...state.voice, ...pending } });
  }

  for (const key of SLIDERS) {
    $(key).addEventListener("input", () => {
      pending[key] = Number($(key).value);
      $(`${key}-val`).textContent = sliderText(key, pending[key]);
      if (!sendTimer) sendTimer = setTimeout(sendVoice, 120);
    });
    $(key).addEventListener("change", sendVoice);
  }

  function renderLevel(msg) {
    const pct = Math.max(0, Math.min(100, ((msg.in_db + 60) / 60) * 100));
    $("meter-fill").style.width = `${pct}%`;
    if (msg.load > 0.95) $("hint").textContent = "The computer is too busy to keep up; the voice may stutter.";
  }

  function onMessage(msg) {
    if (msg.type === "state") {
      state = { ...state, ...msg };
      for (const key of Object.keys(pending)) {
        if (state.voice && Math.abs(state.voice[key] - pending[key]) < 1e-6) delete pending[key];
      }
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
  const bypass = () => send({ cmd: "set_bypass", on: !state.bypass });
  $("record").addEventListener("click", record);
  $("play").addEventListener("click", () => send({ cmd: "play_take", on: !state.playing }));
  $("bypass").addEventListener("click", bypass);
  $("preset-save").addEventListener("submit", (e) => {
    e.preventDefault();
    const name = $("preset-name").value.trim();
    if (!name) return;
    if (sendTimer) sendVoice();
    send({ cmd: "save_preset", name });
    $("preset-name").value = "";
  });
  document.addEventListener("keydown", (e) => {
    if (e.target !== document.body) return;
    if (e.key === " ") {
      e.preventDefault();
      toggle();
    } else if (e.key === "r" || e.key === "R") {
      record();
    } else if (e.key === "b" || e.key === "B") {
      bypass();
    }
  });

  render();
  connect();
})();
