use crate::config::{self, Settings};
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{broadcast, mpsc, RwLock};

/// Supervises `daemon_vc.py`: forwards UI commands to its stdin and fans its JSON events
/// out to every connected UI. The last `state` event is cached for new connections.
#[derive(Clone)]
pub struct WorkerHandle {
    cmd_tx: mpsc::UnboundedSender<Value>,
    pub events_tx: broadcast::Sender<String>,
    pub state: Arc<RwLock<Value>>,
    shutting_down: Arc<AtomicBool>,
}

impl WorkerHandle {
    pub fn spawn(settings: Settings) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<Value>();
        let (events_tx, _) = broadcast::channel::<String>(256);
        let state = Arc::new(RwLock::new(json!({
            "type": "state", "on": false, "listen": false, "status": "loading", "voice": settings.voice,
            "bypass": false, "recording": false, "take_s": 0.0, "playing": false, "presets": [],
            "mic": "", "error": ""
        })));
        let shutting_down = Arc::new(AtomicBool::new(false));
        tokio::spawn(supervisor_loop(
            cmd_rx,
            events_tx.clone(),
            state.clone(),
            settings,
            shutting_down.clone(),
        ));
        Self { cmd_tx, events_tx, state, shutting_down }
    }

    /// Accepts only the commands the UI may send.
    pub fn send_ui_command(&self, cmd: Value) {
        match cmd.get("cmd").and_then(|c| c.as_str()) {
            Some(
                "set_on" | "set_listen" | "set_voice" | "get_state" | "set_bypass" | "record"
                | "play_take" | "save_preset" | "delete_preset",
            ) => {
                let _ = self.cmd_tx.send(cmd);
            }
            _ => {}
        }
    }

    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.send(json!({ "cmd": "quit" }));
    }
}

async fn supervisor_loop(
    mut cmd_rx: mpsc::UnboundedReceiver<Value>,
    events_tx: broadcast::Sender<String>,
    state: Arc<RwLock<Value>>,
    mut settings: Settings,
    shutting_down: Arc<AtomicBool>,
) {
    let dir = config::engine_dir();
    let script = dir.join("daemon_vc.py");

    while !shutting_down.load(Ordering::SeqCst) {
        let mut child = match engine_command(&dir, &script)
            .current_dir(&dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let msg = json!({ "type": "error", "message": format!("Failed to start engine ({}): {e}", script.display()) });
                let _ = events_tx.send(msg.to_string());
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                continue;
            }
        };

        let mut stdin = child.stdin.take().expect("piped stdin");
        let mut lines = BufReader::new(child.stdout.take().expect("piped stdout")).lines();

        // Older settings held a voice name; only slider values are sent back.
        if let Some(voice) = settings.voice.as_ref().filter(|v| v.is_object()) {
            let cmd = json!({ "cmd": "set_voice", "voice": voice });
            let _ = stdin.write_all(format!("{cmd}\n").as_bytes()).await;
        }

        loop {
            tokio::select! {
                line = lines.next_line() => {
                    let Ok(Some(line)) = line else { break };
                    let Ok(val) = serde_json::from_str::<Value>(&line) else { continue };
                    if val.get("type").and_then(|t| t.as_str()) == Some("state") {
                        let voice = val.get("voice").filter(|v| v.is_object()).cloned();
                        if voice.is_some() && voice != settings.voice {
                            settings.voice = voice;
                            if let Err(e) = config::save_settings(&settings) {
                                eprintln!("[config] save failed: {e}");
                            }
                        }
                        *state.write().await = val;
                    }
                    let _ = events_tx.send(line);
                }
                cmd = cmd_rx.recv() => {
                    let Some(cmd) = cmd else { break };
                    let is_quit = cmd.get("cmd").and_then(|c| c.as_str()) == Some("quit");
                    if stdin.write_all(format!("{cmd}\n").as_bytes()).await.is_err() {
                        break;
                    }
                    let _ = stdin.flush().await;
                    if is_quit {
                        // The daemon turns OFF (restores the default mic) before exiting.
                        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), child.wait()).await;
                        let _ = child.kill().await;
                        return;
                    }
                }
            }
        }

        let _ = child.wait().await;
        if !shutting_down.load(Ordering::SeqCst) {
            eprintln!("[worker] daemon_vc.py exited unexpectedly; restarting in 1s");
            let msg = json!({ "type": "error", "message": "The voice engine stopped and is restarting; Voice Morph is OFF." });
            let _ = events_tx.send(msg.to_string());
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    }
}

/// Linux: real-time audio must not starve when builds saturate the laptop, so the engine
/// runs in its own systemd scope with 10x the default CPU weight and its memory kept out of
/// swap (under memory pressure, swapped-out model pages stalled it 2x past real time). No
/// root or rtkit needed; `systemd-run --scope` execs the command, so the child is python.
#[cfg(target_os = "linux")]
fn engine_command(dir: &std::path::Path, script: &std::path::Path) -> Command {
    let mut cmd = Command::new("systemd-run");
    cmd.args([
        "--user", "--scope", "--quiet", "--collect",
        "-p", "CPUWeight=1000", "-p", "MemorySwapMax=0", "--",
    ])
    .arg(config::engine_python(dir))
    .arg("-u")
    .arg(script)
    .stderr(Stdio::inherit());
    cmd
}

/// Windows: no console window; the daemon raises its own priority class. A GUI app has no
/// stderr to inherit (Python would then have none and crash on its first log line), so the
/// engine's log goes to engine.log next to it.
#[cfg(windows)]
fn engine_command(dir: &std::path::Path, script: &std::path::Path) -> Command {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let log = std::fs::File::create(dir.join("engine.log"))
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let mut cmd = Command::new(config::engine_python(dir));
    cmd.arg("-u").arg(script).creation_flags(CREATE_NO_WINDOW).stderr(log);
    cmd
}
