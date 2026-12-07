use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// What survives a restart: only the voice sliders ({"age", "girl", "pitch"}, as the engine
/// reports them). Voice Morph always starts OFF.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub voice: Option<serde_json::Value>,
}

/// Where daemon_vc.py and its Python live: $VOICEMORPH_DIR, else next to the executable
/// (the Windows install), else this source tree (the Linux build).
pub fn engine_dir() -> PathBuf {
    let has_engine = |p: &Path| p.join("daemon_vc.py").exists();
    if let Some(p) = std::env::var_os("VOICEMORPH_DIR").map(PathBuf::from).filter(|p| has_engine(p)) {
        return p;
    }
    if let Some(p) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        if has_engine(&p) {
            return p;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The engine's Python: the bundled one on Windows, the source tree's venv on Linux.
pub fn engine_python(dir: &Path) -> PathBuf {
    if cfg!(windows) {
        dir.join("python").join("python.exe")
    } else {
        dir.join(".venv/bin/python")
    }
}

fn settings_path() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    };
    base.unwrap_or_else(std::env::temp_dir).join("voicemorph").join("config.json")
}

pub fn runtime_addr_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("voicemorph.addr")
}

pub fn load_settings() -> Settings {
    std::fs::read_to_string(settings_path())
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

pub fn save_settings(settings: &Settings) -> std::io::Result<()> {
    save_atomic(&settings_path(), &serde_json::to_string_pretty(settings)?)
}

fn save_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content)?;
    std::fs::rename(&tmp, path)
}
