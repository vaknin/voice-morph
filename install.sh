#!/usr/bin/env bash
# Builds and installs Voice Morph for the current user (Linux, PipeWire).
# Needs: cargo, python3 (3.10+), GTK 3 + WebKitGTK 4.1 development files, pactl and pw-cat.
# The engine runs from this folder (its .venv); the "Voice Morph Microphone" exists only
# while Voice Morph is ON, nothing is installed into PipeWire.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

if command -v uv >/dev/null; then
  uv venv --allow-existing -q "$here/.venv"
  uv pip install -q --python "$here/.venv/bin/python" -r "$here/requirements.txt"
else
  python3 -m venv "$here/.venv"
  "$here/.venv/bin/pip" install -q -r "$here/requirements.txt"
fi

cargo build --release --manifest-path "$here/Cargo.toml"
target=$(cargo metadata --format-version 1 --no-deps --manifest-path "$here/Cargo.toml" | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')
bin_dir=$HOME/.local/bin
data_dir=${XDG_DATA_HOME:-$HOME/.local/share}
mkdir -p "$bin_dir" "$data_dir/applications" "$data_dir/icons/hicolor/scalable/apps"

install -m 755 "$target/release/voicemorph" "$bin_dir/.voicemorph.new"
mv "$bin_dir/.voicemorph.new" "$bin_dir/voicemorph"
sed "s|^Exec=.*|Exec=$bin_dir/voicemorph|" "$here/contrib/voicemorph.desktop" > "$data_dir/applications/voicemorph.desktop"
install -m 644 "$here/ui/voicemorph.svg" "$data_dir/icons/hicolor/scalable/apps/voicemorph.svg"

# Remove a virtual mic an earlier version may have left loaded.
if command -v pactl >/dev/null && ! pgrep -f daemon_vc.py >/dev/null; then
  pactl list short modules 2>/dev/null | awk -F'\t' '/sink_name=voicemorph_(sink|mic)|source_name=voicemorph_mic/ {print $1}' | sort -rn |
    while read -r id; do pactl unload-module "$id"; done
fi
command -v update-desktop-database >/dev/null && update-desktop-database "$data_dir/applications" >/dev/null 2>&1 || true

echo "Installed Voice Morph: $bin_dir/voicemorph (also in your app launcher)."
