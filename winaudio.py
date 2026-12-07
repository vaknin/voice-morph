"""
Windows default audio devices: read them and switch them (Windows only), via pycaw.

Also a command line for install.ps1, which must undo VB-Audio Virtual Cable's habit of
making itself the default device when installed:
  python winaudio.py snapshot FILE   # save the default playback and recording devices
  python winaudio.py restore FILE    # make them the defaults again
"""

from __future__ import annotations

import ctypes
import json
import sys

from pycaw.constants import DEVICE_STATE, EDataFlow, ERole
from pycaw.pycaw import AudioUtilities

ROLES = [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications]


def _com() -> None:
    # Each thread that talks COM must initialise it; repeated calls are harmless.
    ctypes.windll.ole32.CoInitialize(None)


def _default(flow: EDataFlow) -> tuple[str, str]:
    _com()
    dev = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(flow.value, ERole.eConsole.value)
    return dev.GetId(), AudioUtilities.CreateDevice(dev).FriendlyName


def _endpoints(flow: EDataFlow) -> list[tuple[str, str]]:
    _com()
    return [
        (d.id, d.FriendlyName)
        for d in AudioUtilities.GetAllDevices(flow.value, DEVICE_STATE.ACTIVE.value)
    ]


def _set_default(device_id: str) -> None:
    _com()
    AudioUtilities.SetDefaultDevice(device_id, ROLES)


def default_capture() -> tuple[str, str]:
    """(endpoint id, friendly name) of the default recording device."""
    return _default(EDataFlow.eCapture)


def set_default_capture(name_part: str) -> None:
    match = next((i for i, name in _endpoints(EDataFlow.eCapture) if name_part in name), None)
    if match is None:
        raise RuntimeError(f'No recording device named "{name_part}".')
    _set_default(match)


def restore_capture(device_id: str) -> None:
    if any(i == device_id for i, _ in _endpoints(EDataFlow.eCapture)):
        _set_default(device_id)


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("snapshot", "restore"):
        print(__doc__, file=sys.stderr)
        return 2
    cmd, path = argv[1], argv[2]
    flows = {"render": EDataFlow.eRender, "capture": EDataFlow.eCapture}
    if cmd == "snapshot":
        with open(path, "w", encoding="utf-8") as f:
            json.dump({key: _default(flow)[0] for key, flow in flows.items()}, f)
    else:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        for key, flow in flows.items():
            if any(i == saved[key] for i, _ in _endpoints(flow)):
                _set_default(saved[key])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
