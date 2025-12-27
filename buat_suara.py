"""Compatibility wrapper for older project files that referenced `buat_suara.py`.

This simply re-exports the utilities implemented in `generate_sound.py` so
editors or scripts that still import `buat_suara` keep working.
"""

from __future__ import annotations

from typing import Optional

# Import the implementation from generate_sound (safe to import even if
# optional dependencies are missing; generate_sound handles that gracefully).
from generate_sound import ensure_sound_file, play_presensi_sound  # type: ignore

__all__ = ["ensure_sound_file", "play_presensi_sound"]


if __name__ == "__main__":
    # run a quick smoke test
    print("Running buat_suara smoke test")
    f = ensure_sound_file()
    if f:
        ok = play_presensi_sound(f)
        print("OK" if ok else "Play failed")
    else:
        print("Could not create sound file; install gTTS to enable generation")
