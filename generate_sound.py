"""Utility to create and play a presensi (attendance) sound.

This file tolerates missing optional dependencies so the editor (Pylance)
and runtime give clearer messages. To fix the editor diagnostics install
the dependencies in your environment:

    pip install -r requirements.txt

"""

import os
from typing import Optional

_gtts_available = True
_playsound_available = True
try:
    from gtts import gTTS  # type: ignore
except Exception:
    _gtts_available = False

try:
    from playsound import playsound  # type: ignore
except Exception:
    _playsound_available = False

# Default text for the voice
DEFAULT_TEXT = "Welcome aboard, your presence has been recorded successfully."
DEFAULT_FILE = "suara_presensi.mp3"


def ensure_sound_file(text: str = DEFAULT_TEXT, filename: str = DEFAULT_FILE) -> Optional[str]:
    """Create the MP3 file using gTTS if available.

    Returns the filename if created or already exists, otherwise None.
    """
    if os.path.exists(filename):
        return filename

    if not _gtts_available:
        print("gTTS is not installed. Install with: pip install gTTS")
        return None

    try:
        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(filename)
        print(f"File '{filename}' berhasil dibuat!")
        return filename
    except Exception as e:
        print(f"Failed to generate sound file: {e}")
        return None


def play_presensi_sound(filename: str = DEFAULT_FILE) -> bool:
    """Play the presensi sound. Returns True on success.

    If the file does not exist this will try to create it first.
    """
    if not os.path.exists(filename):
        created = ensure_sound_file(filename=filename)
        if not created:
            return False

    if not _playsound_available:
        print("playsound is not installed. Install with: pip install playsound")
        return False

    try:
        playsound(filename)
        return True
    except Exception as e:
        print(f"Failed to play sound: {e}")
        return False


if __name__ == "__main__":
    # Quick smoke test when run directly
    print("Running quick test: ensure + play presensi sound")
    file = ensure_sound_file()
    if file:
        print("Attempting to play generated file...")
        ok = play_presensi_sound(file)
        print("Played successfully" if ok else "Failed to play")
    else:
        print("Could not create sound file. See messages above.")
