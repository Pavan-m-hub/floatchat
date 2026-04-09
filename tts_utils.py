# tts_utils.py
import time
from gtts import gTTS

from config import STATIC_DIR


def speak_text_tts_to_file(text):
    """
    Convert 'text' to an MP3 file in the static/ folder (if gTTS is available).
    Returns a relative URL (e.g., '/static/tts_xxx.mp3') or None.
    """
    if not text or not text.strip():
        return None
    try:
        tts = gTTS(text=text, lang="en")
        filename = f"tts_{int(time.time())}.mp3"
        path = STATIC_DIR / filename
        tts.save(str(path))
        return f"/static/{filename}"
    except Exception as e:
        print(f"[WARN] TTS generation failed: {e}")
        return None
