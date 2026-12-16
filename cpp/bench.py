"""Time one SenseVoice call and one Kokoro call, after the models are loaded."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from engines import Speech

speech = Speech()
silent = np.zeros(16000, dtype=np.float32)
speech.recognize(silent)
speech.synth("你好", "female")
started = time.perf_counter()
speech.recognize(silent)
asr_ms = round((time.perf_counter() - started) * 1000)
started = time.perf_counter()
speech.synth("你好，我是小廣同學。", "female")
tts_ms = round((time.perf_counter() - started) * 1000)
print(f"python asr_ms {asr_ms}")
print(f"python tts_ms {tts_ms}")
