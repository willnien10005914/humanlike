"""Generate local, synthetic phone microphone fixtures (no recorded voices)."""
import sys
import wave

import numpy as np
from pathlib import Path

from engines import Speech


def main(folder, only=None):
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    speech = Speech()
    try:
        for name, text, voice in (
            ("zh", "小廣同學，你是誰？請簡短回答。", "female"),
            ("en", "Hey Xiao Guang, please answer in English. What's two plus two?", "female"),
            ("bystander", "王先生，外面的包裹是你的，我先放在門口。", "male"),
            ("interrupt", "小廣同學，先不用回答。", "female"),
            ("search", "小廣同學，幫我查一下台北今天的天氣。", "female"),
            ("no_wake", "請問，五加三等於多少？", "female"),
            ("news", "小廣同學，今天有什麼新聞？", "female"),
            ("yue", "小廣同學，請用廣東話回答。", "female"),
            ("intro", "小廣同學，我叫小明。", "female"),
            ("who", "小廣同學，我叫什麼名字？", "female"),
            ("rest", "小廣同學，你休息一下，我們跟別人聊天。", "female"),
            ("wake", "小廣同學。", "female"),
            ("trip", "小廣同學，有什麼熱門旅遊景點？", "female"),
            ("follow", "那你覺得今天適合出門嗎？", "female"),
            ("other_voice", "欸，你晚餐想吃什麼？我們去吃麵好不好？", "male"),
        ):
            if only and name != only:
                continue
            pcm = speech.synth(text, voice)
            with wave.open(str(dest / f"{name}.wav"), "wb") as w:
                w.setparams((1, 2, speech.rate, 0, "NONE", "not compressed"))
                w.writeframes(bytes(speech.rate // 2) + pcm + bytes(speech.rate * 2))
        if not only or only == "crowd":
            # Two people talking over each other, no wake word.
            a = np.frombuffer(speech.synth("我覺得這個週末我們應該去山上走走，順便吃個飯。", "male"), dtype="<i2").astype(np.int32)
            b = np.frombuffer(speech.synth("對啊，不過我昨天看到天氣預報說會下雨，要不要改日期？", "female"), dtype="<i2").astype(np.int32)
            n = max(len(a), len(b))
            mix = (np.pad(a, (0, n - len(a))) + np.pad(b, (0, n - len(b)))) // 2
            with wave.open(str(dest / "crowd.wav"), "wb") as w:
                w.setparams((1, 2, speech.rate, 0, "NONE", "not compressed"))
                w.writeframes(bytes(speech.rate // 2) + mix.astype("<i2").tobytes() + bytes(speech.rate * 2))
    finally:
        speech.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
