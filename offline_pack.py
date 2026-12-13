"""Build device-local fallback audio once, before deploying the web service."""
import base64
import gzip
import json
import os

from engines import RUNTIME_DIR, Speech, VOICES

PACK = RUNTIME_DIR / "offline-pack.json"
LINES = {
    "nan": {
        "lost": ("等我一下，這馬斷線。連回來就閣繼續講。",),
        "waiting": ("網路這馬無穩，小等一下。", "唉，我頭先講到佗位？"),
        "back": ("我轉來矣，麻煩閣講一遍。",),
    },
    "yue": {
        "lost": ("等等，斷咗線，我連返就繼續傾。",),
        "waiting": ("我個網絡去咗飲茶，等多陣呀。", "哎呀，我頭先講到邊呢？"),
        "back": ("我返嚟喇，唔該講多次。",),
    },
    "zh": {
        "lost": ("等我一下，我目前離線。接回來就能繼續聊。", "哎呀，連線走丟了。給我一點時間。"),
        "waiting": ("再等我一下。呃，我剛才講到哪裡啦？",
                    "我去上個 toilet……開玩笑的，我還在等網路。",
                    "不好意思，我先回個電話。啊對，我現在連不上線。"),
        "back": ("我回來了。剛才沒送到的那句，麻煩再說一次喔。",),
    },
    "en": {
        "lost": ("Give me a second. I'm offline, but I'll be back when the connection returns.",
                 "Oops, I lost the connection. Hang on a moment."),
        "waiting": ("One more second. Uh, where was I again?",
                    "Quick toilet break… kidding. I'm still waiting for the connection.",
                    "Sorry, I have to take a call. Oh, right. I'm offline."),
        "back": ("I'm back. If I missed what you said, could you say it again?",),
    },
}


def build():
    speech = Speech()
    try:
        pack = json.loads(PACK.read_text()) if PACK.exists() else {}
        if pack.get("rate") != speech.rate:
            pack = {"rate": speech.rate, "voices": {}}
        for voice in VOICES:
            existing = pack["voices"].setdefault(voice, {})
            for language, prompts in LINES.items():
                groups = {}
                for kind, texts in prompts.items():
                    old = existing.get(language, {}).get(kind, [])
                    if tuple(line["text"] for line in old) == texts:
                        groups[kind] = old
                        continue
                    groups[kind] = [
                        {"text": text, "pcm": base64.b64encode(speech.synth(text, voice, lang=language)).decode("ascii")}
                        for text in texts
                    ]
                pack["voices"][voice][language] = groups
                print(f"Rendered: {voice} {language}", flush=True)
        PACK.parent.mkdir(exist_ok=True)
        serialized = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode()
        for path, data in ((PACK, serialized), (PACK.with_suffix(".json.gz"), gzip.compress(serialized, compresslevel=5))):
            temporary = path.with_suffix(f".{os.getpid()}.part")
            temporary.write_bytes(data)
            temporary.replace(path)
    finally:
        speech.close()


if __name__ == "__main__":
    build()
