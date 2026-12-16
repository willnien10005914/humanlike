#!/usr/bin/env python3
"""Standard dialogue checks for the offline knowledge RAG path.

Seed a temporary store (or reuse --db), force the brain offline, then ask 小廣同學
weather / news / travel / joke / tech questions and assert the replies mention
the knowledge version and the cached facts.

    .venv/bin/python -m tests.verify_knowledge
    .venv/bin/python -m tests.verify_knowledge --db .runtime/knowledge/store.sqlite --live-agent
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conversation import Conversation
from engines import Clip, Offline, PROMPTS, Recognized, VOICES, Voice
from knowledge import Knowledge
from knowledge_agent import run as refresh_knowledge


class Wire:
    def __init__(self):
        self.events = []

    async def send_json(self, msg):
        self.events.append(msg)

    async def send_bytes(self, msg):
        self.events.append({"type": "audio", "pcm": msg[4:]})

    def of(self, typ):
        return [event for event in self.events if event["type"] == typ]


class Speech:
    def __init__(self):
        self.rate = 24000
        self.asr_pool = ThreadPoolExecutor(1)
        self.tts_pool = ThreadPoolExecutor(1)
        self.speaker_pool = ThreadPoolExecutor(1)
        self.text = ""
        self.event = "Speech"
        self.embedding, self.db, self.seconds, self.mixed = None, -20., .5, None
        self.clips = {}
        for voice in VOICES:
            for lang, prompts in PROMPTS.items():
                for kind in prompts:
                    self.clips[voice, lang, kind] = tuple(Clip(f"{kind}{i}", bytes([0x12, 0x34])) for i in range(2))
                for style in ("polite", "annoyed", "happy", "sad"):
                    self.clips[voice, lang, f"filler:{style}"] = (Clip("filler", b"\x12\x34"),)

    def recognize(self, _):
        return Recognized(self.text, self.event)

    def voiceprint(self, _):
        return Voice(self.embedding, self.db, self.seconds)

    def consistency(self, _):
        return self.mixed

    def synth(self, text, voice, speed=1.02, lang="zh"):
        self.last = text
        return b"\x30\x40"


class Brain:
    search_url = "http://localhost:8888"
    accepted = True

    def __init__(self):
        self.streamed = False
        self.offline = True
        self.results = None
        self.offline_preface = ""

    async def classify(self, *args, **opts):
        return True

    async def lookup(self, kind, text, lang):
        self.kind = kind
        raise Offline("ClientConnectorError")

    async def weather(self, place, lang):
        raise Offline("ClientConnectorError")

    async def stream(self, messages, lang, results, *, style="polite", kind=None, today="", memory=None,
                     previous="", offline_preface=""):
        self.streamed = True
        self.results = results
        self.offline_preface = offline_preface
        if offline_preface:
            yield offline_preface
        if results:
            yield "根據快取資料，" + results[0]["snippet"][:40]
        else:
            yield "我先用本機知識庫回答。"


CASES = (
    {
        "name": "weather",
        "ask": "小廣同學，台北現在天氣如何？",
        "expect": ("沒有網路", "知識是到", "22"),
        "seed": ("weather", [{
            "title": "台北天氣",
            "body": "台北現在 22 度，多雲，沒有下雨。",
            "place": "台北",
            "payload": {"place": "台北", "temperature": 22, "precipitation": 0, "code": 2},
        }]),
        "quick": True,
    },
    {
        "name": "news",
        "ask": "小廣同學，今天有什麼新聞？",
        "expect": ("沒有網路", "知識是到", "國際"),
        "seed": ("news", [{
            "title": "國際快訊",
            "body": "國際會議討論氣候合作進度。",
            "source": "https://example.test/world",
        }]),
        "quick": False,
    },
    {
        "name": "tech",
        "ask": "小廣同學，幫我查台積電的科技新知",
        "expect": ("沒有網路", "知識是到", "製程"),
        "seed": ("tech", [{
            "title": "台積電",
            "body": "台積電公布先進製程與產能規劃。",
            "source": "https://example.test/tsmc",
        }]),
        "quick": False,
    },
    {
        "name": "travel",
        # Avoid the words 旅遊/旅行 so kind becomes search and hits the offline RAG path.
        "ask": "小廣同學，上網查京都一日行程",
        "expect": ("沒有網路", "知識是到", "京都"),
        "seed": ("travel", [{
            "title": "京都旅遊",
            "body": "京都可走清水寺、祇園，避開尖峰人潮較舒服。",
            "place": "京都",
        }]),
        "quick": False,
    },
    {
        "name": "joke",
        "ask": "小廣同學，講個笑話",
        "expect": ("電梯",),
        "seed": ("joke", [{
            "title": "笑話",
            "body": "電梯很有禮貌，因為它總是請人先走。",
        }]),
        "quick": True,
    },
    {
        "name": "weather_us",
        "ask": "小廣同學，紐約現在天氣如何？",
        "expect": ("沒有網路", "知識是到", "紐約", "度"),
        "seed": ("weather", [{
            "title": "紐約天氣",
            "body": "紐約現在 5 度，陰天，沒有下雨。",
            "place": "紐約",
            "payload": {"place": "紐約", "temperature": 5, "precipitation": 0, "code": 3},
        }]),
        "quick": True,
    },
    {
        "name": "music",
        "ask": "小廣同學，有什麼流行歌？",
        "expect": ("知識是到", "流行歌", "告白氣球"),
        "seed": ("music", [{
            "title": "告白氣球",
            "body": "告白氣球，演唱：周杰倫",
            "source": "seed",
        }, {
            "title": "Anti-Hero",
            "body": "Anti-Hero，演唱：Taylor Swift",
            "source": "seed",
        }]),
        "quick": True,
    },
)


async def run_case(case, knowledge_path):
    # Fresh store per case so earlier seeds cannot leak into later retrieval.
    knowledge = Knowledge(Path(knowledge_path))
    for category in ("weather", "news", "joke", "travel", "tech", "music"):
        knowledge.replace_category(category, [], refreshed_at="2026-12-14T07:30:00")
    category, rows = case["seed"]
    knowledge.replace_category(category, rows, refreshed_at="2026-12-14T07:30:00")
    speech = Speech()
    wire = Wire()
    brain = Brain()
    session = Conversation(wire, speech, brain, "female", vad=object(), knowledge=knowledge)
    try:
        speech.text = case["ask"]
        session.epoch += 1
        await session.turn(np.zeros(512, dtype=np.float32))
        replies = [event["text"] for event in wire.of("assistant")]
        text = replies[-1] if replies else ""
        missing = [needle for needle in case["expect"] if needle not in text]
        return {
            "name": case["name"],
            "ask": case["ask"],
            "reply": text,
            "ok": not missing,
            "missing": missing,
            "streamed": brain.streamed,
        }
    finally:
        await session.close()
        knowledge.close()
        speech.asr_pool.shutdown(cancel_futures=True)
        speech.tts_pool.shutdown(cancel_futures=True)
        speech.speaker_pool.shutdown(cancel_futures=True)


async def main(db=None, live_agent=False):
    folder = None
    if db:
        path = Path(db)
        knowledge = Knowledge(path)
    else:
        folder = tempfile.TemporaryDirectory()
        knowledge = Knowledge(Path(folder.name) / "store.sqlite")
    report = []
    try:
        if live_agent:
            await refresh_knowledge(["weather", "news", "tech", "joke", "travel"], knowledge.path)
            # Re-open after agent writes.
            knowledge.close()
            knowledge = Knowledge(knowledge.path)
            # Live agent path: only check that offline weather/news replies mention the version.
            speech = Speech()
            wire = Wire()
            brain = Brain()
            session = Conversation(wire, speech, brain, "female", vad=object(), knowledge=knowledge)
            try:
                for ask in (
                    "小廣同學，台北現在天氣如何？",
                    "小廣同學，紐約現在天氣如何？",
                    "小廣同學，今天有什麼新聞？",
                    "小廣同學，有什麼流行歌？",
                    "小廣同學，講個笑話",
                ):
                    speech.text = ask
                    session.epoch += 1
                    wire.events.clear()
                    await session.turn(np.zeros(512, dtype=np.float32))
                    replies = [event["text"] for event in wire.of("assistant")]
                    text = replies[-1] if replies else ""
                    need_version = any(word in ask for word in ("天氣", "新聞", "流行歌"))
                    ok = bool(text) and ((not need_version) or ("知識是到" in text))
                    report.append({"ask": ask, "reply": text, "ok": ok, "live": True})
                    print(("PASS" if ok else "FAIL"), ask, "=>", text[:160])
            finally:
                await session.close()
                speech.asr_pool.shutdown(cancel_futures=True)
                speech.tts_pool.shutdown(cancel_futures=True)
                speech.speaker_pool.shutdown(cancel_futures=True)
        else:
            # Deduplicate names because travel case overrides ask.
            seen = set()
            for case in CASES:
                key = case["name"]
                if key in seen:
                    continue
                seen.add(key)
                result = await run_case(case, knowledge.path)
                report.append(result)
                print(("PASS" if result["ok"] else "FAIL"), result["name"], "=>", result["reply"][:160])
                if not result["ok"]:
                    print("  missing:", result["missing"])
        failed = [item for item in report if not item.get("ok")]
        stamp = knowledge.as_of()
        print(json.dumps({"passed": len(report) - len(failed), "failed": len(failed), "as_of": stamp},
                         ensure_ascii=False))
        return 1 if failed else 0
    finally:
        knowledge.close()
        if folder:
            folder.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=None)
    parser.add_argument("--live-agent", action="store_true", help="Refresh from the network first")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.db, args.live_agent)))
