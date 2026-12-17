import asyncio
import base64
import struct
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import attention
from conversation import (
    NAMED_CHATTER, clock_reply,
    Conversation, DATE_ASK, addressed_text, agrees_to_play, calendar_reply, confirmed_weather_place,
    correct_homophones, is_affirmation,
    looks_like_mandarin, mostly_cjk, polish, prompt_tone, requested_language,
    split_phrase, strip_language_request, switch_only, switch_question, wants_media_stop, wants_stop,
)
from engines import (
    FILLERS, INPUT_RATE, PROMPTS, STOCK, VOICES, WHY_MOVE, Clip, Offline, Recognized, Voice,
    news_topic, stock_query,
)
from knowledge import Knowledge
from music import MusicAgent
from memory import Memory, friend_name, introduction


class Wire:
    def __init__(self):
        self.events = []

    async def send_json(self, msg):
        self.events.append(msg)

    async def send_bytes(self, msg):
        self.events.append({"type": "audio", "turn": struct.unpack_from("<I", msg)[0], "pcm": msg[4:]})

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
                    self.clips[voice, lang, f"filler:{style}"] = (Clip("filler", b"\x12\x34"), Clip("filler2", b"\x12\x34"))

    def recognize(self, _):
        return Recognized(self.text, self.event)

    def voiceprint(self, _):
        return Voice(self.embedding, self.db, self.seconds)

    def consistency(self, _):
        return self.mixed

    def synth(self, _, voice, speed=1.02, lang="zh", rate=None):
        self.lang = lang
        self.last_speed = speed
        return b"\x10\x20" if voice == "male" else b"\x30\x40"


class Brain:
    search_url = "http://localhost:8888"
    accepted = True
    aborted = False

    def __init__(self):
        self.started = asyncio.Event()
        self.blocked = None

    offline = False

    async def classify(self, text, previous, *, cold=False, ongoing=False):
        self.cold, self.ongoing = cold, ongoing
        return self.accepted

    async def lookup(self, kind, text, lang):
        self.kind = kind
        if self.offline:
            raise Offline("ClientConnectorError")
        return [{"url": f"https://example.test/{kind}", "title": text, "snippet": "背景資料" + kind}]

    async def stream(self, messages, lang, results, *, style="polite", kind=None, today="", memory=None, previous="",
                     offline_preface=""):
        self.previous = previous
        self.recall = memory
        self.results = results
        self.style = style
        self.offline_preface = offline_preface
        self.streamed = True
        if offline_preface:
            yield offline_preface
        yield "I can help with that! " if lang == "en" else "好啊，我可以幫你。"
        self.started.set()
        if self.blocked:
            try:
                await self.blocked.wait()
            finally:
                self.aborted = True
        yield "What would you like to know?" if lang == "en" else "你想聊些什麼呢？"


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.s = Speech()
        self.wire = Wire()
        self.b = Brain()
        self._knowledge_dir = tempfile.TemporaryDirectory()
        self.knowledge = Knowledge(Path(self._knowledge_dir.name) / "store.sqlite")
        self.session = Conversation(
            self.wire, self.s, self.b, "female", vad=object(), knowledge=self.knowledge,
        )

    async def asyncTearDown(self):
        await self.session.close()
        self.knowledge.close()
        self._knowledge_dir.cleanup()
        self.s.asr_pool.shutdown(cancel_futures=True)
        self.s.tts_pool.shutdown(cancel_futures=True)
        self.s.speaker_pool.shutdown(cancel_futures=True)

    async def say(self, text):
        self.s.text = text
        self.session.epoch += 1
        await self.session.turn(np.zeros(512, dtype=np.float32))

    async def test_standby_wake_then_reject_background(self):
        await self.say("可以幫我一個忙嗎？")
        self.assertEqual(self.session.state, "standby")
        self.assertFalse(self.wire.of("user"))
        await self.say("嗨，小廣同學！")
        self.assertEqual(self.session.state, "speaking")
        self.assertTrue(self.wire.of("end_audio"))
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertEqual(self.session.state, "ready")
        self.b.accepted = False
        await self.say("王太太，門口有客人。")
        self.assertEqual(self.session.state, "standby")
        self.assertFalse(self.wire.of("user"))

    async def test_first_wake_accepts_a_clipped_name_once(self):
        await self.say("同學，你是誰")
        self.assertEqual(self.wire.of("user")[-1]["text"], "你是誰")
        self.assertTrue(self.session.woken_once)
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.session.active_until = 0
        await self.say("同學，再問一次")
        self.assertEqual(self.session.state, "standby")
        self.assertEqual(self.wire.of("user")[-1]["text"], "你是誰")

    async def test_end_call_wipes_the_saved_memory(self):
        self.session.memory.set("name", "小明")
        self.session.memory.save("我喜歡吃火鍋。", "記住了。")
        self.session.history = [{"role": "user", "content": "舊問題"}]
        self.session.woken_once = True
        await self.session.control({"type": "end"})
        self.assertEqual(self.session.history, [])
        self.assertFalse(self.session.woken_once)
        self.assertFalse(self.session.memory.get("name"))
        self.assertEqual(self.session.memory.recent(), [])
        self.assertTrue(self.wire.of("forgotten"))
        self.assertTrue(self.wire.of("clear"))

    async def test_push_to_talk_stops_playback_and_answers_without_wiping_memory(self):
        self.assertIn("您先說在提示音之後", PROMPTS["zh"]["ptt_stop"][0])
        self.assertEqual(PROMPTS["en"]["ptt_ack"][0], "Copy that.")
        self.assertEqual(len(prompt_tone(24000)), 24000 * 2 * 2)
        import conversation as conversation_mod
        original = conversation_mod.prompt_tone
        conversation_mod.prompt_tone = lambda rate: b"\x00\x02" * 80
        try:
            self.session.memory.set("name", "小明")
            self.session.history = [{"role": "user", "content": "舊問題"}]
            self.session.hold_floor = True
            self.session.woken_once = False
            self.session.speech.text = "今天星期幾"
            await self.session.control({"type": "ptt", "phase": "down"})
            if self.session.ptt_wait:
                await self.session.ptt_wait
            self.assertEqual(self.session.ptt, "record")
            self.assertFalse(self.session.hold_floor)
            self.assertEqual(self.session.memory.get("name"), "小明")
            self.assertEqual(self.session.history, [{"role": "user", "content": "舊問題"}])
            self.assertEqual([item["phase"] for item in self.wire.of("ptt")], ["hold", "tone", "record"])
            self.assertTrue(any(item["text"].startswith("ptt_stop") for item in self.wire.of("assistant")))
            self.assertIn(b"\x00\x02", b"".join(item["pcm"] for item in self.wire.of("audio")))
            pcm = np.zeros(INPUT_RATE, dtype="<i2").tobytes()
            await self.session.control({"type": "ptt", "phase": "chunk", "audio": base64.b64encode(pcm).decode()})
            await self.session.control({"type": "ptt", "phase": "up"})
        finally:
            conversation_mod.prompt_tone = original
        self.assertIsNone(self.session.ptt)
        self.assertTrue(self.session.woken_once)
        self.assertEqual(self.session.memory.get("name"), "小明")
        self.assertIn("舊問題", [item["content"] for item in self.session.history])
        self.assertEqual(self.wire.of("user")[-1]["text"], "今天星期幾")
        self.assertTrue(any(item["text"].startswith("ptt_ack") for item in self.wire.of("assistant")))
        self.assertIn("星期", self.wire.of("assistant")[-1]["text"])
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertEqual(self.wire.of("ptt")[-1]["phase"], "idle")

    async def test_fillers_start_on_and_the_switch_is_applied(self):
        self.assertTrue(self.session.use_fillers)
        await self.session.control({"type": "settings", "fillers": False})
        self.assertFalse(self.session.use_fillers)
        self.assertFalse(self.wire.of("applied")[-1]["fillers"])
        await self.session.control({"type": "settings", "fillers": True})
        self.assertTrue(self.session.use_fillers)
        self.assertTrue(self.wire.of("applied")[-1]["fillers"])

    async def test_voice_language_search_and_unique_turn_ids(self):
        await self.session.control({"type": "voice", "value": "male"})
        await self.say("小廣同學，用英文回答，幫我查一下最新新聞")
        self.assertEqual(self.session.language, "en")
        self.assertTrue(self.wire.of("sources"))
        self.assertIn(b"\x10\x20", [a["pcm"] for a in self.wire.of("audio")])
        self.assertNotIn("?", self.wire.of("assistant")[-1]["text"])
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.say("小廣同學，切換到中文")
        self.assertEqual(self.session.language, "zh")
        self.assertEqual([x["turn"] for x in self.wire.of("begin")], [1, 2])

    async def test_barge_in_aborts_model_and_audio(self):
        self.b.blocked = asyncio.Event()
        self.s.text = "小廣同學，你是誰"
        self.session.task = asyncio.create_task(self.session.turn(np.zeros(512, dtype=np.float32)))
        await asyncio.wait_for(self.b.started.wait(), 1)
        await self.session.interrupt()
        self.assertTrue(self.b.aborted)
        self.assertTrue(self.wire.of("clear"))
        self.assertFalse(self.wire.of("end_audio"))
        self.assertFalse(self.session.output_pending)
        self.assertFalse(self.session.history)

    async def test_filler_when_inference_is_slow(self):
        self.b.blocked = blocker = asyncio.Event()
        self.s.text = "小廣同學，你是誰"

        async def slow_stream(*_, **_options):
            await blocker.wait()
            yield "這是回答。"

        self.session.use_fillers = True
        with patch.object(self.b, "stream", slow_stream), patch("conversation.FILLER_SECONDS", .01):
            self.session.task = asyncio.create_task(self.session.turn(np.zeros(512, dtype=np.float32)))
            for _ in range(50):
                if self.wire.of("audio"):
                    break
                await asyncio.sleep(.01)
            self.assertEqual(self.wire.of("audio")[0]["pcm"], b"\x12\x34")
            blocker.set()
            await self.session.task
            self.assertEqual(self.wire.of("audio")[1]["pcm"], b"\x30\x40")

    async def test_attention_modes_style_timing_and_audio_tail(self):
        await self.say("可以幫我嗎？")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "wake")
        await self.session.control({"type": "settings", "mode": "semantic", "style": "happy", "speed": 1.15})
        await self.say("王先生，外面的包裹是你的。")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "other")
        await self.say("可以幫我嗎？")
        self.assertTrue(self.b.cold)
        self.assertEqual(self.b.style, "happy")
        self.assertAlmostEqual(self.s.last_speed, 1.15 * 1.1)
        self.assertEqual(self.wire.of("applied")[-1]["style"], "happy")
        audio = self.wire.of("audio")
        self.assertEqual(sum(len(x["pcm"]) for x in audio if not any(x["pcm"])), 12480)
        self.assertEqual(self.wire.of("end_audio")[-1]["turn"], self.session.epoch)
        metrics = self.wire.of("perf")[-1]["values"]
        self.assertTrue({"recording", "vad_silence", "asr", "attention", "llm", "tts", "answer"} <= metrics.keys())
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.b.accepted = False
        await self.session.control({"type": "settings", "mode": "direct"})
        await self.say("直接跟我說話。")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "addressed")
        await self.say("先旁聽。")
        await self.say("這一輪暫停。")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "paused")

    async def test_semantic_explicit_request_does_not_depend_on_router_guess(self):
        self.b.accepted = False
        await self.session.control({"type": "settings", "mode": "semantic"})
        await self.say("請問王先生，這個是您的嗎？")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "other")
        await self.say("請問5加3等於多少？")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "addressed")
        self.assertEqual(self.wire.of("user")[-1]["text"], "請問5加3等於多少？")

    async def test_stock_price_searches_web_not_news(self):
        self.assertTrue(STOCK.search("請查一下space X的股價"))
        self.assertIn("space X", stock_query("請查一下space X的股價"))
        self.assertIn("stock price", stock_query("請查一下space X的股價"))
        self.assertIn("台積電", stock_query("請查一下台積電的股價"))
        self.assertIn("加權", stock_query("請查一下今天的股市"))
        seen = []

        async def lookup(kind, text, lang):
            seen.append((kind, text))
            return [{"url": "https://example.test/quote", "title": text, "snippet": "SpaceX is not publicly traded."}]

        self.b.lookup = lookup
        await self.say("小廣同學，請查一下space X的股價")
        self.assertEqual(seen[0][0], "quote")
        self.assertIn("space X", seen[0][1])
        self.assertNotEqual(seen[0][0], "news")
        await self.say("小廣同學，幫我查台積電的新聞。")
        self.assertIn("news", [kind for kind, _ in seen[1:]])
        # Why a price moved is a news lookup, even after a quote question.
        self.assertTrue(WHY_MOVE.search("輝達為什麼跌？"))
        seen.clear()
        await self.say("小廣同學，輝達股價為什麼跌？")
        self.assertEqual(seen[0][0], "news")
        self.assertIn("輝達", seen[0][1])

    async def test_stock_uses_knowledge_when_web_has_no_price(self):
        self.knowledge.replace_category("quote", [{
            "title": "NVIDIA",
            "body": "NVIDIA的股價是100.00美元。",
            "place": "NVIDIA",
            "payload": {
                "name": "NVIDIA", "kind": "stock", "public": True,
                "price": 100, "currency": "USD", "aliases": ["NVIDIA", "輝達"],
            },
        }])
        self.b.offline = True
        self.b.streamed = False
        await self.say("小廣同學，請查一下 nvidia 的股價")
        spoken = self.wire.of("assistant")[-1]["text"]
        self.assertIn("知識庫", spoken)
        self.assertIn("100.00", spoken)
        self.assertFalse(self.b.streamed)

    async def test_news_offline_replies_with_funny_line_without_calling_the_model(self):
        self.b.offline = True
        self.b.streamed = False
        await self.say("小廣同學，今天有什麼新聞？")
        self.assertEqual(self.b.kind, "news")
        self.assertFalse(self.b.streamed)
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("offline"))
        self.assertTrue(self.wire.of("end_audio"))

    async def test_news_offline_uses_knowledge_base_with_version(self):
        self.knowledge.replace_category("news", [{
            "title": "科技快訊",
            "body": "台積電宣布先進製程進度更新。",
            "source": "https://example.test/tech",
        }], refreshed_at="2026-12-14T07:00:00")
        self.b.offline = True
        self.b.streamed = False

        async def stream(messages, lang, results, *, style="polite", kind=None, today="", memory=None,
                         previous="", offline_preface=""):
            self.b.streamed = True
            self.b.offline_preface = offline_preface
            self.b.results = results
            yield offline_preface
            yield "根據快取，台積電有製程更新。"

        with patch.object(self.b, "stream", stream):
            await self.say("小廣同學，今天有什麼新聞？")
        text = self.wire.of("assistant")[-1]["text"]
        self.assertIn("沒有網路", text)
        self.assertIn("知識是到", text)
        self.assertTrue(self.b.streamed)
        self.assertTrue(self.b.offline_preface.startswith("因為現在沒有網路"))

    async def test_knowledge_version_question(self):
        self.knowledge.replace_category("news", [{
            "title": "快訊",
            "body": "測試。",
        }], refreshed_at="2026-12-14T15:26:00")
        await self.say("小廣同學，你的知識庫版本是什麼？")
        text = self.wire.of("assistant")[-1]["text"]
        self.assertIn("15點26分", text)
        self.assertIn("知識庫", text)

    async def test_weather_offline_uses_cached_temperature(self):
        self.knowledge.replace_category("weather", [{
            "title": "台北天氣",
            "body": "台北現在 22 度，多雲，沒有下雨。",
            "place": "台北",
            "source": "https://open-meteo.com/",
            "payload": {"place": "台北", "temperature": 22, "precipitation": 0, "code": 2},
        }], refreshed_at="2026-12-14T07:00:00")
        self.b.offline = True

        async def weather(place, lang, when="current"):
            raise Offline("ClientConnectorError")

        self.b.weather = weather
        await self.say("小廣同學，台北現在天氣如何？")
        text = self.wire.of("assistant")[-1]["text"]
        self.assertIn("沒有網路", text)
        self.assertIn("22", text)
        self.assertIn("知識是到", text)

    async def test_same_voice_continues_conversation_and_other_voice_does_not(self):
        self.b.accepted = False
        mine, other = np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]
        self.s.embedding, self.s.seconds = mine, 2.
        await self.say("小廣同學，介紹一下你自己")
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertIsNotNone(self.session.profile.vector)
        await self.say("那我們聊聊天氣吧")
        self.assertEqual(self.wire.of("attention")[-1]["why"], "voice")
        self.assertEqual(self.wire.of("user")[-1]["text"], "那我們聊聊天氣吧")
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.s.embedding = other
        await self.say("你今天晚餐想吃什麼")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "other")
        self.assertEqual(self.wire.of("user")[-1]["text"], "那我們聊聊天氣吧")

    async def test_noise_or_crowd_gets_unclear_reply_but_standby_stays_silent(self):
        await self.say("")
        self.assertFalse(self.wire.of("audio"))
        await self.say("小廣同學")
        await self.session.control({"type": "played", "turn": self.session.epoch})
        before = len(self.wire.of("audio"))
        self.s.text, self.s.event, self.s.seconds = "啦啦", "BGM", 3.
        await self.say("啦啦")
        self.assertEqual(self.wire.of("attention")[-1]["reason"], "unclear")
        self.assertGreater(len(self.wire.of("audio")), before)
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("unclear"))
        count = len(self.wire.of("assistant"))
        await self.say("啦啦")
        self.assertEqual(len(self.wire.of("assistant")), count)
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.session.control({"type": "settings", "mode": "semantic"})
        self.session.last_unclear = 0.
        self.s.event, self.s.embedding, self.s.mixed = "Speech", np.eye(8, dtype=np.float32)[3], .1
        self.session.profile.vector = np.eye(8, dtype=np.float32)[0] * .917 + np.eye(8, dtype=np.float32)[3] * .4
        self.session.profile.vector /= np.linalg.norm(self.session.profile.vector)
        self.session.profile.db = -20.
        self.s.seconds = 3.
        await self.say("這個那個大家都在講話")
        self.assertEqual(self.wire.of("attention")[-1]["why"], "crowd")

    async def test_openers_never_repeat_back_to_back(self):
        picks = [self.session.pick("female", "zh", "filler:happy").text for _ in range(20)]
        self.assertTrue(all(a != b for a, b in zip(picks, picks[1:])))

    async def test_cantonese_pause_and_resume(self):
        await self.say("小廣同學，請用廣東話回答。")
        self.assertEqual(self.session.language, "yue")
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))
        await self.say("小廣同學，講個笑話。")
        self.assertEqual(self.s.lang, "yue")
        for pause in ["妳休息一下，我們跟別人聊天。", "先等一下，我不要回話。", "先不用回答", "先旁聽"]:
            before = len(self.wire.of("audio"))
            await self.say(pause)
            self.assertTrue(self.session.sleeping, pause)
            await self.session.control({"type": "settings", "mode": "direct"})
            await self.say("我叫別人")
            self.assertEqual(len(self.wire.of("audio")), before)
            self.assertFalse(self.session.memory.get("name"))
            await self.say("小廣同學")
            self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("resume"))
            self.assertFalse(self.session.sleeping)
        await self.say("小廣同學，我叫小明。")
        self.b.streamed = False
        await self.say("小廣同學，唔好講廣東話，用中文回答。")
        self.assertEqual(self.session.language, "zh")
        self.assertEqual(self.session.memory.get("name"), "小明")
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))
        self.assertFalse(getattr(self.b, "streamed", False))
        self.assertEqual(introduction("叫我用中文"), "")
        self.assertEqual(requested_language("講返中文"), "zh")
        self.assertTrue(switch_only("講返中文"))
        self.assertEqual(requested_language("用廣東話回答"), "yue")
        self.assertEqual(requested_language("你會說台語嗎"), "nan")
        self.assertEqual(requested_language("你會講閩南語嗎"), "nan")
        self.assertEqual(requested_language("用台語回答"), "nan")
        self.assertEqual(requested_language("請用臺語"), "nan")
        self.assertTrue(switch_only("你會說台語嗎"))
        self.assertTrue(switch_only("請用閩南語"))
        self.assertEqual(requested_language("換成國語"), "zh")
        self.assertEqual(requested_language("用中文回答"), "zh")
        self.assertEqual(requested_language("用英文回答"), "en")
        self.assertEqual(requested_language("please reply in english"), "en")
        self.assertTrue(is_affirmation("Yes."))
        self.assertTrue(is_affirmation("Yeah, yes."))
        self.assertTrue(is_affirmation("對的"))
        self.assertFalse(is_affirmation("今天天氣如何"))
        self.assertTrue(agrees_to_play("ok"))
        self.assertTrue(agrees_to_play("嗯，ok"))
        self.assertTrue(agrees_to_play("歐克"))
        self.assertTrue(agrees_to_play("請播"))
        self.assertTrue(agrees_to_play("好，請播"))
        self.assertTrue(agrees_to_play("請播這首"))
        self.assertTrue(agrees_to_play("請播音樂"))
        self.assertFalse(agrees_to_play("播放七里香"))
        self.assertFalse(agrees_to_play("播 blackpink"))
        self.assertEqual(
            confirmed_weather_place("Did you mean to ask about the weather in Taipei?"),
            "Taipei",
        )
        self.assertTrue(switch_only("please reply in english"))
        self.assertFalse(switch_only("please reply in english, what is two plus two"))
        self.assertTrue(switch_only("請切換到英文"))
        self.assertTrue(switch_only("switch to english"))
        self.assertEqual(switch_question("請切換到英文"), "")
        self.assertEqual(switch_question("用英文再說一次剛才的問題"), "")
        self.assertIn("二加二", switch_question("用英文回答，二加二是多少"))
        self.assertTrue(mostly_cjk("今天天氣很好。"))
        self.assertFalse(mostly_cjk("The weather is nice today."))
        self.assertEqual(requested_language("不要講台語，用廣東話"), "yue")
        self.assertEqual(requested_language("不要講台語"), "zh")
        self.assertIsNone(requested_language("今天的台語新聞"))
        # Language-switch commands are understood in every reply mode, in any language.
        for phrase, lang in (("改成中文", "zh"), ("切中文", "zh"), ("中文", "zh"),
                             ("換做中文", "zh"), ("講返中文", "zh"), ("用中文講", "zh"),
                             ("Please change to traditional Chinese", "zh"),
                             ("change to Chinese", "zh"), ("改做台語", "nan"),
                             ("切做廣東話", "yue"), ("英文", "en"), ("改成英文", "en")):
            self.assertEqual(requested_language(phrase), lang, phrase)
            self.assertTrue(switch_only(phrase), phrase)

    async def test_chinese_switch_command_while_in_english_mode(self):
        await self.say("小廣同學，用英文回答。")
        self.assertEqual(self.session.language, "en")
        await self.say("小廣同學，改成中文")
        self.assertEqual(self.session.language, "zh")
        await self.say("小廣同學，切台語")
        self.assertEqual(self.session.language, "nan")
        await self.say("小廣同學，講返中文")
        self.assertEqual(self.session.language, "zh")

    async def test_same_sentence_delivered_twice_answered_once(self):
        await self.say("小廣同學，今天有什麼新聞？")
        users = len(self.wire.of("user"))
        assistants = len(self.wire.of("assistant"))
        await self.say("小廣同學，今天有什麼新聞？")
        self.assertEqual(len(self.wire.of("user")), users)
        self.assertEqual(len(self.wire.of("assistant")), assistants)

    async def test_yes_answers_confirmed_taipei_weather(self):
        self.session.mode = "direct"
        self.session.language = "en"
        self.session.last_assistant = "Did you mean to ask about the weather in Taipei?"
        self.b.asked = []

        async def weather(place, lang, when="current"):
            self.b.asked.append(place)
            return {"place": place, "temperature": 21, "precipitation": 0, "code": 1}

        self.b.weather = weather
        self.b.streamed = False
        for answer in ("Yes.", "Yeah, yes.", "對的"):
            self.b.asked.clear()
            self.b.streamed = False
            self.session.last_assistant = "Did you mean to ask about the weather in Taipei?"
            await self.say(answer)
            self.assertEqual(self.b.asked, ["Taipei"])
            self.assertFalse(self.b.streamed)
            spoken = self.wire.of("assistant")[-1]["text"]
            self.assertNotIn("Did you mean", spoken)
            self.assertIn("21", spoken)

    async def test_taiwanese_switches_and_returns(self):
        self.assertEqual(self.session.voice, "female")
        await self.say("小廣同學，你會說台語嗎？")
        self.assertEqual(self.session.language, "nan")
        self.assertEqual(self.session.voice, "male")
        self.assertTrue(any(event["language"] == "nan" for event in self.wire.of("begin")))
        self.assertTrue(any(event.get("value") == "male" for event in self.wire.of("voice")))
        self.assertTrue(any("男聲" in event.get("text", "") for event in self.wire.of("notice")))
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))
        await self.say("小廣同學，用中文回答。")
        self.assertEqual(self.session.language, "zh")
        self.assertEqual(self.session.voice, "female")  # preferred voice restored after single-speaker nan
        await self.say("小廣同學，用英文回答。")
        self.assertEqual(self.session.language, "en")
        await self.say("小廣同學，用廣東話回答。")
        self.assertEqual(self.session.language, "yue")
        self.assertEqual(self.session.voice, "male")
        await self.say("小廣同學，請用閩南語。")
        self.assertEqual(self.session.language, "nan")
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))


    async def test_taiwanese_cantonese_followup_stays_in_language(self):
        # Bare language name after wake word switches; switch-only must not re-answer.
        self.assertEqual(requested_language("小廣同學，台語"), "nan")
        self.assertEqual(requested_language("小廣同學，廣東話"), "yue")
        self.assertTrue(switch_only("小廣同學，切台語"))
        self.assertEqual(switch_question("小廣同學，切廣東話"), "")
        self.assertTrue(looks_like_mandarin("好的，我可以幫你查天氣。", "yue"))
        self.assertFalse(looks_like_mandarin("好呀，我而家幫你查天氣。", "yue"))
        self.assertTrue(looks_like_mandarin("現在是下午兩點。", "nan"))
        self.assertIn("而家係", clock_reply("yue"))
        self.assertIn("這馬是", clock_reply("nan"))
        self.assertIn("今日係", calendar_reply("今天星期幾？", "yue"))
        self.assertIn("今仔日是", calendar_reply("今天星期幾？", "nan"))

        replies = {
            "yue": "好呀，我而家幫你查天氣，今日唔會落雨。",
            "nan": "好，我這馬共你查天氣，今仔日袂落雨。",
        }
        for lang, phrase, expected in (
            ("nan", "小廣同學，切台語", replies["nan"]),
            ("yue", "小廣同學，切廣東話", replies["yue"]),
        ):
            calls = []

            async def stream(messages, stream_lang, results, **opts):
                calls.append((messages[-1]["content"], stream_lang))
                # First attempt slips into Mandarin; retry must be in dialect.
                yield "好的，我可以幫你查天氣。" if len(calls) == 1 else expected

            with patch.object(self.b, "stream", stream):
                self.b.streamed = False
                await self.say(phrase)
                self.assertEqual(self.session.language, lang)
                self.assertFalse(calls)  # switch-only: no re-answer
                await self.say("小廣同學，今天天氣如何？")
            self.assertEqual(self.session.language, lang)
            self.assertEqual([call[1] for call in calls], [lang, lang])
            self.assertEqual(self.s.lang, lang)
            spoken = self.wire.of("assistant")[-1]["text"]
            self.assertIn(expected, spoken)
            self.assertNotIn("我可以幫你", spoken)

    async def test_taiwanese_rejects_female_while_locked(self):
        await self.say("小廣同學，用台語回答。")
        self.assertEqual(self.session.voice, "male")
        await self.session.control({"type": "voice", "value": "female"})
        self.assertEqual(self.session.voice, "male")  # nan TTS is single-speaker
        self.assertEqual(self.session.preferred_voice, "female")
        self.assertTrue(any("男聲" in event.get("text", "") for event in self.wire.of("notice")))
        await self.say("小廣同學，用中文回答。")
        self.assertEqual(self.session.voice, "female")  # preference restored, not lost

    async def test_taiwanese_switch_variants_and_repeat_not_swallowed(self):
        for phrase in ("切換成台語", "我要聽台語", "台語模式", "切台魚", "小廣同學，台語"):
            self.assertEqual(requested_language(phrase), "nan", phrase)
            self.assertTrue(switch_only(phrase), phrase)
        await self.say("小廣同學，切台語")
        self.assertEqual(self.session.language, "nan")
        users = len(self.wire.of("user"))
        await self.say("小廣同學，切台語")  # repeat within dedupe window still acks
        self.assertEqual(self.session.language, "nan")
        self.assertEqual(len(self.wire.of("user")), users + 1)

    def test_stt_homophone_correction_is_context_safe(self):
        # 2026-12-16 voice test mishearings, fixed only in the right context.
        for heard, fixed in (
            ("微達的股價是多少", "輝達的股價是多少"),
            ("微達為什麼跌", "輝達為什麼跌"),
            ("查一下微達的股票", "查一下輝達的股票"),
            ("space act股價多少", "SpaceX股價多少"),
            ("spaceact的股價是多少", "SpaceX的股價是多少"),
            ("Space Act 股票為什麼跌", "SpaceX 股票為什麼跌"),
            ("查一下 SPACE-ACT 的報價", "查一下 SpaceX 的報價"),
            ("space_act ticker", "SpaceX ticker"),
            ("what is the space act stock price", "what is the SpaceX stock price"),
            ("竊臺宇", "切台語"), ("竊台語", "切台語"), ("切臺宇", "切台語"),
            ("竊臺語", "切台語"), ("切台宇", "切台語"), ("幫我竊臺宇", "幫我切台語"),
            ("蓋成中文", "改成中文"), ("請蓋成中文。", "請改成中文。"),
            ("蓋成中文，今天天氣如何", "改成中文，今天天氣如何"),
            ("蓋成英文", "改成英文"), ("蓋成台語", "改成台語"),
        ):
            self.assertEqual(correct_homophones(heard), fixed, heard)
        self.assertEqual(requested_language(correct_homophones("竊臺宇")), "nan")
        self.assertTrue(switch_only(correct_homophones("竊台語")))
        self.assertEqual(requested_language(correct_homophones("蓋成中文")), "zh")
        self.assertTrue(switch_only(correct_homophones("蓋成中文")))
        # Corrected SpaceX (SPCX) feeds the quote query, not the mishearing.
        query = stock_query(correct_homophones("space act股價多少"))
        self.assertIn("SpaceX", query)
        self.assertNotIn("space act", query.lower())
        # Ordinary sentences keep their words: no stock talk, no switch command.
        for plain in (
            "微達今天來我家吃飯",
            "微達到機場了，幫我看股價",
            "space act 是什麼意思",
            "我昨天看了一部叫 spaceact 的電影",
            "space action 的股價是多少",
            "workspace act 的股價是多少",
            "竊台語課本被偷了",
            "這棟房子蓋成中文學校",
            "蓋成中文招牌很漂亮",
            "他把招牌蓋成中文",
            "蓋成中文吧台很漂亮",
        ):
            self.assertEqual(correct_homophones(plain), plain, plain)
            self.assertIsNone(requested_language(correct_homophones(plain)), plain)

    async def test_misheard_switch_and_stock_utterances_end_to_end(self):
        await self.say("小廣同學，竊臺宇")
        self.assertEqual(self.session.language, "nan")
        self.assertEqual(self.wire.of("user")[-1]["text"], "切台語")
        await self.say("小廣同學，蓋成中文")
        self.assertEqual(self.session.language, "zh")
        self.assertEqual(self.wire.of("user")[-1]["text"], "改成中文")
        seen = []

        async def lookup(kind, text, lang):
            seen.append((kind, text))
            return [{"url": "https://example.test/news", "title": text, "snippet": "背景資料"}]

        self.b.lookup = lookup
        await self.say("小廣同學，微達股價為什麼跌？")
        self.assertEqual(seen[0][0], "news")
        self.assertIn("輝達", seen[0][1])
        self.assertNotIn("微達", seen[0][1])
        await self.say("小廣同學，space act股價多少？")
        # A background "extra" lookup from the news turn may interleave.
        quote = next(item for item in seen[1:] if item[0] == "quote")
        self.assertIn("SpaceX", quote[1])
        self.assertNotIn("space act", quote[1].lower())
        self.assertEqual(self.wire.of("user")[-1]["text"], "SpaceX股價多少？")
        # A real 蓋成 sentence is answered as-is, not treated as a switch.
        self.b.streamed = False
        await self.say("小廣同學，這棟大樓蓋成中文學校了")
        self.assertEqual(self.session.language, "zh")
        self.assertEqual(self.wire.of("user")[-1]["text"], "這棟大樓蓋成中文學校了")
        self.assertTrue(self.b.streamed)
        self.assertFalse(self.wire.of("assistant")[-1]["text"].startswith("switch"))

    async def test_male_female_voice_switch_changes_tts(self):
        await self.session.control({"type": "settings", "voice": "male"})
        self.assertEqual((self.session.voice, self.session.preferred_voice), ("male", "male"))
        await self.say("小廣同學，你是誰？")
        self.assertIn(b"\x10\x20", [a["pcm"] for a in self.wire.of("audio")])
        await self.session.control({"type": "voice", "value": "female"})
        self.assertEqual((self.session.voice, self.session.preferred_voice), ("female", "female"))
        self.assertEqual(self.wire.of("voice")[-1]["value"], "female")
        await self.say("小廣同學，你叫什麼名字？")
        self.assertIn(b"\x30\x40", [a["pcm"] for a in self.wire.of("audio")])

    async def test_profile_retrieval_and_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            self.session.memory.close()
            self.session.memory = mem = Memory(Path(folder), "a"*64)
            await self.say("小廣同學，我叫小明。")
            self.assertEqual(mem.get("name"), "小明")
            await self.session.control({"type": "played", "turn": self.session.epoch})
            mem.save("我喜歡吃火鍋。", "記住了。")
            for _ in range(5):
                mem.save("旅行", "台南")
            await self.say("小廣同學，先休息一下。")
            await self.session.close()
            other = Memory(Path(folder), "b"*64)
            self.assertFalse(other.get("name"))
            other.close()
            self.session = Conversation(self.wire, self.s, self.b, "female", vad=object(),
                                        memory=Memory(Path(folder), "a"*64))
            self.assertTrue(self.session.sleeping)
            await self.say("小廣同學，我是誰？")
            self.assertIn("小明", self.wire.of("assistant")[-1]["text"])
            await self.say("小廣同學，火鍋呢？")
            self.assertTrue(any("火鍋" in x["user"] for x in self.b.recall["turns"]))
            await self.say("小廣同學，清除所有記憶。")
            await self.session.control({"type": "played", "turn": self.session.epoch})
            self.assertEqual(self.session.memory.recent(), [])
            self.assertFalse(self.session.memory.get("name"))
        self.assertEqual(introduction("我叫什麼名字？"), "")
        self.assertEqual(introduction("我是誰"), "")
        self.assertEqual(introduction("我叫 Will。"), "Will")
        self.assertEqual(friend_name("我朋友叫小華"), "小華")
        self.assertEqual(introduction("我朋友叫小華"), "")

    async def test_names_are_not_repeated_on_the_next_question(self):
        await self.say("小廣同學，我朋友叫小華。")
        self.assertEqual(self.session.memory.friends(), ["小華"])
        self.assertIn("小華", self.wire.of("assistant")[-1]["text"])
        self.assertFalse(getattr(self.b, "streamed", False))
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.session.memory.save("我朋友叫小華。", "好的，你的朋友的名字是小華。")
        await self.say("小廣同學，今天天氣如何？")
        self.assertTrue(self.b.streamed)
        self.assertFalse(any("朋友" in turn["user"] or "朋友" in turn["reply"] for turn in self.b.recall["turns"]))
        self.assertNotIn("朋友", self.wire.of("assistant")[-1]["text"])
        self.b.streamed = False
        await self.say("小廣同學，我叫小明，請記住。")
        self.assertEqual(self.session.memory.get("name"), "小明")
        self.assertFalse(self.b.streamed)

    async def test_more_news_only_after_another_addressed_turn(self):
        await self.say("小廣同學，今天有什麼新聞？")
        await self.session.research
        self.assertTrue(self.session.extra)
        self.assertNotIn("update", self.wire.of("assistant")[-1]["text"])
        await self.say("小廣同學，講笑話。")
        self.assertNotIn("update", self.wire.of("assistant")[-1]["text"])
        self.assertNotIn("新聞", self.wire.of("assistant")[-1]["text"])
        await self.say("繼續。")
        self.assertIn("extra", self.b.results[0]["url"])
        self.assertFalse(self.session.extra)

    async def test_prepared_news_uses_no_second_inference_on_request(self):
        async def summarize(messages, lang, results, **opts):
            yield "補充報導已經整理好。" if "extra" in results[0]["url"] else "先說第一件事。"
        with patch.object(self.b, "stream", summarize):
            await self.say("小廣同學，幫我查台積電的新聞。")
            await self.session.research
        self.assertEqual(self.session.digest[1], "補充報導已經整理好。")
        self.b.streamed = False
        await self.say("小廣同學，剛才的新聞還有後續嗎？")
        self.assertFalse(self.b.streamed)
        self.assertEqual(self.wire.of("assistant")[-1]["text"], "補充報導已經整理好。")

    async def test_trip_and_recap(self):
        await self.say("小廣同學，有什麼熱門旅遊景點？")
        self.assertRegex(self.wire.of("assistant")[-1]["text"], "[台臺]南")
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.say("小廣同學，我們剛才聊了什麼？")
        self.assertIn("旅遊", self.wire.of("assistant")[-1]["text"])

    async def test_only_one_bridge_per_long_wait(self):
        async def slow(*args, **opts):
            await asyncio.sleep(.9)
            yield "回答完了。"
        self.session.use_fillers = True
        with patch.object(self.b, "stream", slow), patch("conversation.FILLER_SECONDS", .01):
            await self.say("小廣同學，幫個忙。")
        self.assertEqual([a["pcm"] for a in self.wire.of("audio")][:2],
                         [b"\x12\x34", b"\x30\x40"])

    def test_attention_decisions_and_assets(self):
        base = dict(mode="semantic", active=True, gap=0., named=False, noisy=False, garbled=False, seconds=2.)
        self.assertEqual(attention.decide(sim=.6, **base)[0], "addressed")
        self.assertEqual(attention.decide(sim=.5, **base)[0], "addressed")
        self.assertEqual(attention.decide(sim=.5, **{**base, "gap": 15.})[0], "classify")
        self.assertEqual(attention.decide(sim=.2, **base)[0], "other")
        self.assertEqual(attention.decide(sim=.2, **{**base, "garbled": True})[0], "unclear")
        self.assertEqual(attention.decide(sim=None, **{**base, "active": False, "noisy": True})[0], "other")
        self.assertEqual(attention.decide(sim=.4, mixed=True, **{**base, "seconds": 3.})[0], "unclear")
        self.assertEqual(attention.decide(sim=None, **base)[0], "classify")
        self.assertEqual(attention.decide(sim=.9, **{**base, "named": True})[0], "other")
        for lang in ("zh", "en"):
            self.assertEqual(len(FILLERS[lang]), 12)
            for tag in "phas":
                self.assertGreaterEqual(sum(tag in t for _, t in FILLERS[lang]), 4)
        zh_lines = [text for text, _ in FILLERS["zh"]]
        self.assertTrue(any("我想一下" in text for text in zh_lines))
        self.assertTrue(any("等我一下" in text for text in zh_lines))
        self.assertTrue(any("知道了" in text for text in zh_lines))
        self.assertTrue(any("OK" in text for text in zh_lines))
        self.assertTrue(all(len(text) >= 8 for text in zh_lines))
        self.assertTrue(any("yes, let me think" in text.lower() for text, _ in FILLERS["en"]))
        for lang in ("zh", "en"):
            self.assertEqual(len(PROMPTS[lang]["offline"]), 10)
        self.assertEqual(news_topic("幫我查一下台積電的最新新聞"), "台積電")
        self.assertEqual(news_topic("今天有什麼新聞？"), "")
        self.assertEqual(news_topic("tell me the latest news about Nvidia"), "Nvidia")

    def test_wake_prefix_and_phrase_splitting(self):
        self.assertEqual(addressed_text("Hey, Xiao Guang! What's up?"), (True, "What's up?"))
        self.assertEqual(addressed_text("小廣同學，幫我查一下台北天氣。"), (True, "幫我查一下台北天氣。"))
        self.assertEqual(addressed_text("小光同學，幫我查一下台北天氣。"), (True, "幫我查一下台北天氣。"))
        self.assertEqual(addressed_text("小安，幫我查一下台北天氣。"), (False, "小安，幫我查一下台北天氣。"))
        self.assertEqual(addressed_text("他說小廣同學，你覺得呢"), (False, "他說小廣同學，你覺得呢"))
        self.assertEqual(addressed_text("嗯，小廣同學，你好"), (True, "你好"))
        self.assertEqual(addressed_text("同學，今天天氣", first=True), (True, "今天天氣"))
        self.assertEqual(addressed_text("同學，今天天氣"), (False, "同學，今天天氣"))
        self.assertEqual(addressed_text("嗯同學，你好", first=True), (True, "你好"))
        # Talking to family nearby is an aside, not addressed to 小廣同學.
        self.assertTrue(NAMED_CHATTER.match("媽，我等一下就下去吃飯。"))
        self.assertTrue(NAMED_CHATTER.match("爸，你先吃。"))
        self.assertTrue(NAMED_CHATTER.match("媽我等一下就下去吃飯。"))
        self.assertTrue(NAMED_CHATTER.match("Mom, I will eat later."))
        self.assertFalse(NAMED_CHATTER.match("媽祖廟在哪裡？"))
        self.assertFalse(NAMED_CHATTER.match("小廣同學，今天台北天氣如何？"))
        self.assertEqual(split_phrase("你好啊。剩餘"), ("", "你好啊。剩餘"))
        self.assertEqual(split_phrase("今天很開心。接下來"), ("今天很開心。", "接下來"))
        self.assertTrue(wants_stop("請停止"))
        self.assertTrue(wants_stop("不要講了"))
        self.assertFalse(wants_stop("今天有什麼新聞"))
        self.assertTrue(wants_media_stop("請停止"))
        self.assertTrue(wants_media_stop("please stop"))
        self.assertTrue(wants_media_stop("please turn off the music"))
        self.assertTrue(wants_media_stop("請關掉音樂"))
        self.assertTrue(wants_media_stop("請關掉"))
        self.assertTrue(wants_media_stop("嗯請停止"))
        self.assertFalse(wants_media_stop("不要講了"))
        self.assertFalse(wants_media_stop("不要停止"))
        self.assertEqual(polish("我知道了哦", "zh"), "我知道了。")
        self.assertEqual(polish("好的喔～", "zh"), "好的。")
        self.assertEqual(polish("Hello.", "en"), "Hello.")
        self.assertEqual(polish("如下：", "zh"), "如下：")
        self.assertEqual(polish("羊圈破了，", "zh"), "羊圈破了，")
        self.assertEqual(polish(r"答案是 \[x = \frac{1}{2}\]", "zh"), "答案是 x = 2分之1。")
        self.assertEqual(polish("約 5 m", "zh"), "約 5公尺。")
        self.assertEqual(polish("2g 與 a", "zh"), "2g 與 a。")  # algebra letter g must stay
        from conversation import strip_latex, is_noise_input, clock_reply
        self.assertNotIn("\\frac", strip_latex(r"代入得 \[x = \frac{8}{2}\]"))
        self.assertTrue(is_noise_input("asdfghjkl"))
        self.assertTrue(is_noise_input("嗯…呃…那個…"))
        self.assertTrue(is_noise_input("。。。？？？"))
        self.assertFalse(is_noise_input("台北現在幾度"))
        self.assertFalse(is_noise_input("kpop"))
        self.assertFalse(is_noise_input("K popop"))
        self.assertFalse(is_noise_input("yeah"))
        self.assertRegex(clock_reply("zh"), r"點")
        self.assertTrue(DATE_ASK.search("你今天星期幾？"))
        self.assertTrue(DATE_ASK.search("那你知道今天是幾月幾號嗎？"))
        self.assertRegex(calendar_reply("今天是星期幾？", "zh"), r"星期")
        self.assertRegex(calendar_reply("今天是幾月幾號？", "zh"), r"\d+月\d+號")
        from datetime import datetime
        from zoneinfo import ZoneInfo
        fixed = datetime(2026, 12, 16, 12, tzinfo=ZoneInfo("Asia/Taipei"))
        with patch("conversation._taipei_now", return_value=fixed):
            self.assertEqual(calendar_reply("今天星期幾", "zh"), "今天是星期三。")
            self.assertEqual(calendar_reply("明天是星期幾", "zh"), "明天是星期四。")
            self.assertEqual(calendar_reply("後天星期幾", "zh"), "後天是星期五。")
            self.assertEqual(calendar_reply("大後天星期幾", "zh"), "大後天是星期六。")
            self.assertEqual(calendar_reply("明天幾號", "zh"), "明天是12月17號。")
            self.assertEqual(calendar_reply("後天幾月幾號", "zh"), "後天是12月18號。")
            self.assertEqual(calendar_reply("what day is tomorrow", "en"), "Tomorrow is Thursday.")
        self.assertEqual(
            strip_language_request("那你再講回中文，然後請問今天是星期幾？"),
            "今天是星期幾",
        )
        self.assertFalse(switch_only("那你再講回中文，然後請問今天是星期幾？"))
        self.assertEqual(requested_language("那你再講回中文，然後請問今天是星期幾？"), "zh")

    async def test_halt_still_answers_the_weekday_without_another_wake(self):
        await self.say("小廣同學")
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.session.control({"type": "halt"})
        self.assertEqual(self.session.state, "ready")
        self.b.accepted = False
        from datetime import datetime
        from zoneinfo import ZoneInfo
        fixed = datetime(2026, 12, 16, 12, tzinfo=ZoneInfo("Asia/Taipei"))
        with patch("conversation._taipei_now", return_value=fixed):
            await self.say("今天星期幾")
        self.assertNotEqual(self.session.state, "standby")
        self.assertIn("星期三", self.wire.of("assistant")[-1]["text"])
        self.assertNotIn("今天是星期四", self.wire.of("assistant")[-1]["text"])

    async def test_switch_then_weekday_answers_remainder(self):
        with patch("conversation.calendar_reply", return_value="今天是星期一。"):
            await self.say("小廣同學，那你再講回中文，然後請問今天是星期幾？")
        texts = [event["text"] for event in self.wire.of("assistant")]
        self.assertTrue(any(t.startswith("switch") for t in texts))
        self.assertIn("今天是星期一。", texts)

    async def test_language_switch_does_not_repeat_previous_answer(self):
        self.session.mode = "direct"
        self.session.latest_question = "台北現在天氣如何？"
        self.session.last_assistant = "台北現在21度。"
        self.b.streamed = False
        await self.say("請切換到英文")
        self.assertEqual(self.session.language, "en")
        self.assertFalse(self.b.streamed)
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))
        await self.say("用英文再說一次剛才的問題")
        self.assertFalse(self.b.streamed)
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("switch"))
        await self.say("用英文回答，二加二是多少")
        self.assertTrue(self.b.streamed)
        self.assertEqual(self.b.previous, "")
        self.assertEqual(self.b.recall.get("turns"), [])

    async def test_date_ask_not_weather_followup(self):
        self.b.weather_calls = []

        async def weather(place, lang, when="current"):
            self.b.weather_calls.append(place)
            return {"place": place, "temperature": 18, "precipitation": 0.2, "code": 51}

        self.b.weather = weather
        await self.say("小廣同學，幫我查一下台北的天氣。")
        self.assertEqual(self.b.weather_calls, ["台北"])
        before = len(self.b.weather_calls)
        await self.say("小廣同學，那你知道今天是幾月幾號嗎？")
        self.assertEqual(len(self.b.weather_calls), before)
        self.assertRegex(self.wire.of("assistant")[-1]["text"], r"\d+月\d+號")

    async def test_news_and_jokes_keep_going_until_stop(self):
        await self.say("小廣同學，講個笑話。")
        self.assertTrue(self.session.hold_floor)
        self.session.output_pending = True
        job = asyncio.create_task(asyncio.sleep(30))
        self.session.task = job
        self.s.text = "今天天氣如何"
        await self.session.consider_stop(np.zeros(512, dtype=np.float32))
        self.assertFalse(job.done())
        self.assertFalse(self.wire.of("clear"))
        self.s.text = "請停止"
        await self.session.consider_stop(np.zeros(512, dtype=np.float32))
        self.assertTrue(job.done())
        self.assertTrue(self.wire.of("clear"))
        self.assertTrue(any(item["text"].startswith("stop") for item in self.wire.of("assistant")))
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertFalse(self.session.hold_floor)

    async def test_please_stop_after_the_listen_button_cuts_music(self):
        self.session.hold_floor = True
        self.session.listen_stop = True
        self.s.text = "請停止"
        await self.session.consider_stop(np.zeros(INPUT_RATE, dtype=np.float32))
        self.assertFalse(self.session.hold_floor)
        self.assertTrue(self.wire.of("clear"))
        self.assertTrue(any(item["text"].startswith("stop") for item in self.wire.of("assistant")))
        self.session.hold_floor = True
        self.s.text = "不要講了"
        await self.session.consider_stop(np.zeros(INPUT_RATE, dtype=np.float32))
        self.assertTrue(self.session.hold_floor)
        for phrase in ("請關掉", "請關掉音樂", "please turn off the music"):
            self.session.hold_floor = True
            self.s.text = phrase
            await self.session.consider_stop(np.zeros(INPUT_RATE, dtype=np.float32))
            self.assertFalse(self.session.hold_floor, phrase)

    async def test_a_coffee_request_answers_from_the_script(self):
        self.b.streamed = False
        await self.say("小廣同學，請幫我拿一杯咖啡")
        spoken = self.wire.of("assistant")[-1]["text"]
        self.assertIn("2027", spoken)
        self.assertIn("咖啡", spoken)
        self.assertFalse(self.b.streamed)
        sources = [item for event in self.wire.of("sources") for item in event.get("items") or []]
        self.assertTrue(any(item["url"] == "knowledge://script" for item in sources))

    async def test_sample_rate_can_be_16_or_24(self):
        self.assertEqual(self.session.output_rate, 24000)
        await self.session.control({"type": "settings", "rate": 16000})
        self.assertEqual(self.session.output_rate, 16000)
        await self.session.control({"type": "settings", "rate": 24000})
        self.assertEqual(self.session.output_rate, 24000)
        await self.session.control({"type": "settings", "rate": 8000})
        self.assertEqual(self.session.output_rate, 24000)

    async def test_listening_for_stop_does_not_pause_playback(self):
        self.session.hold_floor = True
        self.session.listen_stop = True
        await self.session.play(b"\x01\x02" * 400, pace=True)
        self.assertTrue(self.wire.of("audio"))
        self.assertTrue(self.session.hold_floor)

    async def test_music_waits_then_plays_a_saved_skill(self):
        class Stub:
            def interpret(self, text):
                if "新聞" in text and "播" in text:
                    return {"skill": "news"}
                if "播放" in text:
                    return {"skill": "title", "query": "七里香"}
                if "播音樂" in text:
                    return {"skill": "saved"}
                return None

            def choose(self):
                return None

            def cached(self, _query):
                return None

            def find_popular(self, on_progress=None):
                return {"title": "Supernova", "file": "x.wav"}

            def find_title(self, query, on_progress=None):
                return {"title": query, "file": "x.wav"}

            def find_breaking(self, on_progress=None):
                return {"title": "BBC bulletin", "file": "n.wav"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        self.session.music = Stub()
        await self.say("小廣同學，播音樂")
        await self.session.fetch
        texts = [item["text"] for item in self.wire.of("assistant")]
        self.assertTrue(any(item.startswith("music_fetch") for item in texts))
        self.assertNotIn("Supernova", texts[-1])
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertTrue(any(item["text"].startswith("music_ready") for item in self.wire.of("assistant")))
        self.assertIsNotNone(self.session.armed)
        await self.say("好")
        self.assertIn("Supernova", self.wire.of("assistant")[-1]["text"])
        self.assertTrue(self.session.hold_floor)
        self.assertTrue(any(item.get("label", "").startswith("正在播放") for item in self.wire.of("download")))
        self.assertTrue(any(b"\x01\x02" in item["pcm"] for item in self.wire.of("audio")))
        self.b.streamed = False
        await self.say("小廣同學，播新聞")
        await self.session.fetch
        self.assertTrue(any(item["text"].startswith("news_fetch") for item in self.wire.of("assistant")))
        self.assertFalse(self.session.hold_floor)
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertTrue(self.session.hold_floor)
        self.assertTrue(any(item["text"].startswith("news_ready") for item in self.wire.of("assistant")))
        self.assertFalse(self.b.streamed)

    async def test_a_missed_news_search_plays_a_saved_clip(self):
        self.knowledge.replace_category("music", [{
            "title": "BBC News bulletin",
            "body": "BBC News bulletin。BBC",
            "source": "https://www.youtube.com/watch?v=BBCnewsClip1",
            "payload": {
                "artist": "BBC",
                "query": "BBC news bulletin",
                "video_id": "BBCnewsClip1",
                "genre": "news",
            },
        }])

        class Stub:
            def interpret(self, text):
                return {"skill": "news"} if "新聞" in text else None

            def find_breaking(self, on_progress=None):
                return None

            def find_known(self, picks, on_progress=None):
                return {"title": picks[0]["title"], "file": "n.wav", "genre": "news"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        self.session.music = Stub()
        await self.say("小廣同學，請播新聞")
        await self.session.fetch
        await self.session.control({"type": "played", "turn": self.session.epoch})
        self.assertTrue(any(item["text"].startswith("news_ready") for item in self.wire.of("assistant")))
        self.assertIn("BBC News bulletin", self.wire.of("assistant")[-1]["text"])

    async def test_a_missed_song_is_picked_from_the_catalog(self):
        self.knowledge.replace_category("music", [{
            "title": "NEON",
            "body": "NEON，演唱：A2O LITE",
            "source": "https://www.youtube.com/watch?v=KGK2KZOFAPE",
            "payload": {
                "artist": "A2O LITE",
                "query": "A2O LITE NEON official audio",
                "video_id": "KGK2KZOFAPE",
                "genre": "kpop",
            },
        }])

        class Stub:
            def interpret(self, text):
                if "沒有" in text:
                    return {"skill": "title", "query": "沒有這首歌"}
                return None

            def cached(self, _query):
                return None

            def choose(self):
                return None

            def find_title(self, query, on_progress=None):
                return None

            def find_known(self, picks, on_progress=None):
                return {"title": picks[0]["title"], "file": "x.wav", "genre": "kpop"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        self.session.music = Stub()
        await self.say("小廣同學，播放沒有這首歌")
        await self.session.fetch
        await self.session.control({"type": "played", "turn": self.session.epoch})
        texts = [item["text"] for item in self.wire.of("assistant")]
        self.assertTrue(any(item.startswith("music_library") for item in texts))
        self.assertTrue(any(item.startswith("music_ready") for item in texts))
        await self.say("好")
        self.assertIn("NEON", self.wire.of("assistant")[-1]["text"])

    async def test_christmas_is_searched_instead_of_cached_kpop(self):
        class Stub(MusicAgent):
            def __init__(self):
                super().__init__(Path(tempfile.mkdtemp()))
                self.titles = []
                self.known = []

            def cached(self, _query):
                return None

            def choose_kpop(self):
                return {"title": "NEON", "file": "n.wav", "genre": "kpop"}

            def find_title(self, query, on_progress=None, genre=""):
                self.titles.append(query)
                return {"title": "Last Christmas", "file": "c.wav", "genre": "request"}

            def find_known(self, picks, on_progress=None):
                self.known.append(picks)
                return {"title": "NEON", "file": "n.wav", "genre": "kpop"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        stub = Stub()
        self.session.music = stub
        await self.say("小廣同學，放一首 Christmas")
        await self.session.fetch
        self.assertEqual(stub.titles, ["christmas songs official audio"])
        self.assertEqual(stub.known, [])
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.say("好")
        self.assertIn("Last Christmas", self.wire.of("assistant")[-1]["text"])

    async def test_christmas_plays_the_saved_first_song(self):
        class Stub:
            def interpret(self, text):
                if "換" in text:
                    return {"skill": "christmas", "switch": True, "query": "christmas songs official audio"}
                if "christmas" in text.casefold() or "聖誕" in text:
                    return {"skill": "christmas", "switch": False, "query": "christmas songs official audio"}
                return {"skill": "saved"}

            def christmas_first(self):
                return {"title": "All I Want for Christmas Is You", "file": "a.webm", "genre": "christmas"}

            def choose_kpop(self):
                raise AssertionError("christmas playback must not pick kpop")

            def find_title(self, query, on_progress=None, genre=""):
                import time
                while not getattr(self, "allow", False):
                    time.sleep(0.01)
                return {"title": "Last Christmas", "file": "c.webm"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        self.session.music = Stub()
        self.session.music.allow = False
        await self.say("小廣同學，請你找音樂播有關christmas的歌")
        self.assertIsNone(self.session.fetch)
        self.assertTrue(any(item["text"].startswith("music_found") for item in self.wire.of("assistant")))
        self.assertIn("All I Want", self.wire.of("assistant")[-1]["text"])
        await self.say("換一首")
        self.assertTrue(any(item["text"].startswith("music_seek") for item in self.wire.of("assistant")))
        self.assertIsNotNone(self.session.fetch)
        await self.say("請播放音樂")
        self.assertTrue(self.wire.of("assistant")[-1]["text"].startswith("music_seek"))
        self.session.music.allow = True
        await self.session.fetch
        await self.session.control({"type": "played", "turn": self.session.epoch})
        await self.say("好")
        self.assertIn("Last Christmas", self.wire.of("assistant")[-1]["text"])

    async def test_please_play_starts_the_song_just_found(self):
        class Stub:
            def interpret(self, text):
                if "七里香" in text:
                    return {"skill": "title", "query": "七里香"}
                return {"skill": "saved"}

            def cached(self, _query):
                return None

            def choose_kpop(self):
                raise AssertionError("the offered song should play")

            def find_title(self, query, on_progress=None):
                return {"title": query, "file": "y.wav"}

            def render(self, _track, start=0, seconds=300):
                return b"\x01\x02" * 20

        self.session.music = Stub()
        self.session.armed = {"track": {"title": "NEON", "file": "x.wav"}, "hold": False}
        await self.say("小廣同學，請播")
        self.assertIn("NEON", self.wire.of("assistant")[-1]["text"])
        self.assertIsNone(self.session.armed)
        self.assertIsNone(self.session.fetch)
        self.session.armed = {"track": {"title": "NEON", "file": "x.wav"}, "hold": False}
        await self.say("小廣同學，播放七里香")
        self.assertTrue(any(item["text"].startswith("music_fetch") for item in self.wire.of("assistant")))
        self.assertIsNotNone(self.session.fetch)
        await self.session.fetch

    async def test_jokes_change_and_a_ready_song_is_mentioned_first(self):
        self.b.streamed = False
        seen = set()
        for _ in range(8):
            await self.say("小廣同學，再講一個笑話")
            seen.add(self.wire.of("assistant")[-1]["text"])
        self.assertFalse(self.b.streamed)
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(self.session.hold_floor)
        self.assertFalse(any("喵" in text for text in seen))
        self.session.pending_offer = {"kind": "music", "track": {"title": "Numb", "file": "x.wav"}, "lang": "zh"}
        self.b.streamed = False
        await self.say("小廣同學，今天天氣如何？")
        texts = [item["text"] for item in self.wire.of("assistant")]
        self.assertTrue(any(item.startswith("music_ready") for item in texts))
        self.assertTrue(self.b.streamed)
        self.assertEqual(self.session.armed["track"]["title"], "Numb")

    async def test_playback_drops_the_mic_before_a_turn(self):
        self.session.hold_floor = True
        self.session.epoch = 4
        await self.session.frame(b"\x00\x01" * 320)
        self.assertIsNone(self.session.task)
        self.assertFalse(self.wire.of("begin"))
        self.assertFalse(self.wire.of("state"))

    async def test_halt_stops_thinking_and_drops_the_listen_buffer(self):
        class Bucket:
            def __init__(self):
                self.reset_count = 0
                self.items = [object()]

            def reset(self):
                self.reset_count += 1
                self.items.clear()

            def empty(self):
                return not self.items

            def pop(self):
                self.items.pop()

        self.b.blocked = asyncio.Event()
        self.s.text = "小廣同學，你是誰"
        self.session.vad = Bucket()
        self.session.latest_question = "上一題"
        self.session.history = [{"role": "user", "content": "舊問題"}, {"role": "assistant", "content": "舊回答"}]
        self.session.audio_until = 10_000
        self.session.armed = {"track": {"title": "NEON", "file": "x.wav"}, "hold": False}
        recycled = []
        self.session.speech.recycle_workers = lambda: recycled.append(True)
        leftover = asyncio.create_task(asyncio.sleep(30))
        self.session.research = leftover
        background = asyncio.create_task(asyncio.sleep(30))
        self.session.orchestra._jobs.add(background)
        self.session.task = asyncio.create_task(self.session.turn(np.zeros(512, dtype=np.float32)))
        await asyncio.wait_for(self.b.started.wait(), 1)
        await self.session.control({"type": "halt"})
        self.assertTrue(self.b.aborted)
        self.assertGreaterEqual(self.session.vad.reset_count, 1)
        self.assertTrue(self.session.vad.empty())
        self.assertIsNone(self.session.task)
        self.assertEqual(self.session.latest_question, "")
        self.assertEqual(self.session.history, [])
        self.assertIsNone(self.session.armed)
        self.assertEqual(self.session.audio_until, 0)
        self.assertTrue(leftover.cancelled() or leftover.done())
        self.assertTrue(background.cancelled() or background.done())
        self.assertEqual(recycled, [True])
        self.assertFalse(self.session.dropping)
        self.assertEqual(self.session.state, "ready")
        self.assertTrue(self.wire.of("clear"))

    async def test_unstable_clears_the_queue_and_asks_to_wait(self):
        self.session.latest_question = "排隊中的問題"
        await self.session.control({"type": "unstable"})
        self.assertEqual(self.session.latest_question, "")
        self.assertFalse(self.session.dropping)
        self.assertEqual(PROMPTS["zh"]["unstable"][0], "等一下，連線不穩，稍等我一下。")
        self.assertTrue(any(item["text"].startswith("unstable") for item in self.wire.of("assistant")))
        self.assertTrue(self.wire.of("end_audio"))

    async def test_watcher_sees_status_and_text_without_audio(self):
        await self.session.emit("user", turn=1, text="今天星期幾")
        await self.session.emit("assistant", turn=1, text="今天是星期三。")
        await self.session.status("speaking")
        other = Wire()
        await self.session.add_watcher(other)
        snap = other.of("watching")[0]
        self.assertEqual(snap["state"], "speaking")
        self.assertEqual([line["text"] for line in snap["lines"]], ["今天星期幾", "今天是星期三。"])
        await self.session.emit("state", value="ready")
        await self.session.play(b"\x00\x01" * 8)
        self.assertEqual(other.of("state")[-1]["value"], "ready")
        self.assertFalse(other.of("audio"))
        self.assertIn(other, self.session.watchers)
        await self.session.close()
        self.assertEqual(other.of("watch_ended")[0]["type"], "watch_ended")
        self.assertEqual(self.session.watchers, set())

    async def test_typed_question_is_answered(self):
        self.b.streamed = False
        await self.session.control({"type": "text", "text": "  小廣同學，今天天氣如何？  "})
        await self.session.task
        self.assertEqual(self.wire.of("user")[-1]["text"], "小廣同學，今天天氣如何？")
        self.assertTrue(self.b.streamed)

    async def test_city_weather_reports_temperature_and_rain(self):
        async def weather(place, lang, when="current"):
            self.b.asked = place, lang
            return {"place": place, "temperature": 18.2, "precipitation": 1.2, "code": 61}

        self.b.weather = weather
        self.b.streamed = False
        await self.say("小廣同學，台北現在天氣如何？")
        self.assertEqual(self.b.asked[0], "台北")
        spoken = self.wire.of("assistant")[-1]["text"]
        self.assertIn("18", spoken)
        self.assertIn("下雨", spoken)
        self.assertIn("1.2", spoken)
        self.assertFalse(self.b.streamed)
        self.assertEqual(self.wire.of("sources")[-1]["items"][0]["url"], "https://open-meteo.com/")


if __name__ == "__main__":
    unittest.main()
