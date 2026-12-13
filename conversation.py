import asyncio
import contextlib
import logging
import os
import random
import re
import struct
import time

import numpy as np
from zhconv import convert

from attention import IGNORED_EVENTS, MIN_ENROLL_SECONDS, NOISY_EVENTS, Profile, decide, MIXED, LOW
from engines import INPUT_RATE, NEWS, RUNTIME_DIR, STYLES, VAD_SILENCE, Offline, new_vad, news_topic
from memory import ASK_FRIEND, ASKS_NAME, FORGET, Memory, RECAP, WHO, acknowledgment, friend_name, introduction
from music import CommandAgent

LOG = logging.getLogger(__name__)
WINDOW_SECONDS = 25
FILLER_SECONDS = float(os.environ.get("FILLER_SECONDS", ".5"))
ANSWER_HOLD = 1.5
SHORT = re.compile(r"^(?:然後呢|那呢|接著呢|所以呢|然後|呢)$")
JOKE = re.compile(r"笑話|\bjokes?\b", re.I)
YES = re.compile(r"^(?:好|好的|好呀|好啊|要|要播|播吧|可以|播放|yes|yeah|ok|okay|sure)$", re.I)
NO = re.compile(r"^(?:不用|不要|不用了|不要了|算了|no|nope)$", re.I)
STOP = re.compile(
    r"^(?:(?:請|麻煩|你|先|可以)*(?:停止說話|停止講話|停止|停一下|停下|別說了|別講了|不要講了|不要說了|先停|暫停|閉嘴)"
    r"(?:吧|了|啊|呀|喔)?|(?:please)?(?:stop|stoptalking|bequiet|shutup|pause))$",
    re.I,
)
WAKE = re.compile(
    r"^(?:(?:(?:嘿|嗨|喂|你好|hey|hi|hello)\s*[，,。.!！、]?\s*)?"
    r"(?:[小曉][安鞍]|小案|xiao[\s-]*an|小恩(?=[。！!？?\s]*$)|"
    r"(?:[小秀九請]恩|9嗯)(?=[\s，,：:]*(?:幫我|請|今天|現在|明天|最近|告訴我|查|我想|可以|有什麼|有沒有|先|用|講|我叫|我是|休息|你休息)))"
    r"(?=$|[\W\d]|[\u3400-\u9fff])"
    r"|(?:hey|hi|hello)[\s,]+nova\b)[\s，,。.!！、:：？?]*", re.I,
)
SLEEP = re.compile(
    r"^(?:(?:請|麻煩|你|妳|先|我)*"
    r"(?:(?:等一下|等一等|等陣|等等)(?:(?:我|你|妳|先)*(?:不要|不用|別|唔好)(?:回話|回答|回覆|說話|出聲|講嘢|回))?|"
    r"(?:不用|不要|別|唔好)(?:再)?(?:回話|回答|回覆|說話|出聲|講嘢|回)|休息(?:一下|一會兒?|下|陣)?|"
    r"旁聽|停止對話|不在跟你說話|(?:們)?(?:在|要|先)?跟別人(?:說話|聊天))"
    r"(?:吧|喔|啦|啊|囉|好嗎)?(?:我們?(?:在|要|先)?跟別人(?:聊天|說話))?|"
    r"(?:please)?(?:gotosleep|stoplistening|takeabreak|holdon|stayquiet|dontreply))$", re.I)
YUE = re.compile(r"(?:廣東話|粵語|廣州話)|\b(?:in|speak|use|switch to) Cantonese\b", re.I)
REFUSE_YUE = re.compile(r"(?:不要|別再|別|唔好|唔使|停止).{0,8}(?:廣東話|粵語|廣州話)")
ZH = re.compile(r"中文|國語|普通話|華語|\b(?:in|speak|use|switch to) (?:Mandarin|Chinese)\b", re.I)
SWITCH_VERB = re.compile(r"用|講|說|轉|換|改|切|答|回|speak|switch|use", re.I)
TRAVEL = re.compile(r"旅遊|旅行|旅[行遊]景點|去哪[裡裏]玩|去邊度玩|\b(?:travel\w*|trip|vacation|holiday|destinations?)\b", re.I)
MORE = re.compile(r"^(?:好(?:的|呀|啊)?|可以|要|想聽|想|講吧|請?繼續(?:說|講)?|再說一點|說來聽聽|"
                  r"有咩補充|講多啲|yes|sure|goon|tellmemore|more|continue|ok(?:ay)?)$", re.I)
UPDATE = re.compile(r"(?:剛才|剛剛|之前|前面|那則|頭先|還有|更多|後續).{0,8}(?:新聞|消息|進展|補充|報導)|"
                    r"查到(?:了)?更多|有沒有(?:新|更多)消息|剛才.{0,5}查得怎麼樣|"
                    r"(?:新聞|消息).{0,6}(?:後續|進展|更新)|more news|any updates?|that story", re.I)
EN = re.compile(r"英文|英語|\b(?:in|speak|use|switch to) English\b", re.I)
SEARCH = re.compile(r"上網|網路上|搜尋|幫我查|查一下|查一查|今日|今天.*(?:天氣|新聞|股價)|最新|"
                    r"\b(?:look up|search (?:for|the web)|latest|today's (?:news|weather)|current (?:price|weather))\b", re.I)
COMPACT = re.compile(r"[\W_]+")
UNCLEAR_GAP_SECONDS = 5
PUNCT = re.compile(r"[。！？!?；;\n]|\.(?=\s)")
NAMED_CHATTER = re.compile(r"^(?:(?:請問|你好)[，,\s]*)?(?:[\u3400-\u9fff]{1,3}(?:先生|小姐|女士|同學|老師)|爸爸|媽媽|老公|老婆|"
                           r"(?:(?:hi|hey|dear)\s+)?(?:Mr|Mrs|Ms|Dr)\.?\s+\w+)\s*[,，、:：]", re.I)
DIRECT_REQUEST = re.compile(r"^(?:請問|請你|麻煩你|可以請你|能不能請你|幫我(?:查|搜尋)|"
                            r"(?:could you|can you|would you|please (?:tell|help|explain|look up))\b)", re.I)
MODES = ("wake", "semantic", "direct")
AUDIO_TAIL_SECONDS = .26
TRIP = {
    "zh": "我會先挑台南。早上逛安平古堡，中午吃牛肉湯，傍晚去漁光島看夕陽，一天剛剛好。",
    "yue": "我會揀西貢。朝早行吓海旁，晏晝食海鮮，黃昏喺碼頭睇日落，幾舒服㗎。",
    "en": "I'd pick Tainan. Start at Anping Fort, try beef soup for lunch, then catch sunset on Yuguang Island.",
}
NO_NEWS = {
    "zh": "目前沒找到可以核實的報導內容，先不亂猜。",
    "yue": "暫時搵唔到可靠嘅報道，我唔亂估喇。",
    "en": "I couldn't verify enough details to give you a reliable update.",
}


def broad_trip(text):
    rest = re.sub(r"請問|請|幫我|想要|我|你|最近|現在|今天|哪裡|哪裏|去哪|去哪兒|地方|推薦|熱門|"
                  r"旅遊|旅行|景點|有什麼|有沒有|適合|想|去|玩|好|的|比較|可以|什麼|建議|嗎|呢|一下|"
                  r"邊度|有咩|介紹|熱門|最|很|很棒|怎麼樣|帶我|幾個|一下|"
                  r"\b(?:a|i|want|like|to|travel\w*|trip|where|should|we|go|popular|destinations?|recommend|"
                  r"vacation|please|for|best|places?|ideas?|some|me|any|are|what|the)\b", "", text, flags=re.I)
    return not COMPACT.sub("", rest)


def millis(since):
    return round((time.monotonic() - since) * 1000)


def requested_language(text):
    """Choose an explicit language request. Mandarin wins when both languages are named."""
    verb = bool(SWITCH_VERB.search(text))
    if REFUSE_YUE.search(text) or (verb and ZH.search(text)):
        return "zh"
    if verb and EN.search(text):
        return "en"
    if verb and YUE.search(text):
        return "yue"
    return None


def states_fact(text):
    return bool(introduction(text) or friend_name(text) or WHO.search(text) or ASK_FRIEND.search(text))


def wants_stop(text):
    compact = COMPACT.sub("", text)
    return bool(compact) and len(compact) <= 16 and bool(STOP.fullmatch(compact))


def switch_only(text):
    rest = re.sub(
        r"請|麻煩|幫我|你|妳|以後|接下來|現在|可以|能不能|可不可以|不要|別再|別|唔好|唔該|唔使|停止|再|"
        r"回答|回覆|切換到|切換|改成|廣東話|廣州話|普通話|國語|中文|英文|英語|粵語|"
        r"用|講|說|轉|換|改|切|返|回|來|"
        r"廣東話|粵語|廣州話|中文|國語|普通話|華語|英文|英語|"
        r"mandarin|english|cantonese|speak|switch|use|吧|啊|呀|嗎|呢|了|喔|啦|好嗎|一下",
        "", text, flags=re.I)
    return not COMPACT.sub("", rest)


def addressed_text(text):
    match = WAKE.match(text)
    return bool(match), text[match.end():].strip() if match else text


def split_phrase(buffer):
    for stop in PUNCT.finditer(buffer):
        if stop.end() >= 5:
            return buffer[:stop.end()].strip(), buffer[stop.end():].lstrip()
    for stop in re.finditer(r"[，、,]", buffer):
        prefix = buffer[:stop.end()]
        if len(re.findall(r"[\u3400-\u9fff]", prefix)) >= 15 or len(prefix) >= 55:
            return prefix.strip(), buffer[stop.end():].lstrip()
    if len(buffer) >= 92:
        pauses = list(re.finditer(r"[，、, ]", buffer[:92]))
        if pauses and pauses[-1].start() >= 28:
            stop = pauses[-1].end()
            return buffer[:stop].strip(), buffer[stop:].lstrip()
        if re.search(r"[\u3400-\u9fff]", buffer):
            return buffer[:72].strip(), buffer[72:].lstrip()
    return "", buffer


class Conversation:
    def __init__(self, socket, speech, brain, voice, *, vad=None, prefs=None, memory=None):
        self.socket, self.speech, self.brain = socket, speech, brain
        self.voice, self.language = voice, "zh"
        self.style, self.speed, self.mode = "polite", 1.0, "wake"
        self.vad = vad if vad is not None else new_vad()
        self.state = ""
        self.muted = (prefs or {}).get("muted") is True
        self.memory = memory or Memory()
        self.music = CommandAgent(RUNTIME_DIR / "music")
        self.fetch = None
        self.pending_offer = None
        self.armed = None
        self.offering = False
        self.closed = False
        self.sleeping = self.memory.get("paused") == "1"
        self.research = None
        self.extra = []
        self.digest = None
        self.news_query = ""
        self.news_waiting = False
        self.latest_question = ""
        self.answer_hold = 0.
        self.answered_held = False
        self.hold_floor = False
        self.yielded = False
        self.offered = False
        self.more_until = 0.
        self.audio_until = 0.
        self.profile = Profile()
        self.last_unclear = 0.
        self.recent = {}
        self.active_until = 0.
        self.in_speech = False
        self.history = []
        self.pending_history = []
        self.task = None
        self.epoch = 0
        self.output_pending = False
        self.output_finished = False
        self.last_endpoint = 0.
        self.first_audio = False
        self.first_answer = False
        self.metrics = {}
        self.configure(prefs or {})
        if (prefs or {}).get("language") in ("en", "yue"):
            self.language = prefs["language"]

    def configure(self, data):
        if data.get("voice") in ("male", "female"):
            self.voice = data["voice"]
        if isinstance(data.get("style"), str) and data["style"] in STYLES:
            self.style = data["style"]
        speed = data.get("speed")
        if type(speed) in (float, int) and .75 <= speed <= 1.4:
            self.speed = speed
        if data.get("mode") in MODES and data["mode"] != self.mode:
            self.mode = data["mode"]

    def active(self):
        return time.monotonic() < self.active_until

    async def emit(self, typ, **data):
        await self.socket.send_json({"type": typ, **data})

    async def status(self, value):
        if value != self.state:
            self.state = value
            await self.emit("state", value=value)

    async def idle(self, away=False):
        ready = not self.sleeping and (self.active() or self.mode == "direct")
        await self.status("muted" if self.muted else "standby" if away or not ready else "ready")

    async def attention(self, reason):
        await self.emit("attention", reason=reason)

    async def perf(self, **data):
        self.metrics.update(data)
        await self.emit("perf", turn=self.epoch, values=dict(self.metrics))

    async def interrupt(self):
        self.epoch += 1
        self.hold_floor = False
        self.output_pending = self.output_finished = False
        self.pending_history = []
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        self.task = None
        await self.emit("clear", turn=self.epoch)

    async def control(self, data):
        typ = data.get("type")
        if typ == "voice" and data.get("value") in ("male", "female"):
            self.voice = data["value"]
        elif typ == "settings":
            self.configure(data)
            await self.emit("applied", style=self.style, speed=self.speed, mode=self.mode, voice=self.voice)
            if self.state in ("ready", "standby"):
                await self.idle()
                await self.attention("paused" if self.sleeping else self.mode)
        elif typ == "ping" and type(data.get("id")) is int:
            await self.emit("pong", id=data["id"])
        elif typ == "mute" and isinstance(data.get("value"), bool):
            self.muted = data["value"]
            if self.muted:
                await self.interrupt()
                self.active_until = 0.
                self.in_speech = False
                self.vad.reset()
            await self.idle()
        elif typ == "played" and data.get("turn") == self.epoch and self.output_finished:
            self.output_pending = self.output_finished = False
            self.hold_floor = False
            if self.pending_history:
                self.memory.save(*(m["content"] for m in self.pending_history))
            self.history = [*self.history, *self.pending_history][-10:]
            self.pending_history = []
            self.active_until = time.monotonic() + WINDOW_SECONDS
            await self.idle()
            await self.maybe_offer()

    async def frame(self, pcm):
        if self.muted:
            return
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.vad.accept_waveform(audio)
        detected = self.vad.is_speech_detected()
        if detected and not self.in_speech:
            speaking = self.output_pending or (self.task and not self.task.done())
            # News and jokes keep playing until an explicit stop. Anything else
            # stops, after a short line so the cut is not mistaken for silence.
            if speaking and not self.hold_floor and not self.yielded:
                if self.output_pending:
                    self.active_until = time.monotonic() + WINDOW_SECONDS
                await self.interrupt()
                self.yielded = True
                await self.say(self.voice, self.language, "yield")
        self.in_speech = detected
        while not self.vad.empty():
            samples = self.vad.front.samples.copy()
            self.vad.pop()
            speaking = self.output_pending or (self.task and not self.task.done())
            if speaking and self.hold_floor:
                asyncio.create_task(self.consider_stop(samples))
                continue
            if speaking and self.yielded:
                self.yielded = False
            elif speaking:
                await self.interrupt()
                await self.say(self.voice, self.language, "yield")
            else:
                self.yielded = False
                self.epoch += 1
            self.last_endpoint = time.monotonic()
            self.first_audio = False
            self.first_answer = False
            self.task = asyncio.create_task(self.turn(samples))
        if not detected and self.state == "ready" and not self.active() and self.mode != "direct":
            await self.idle()
            await self.attention(self.mode)

    async def play(self, raw, *, answer=False):
        if not raw:
            return
        self.audio_until = max(time.monotonic(), self.audio_until) + len(raw) / (2 * self.speech.rate)
        if not self.first_audio:
            self.first_audio = True
            LOG.info("endpoint→first audio %.0f ms", (time.monotonic() - self.last_endpoint) * 1000)
            await self.perf(first_audio=millis(self.last_endpoint))
        if answer and not self.first_answer:
            self.first_answer = True
            LOG.info("endpoint→first answer %.0f ms", (time.monotonic() - self.last_endpoint) * 1000)
            await self.perf(answer=millis(self.last_endpoint))
        self.output_pending = True
        await self.status("speaking")
        prefix = struct.pack("<I", self.epoch)
        epoch = self.epoch
        for i in range(0, len(raw), 8192):
            if self.epoch != epoch:
                return
            await self.socket.send_bytes(prefix + raw[i:i + 8192])

    def pick(self, voice, lang, kind):
        """Random pre-rendered clip that never repeats the previous one."""
        clips = self.speech.clips[voice, lang, kind]
        index = random.randrange(len(clips))
        if len(clips) > 1 and index == self.recent.get(kind):
            index = (index + 1 + random.randrange(len(clips) - 1)) % len(clips)
        self.recent[kind] = index
        return clips[index]

    async def say(self, voice, lang, kind):
        """Speak a canned reply and show its text as the answer."""
        clip = self.pick(voice, lang, kind)
        await self.emit("assistant", turn=self.epoch, text=convert(clip.text, "zh-tw"))
        await self.play(clip.pcm, answer=True)

    async def deeper(self, text, lang, initial):
        """Use the idle LLM while the first reply plays. Never speak from this job."""
        try:
            items = await self.brain.lookup("extra", text, lang)
            seen = {x["url"] for x in initial}
            snippets = {x.get("snippet") for x in initial}
            for item in items:
                snippet = item.get("snippet")
                if snippet and item["url"] not in seen and snippet not in snippets:
                    self.extra.append(item)
                    seen.add(item["url"])
                    snippets.add(snippet)
            if not self.extra:
                return
            sources = self.extra[:2]
            summary = "".join([token async for token in self.brain.stream(
                [{"role": "user", "content": text}], lang, sources, kind="news", today=time.strftime("%Y-%m-%d")
            )]).strip()
            if summary and not re.search("[?？]", summary) and sources == self.extra[:2]:
                self.digest = (lang, summary)
        except Exception as exc:
            LOG.warning("Background news unavailable (%s)", type(exc).__name__)

    async def stop_research(self):
        if self.research:
            self.research.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.research
        self.research = None
        self.extra = []
        self.digest = None
        self.news_query = ""
        self.news_waiting = False
        self.offered = False

    async def with_cues(self, work, voice, lang, style):
        """Play a short acknowledgement only while real work is still pending."""
        future = asyncio.ensure_future(work)
        try:
            while not self.bridged:
                opening = not self.first_audio
                deadline = self.last_endpoint + FILLER_SECONDS if opening else self.audio_until + .75
                done, _ = await asyncio.wait((future,), timeout=max(0, deadline - time.monotonic()))
                if done:
                    break
                kind = f"filler:{style}" if opening else "bridge"
                self.bridged = not opening
                await self.play(self.pick(voice, lang, kind).pcm)
            return await future
        finally:
            if not future.done():
                future.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await future

    async def consider_stop(self, samples):
        """During news or a joke, only an explicit stop cuts the audio."""
        if not self.hold_floor:
            return
        loop = asyncio.get_running_loop()
        try:
            recognition = await loop.run_in_executor(self.speech.asr_pool, self.speech.recognize, samples)
        except Exception:
            LOG.exception("Stop check failed")
            return
        _, text = addressed_text((recognition.text or "")[:200])
        if not self.hold_floor or not wants_stop(text):
            return
        self.hold_floor = False
        await self.interrupt()
        await self.say(self.voice, self.language, "stop")
        await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
        self.output_finished = True
        await self.emit("end_audio", turn=self.epoch)

    def command_lang(self, text, lang):
        return "zh" if re.search(r"[\u3400-\u9fff]", text) else lang

    def launch_fetch(self, plan, speak, kind):
        """Download in a background task. It must outlive this spoken turn."""
        if self.fetch and not self.fetch.done():
            self.fetch.cancel()
        self.fetch = asyncio.create_task(self._background(plan, speak, kind))

    async def _background(self, plan, speak, kind):
        track = None
        try:
            if kind == "news":
                track = await asyncio.to_thread(self.music.find_breaking)
            elif plan.get("skill") == "title":
                track = await asyncio.to_thread(self.music.find_title, plan["query"])
            else:
                track = await asyncio.to_thread(self.music.find_popular)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("Background download failed")
        if self.closed:
            return
        self.pending_offer = {"kind": kind, "track": track, "lang": speak}
        await self.maybe_offer()

    def _busy(self):
        return bool(self.in_speech or self.output_pending or self.hold_floor or self.offering
                    or (self.task and not self.task.done()))

    async def maybe_offer(self):
        """Ask about a finished download only after the current reply has finished."""
        if self.closed or self.offering or not self.pending_offer or self._busy():
            return
        offer = self.pending_offer
        self.pending_offer = None
        self.offering = True
        try:
            self.epoch += 1
            await self.emit("begin", turn=self.epoch, language=offer["lang"])
            if not offer["track"]:
                await self.say(self.voice, offer["lang"], "news_miss" if offer["kind"] == "news" else "music_miss")
            elif offer["kind"] == "news":
                await self.play_media(offer["track"], offer["lang"], hold=True, label="news_ready")
            else:
                self.armed = offer["track"]
                await self.say(self.voice, offer["lang"], "music_ready")
            if self.output_pending:
                await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
        finally:
            self.offering = False

    async def play_media(self, track, lang, *, hold, label=None):
        self.hold_floor = hold
        if label:
            await self.say(self.voice, lang, label)
        spoken = {"zh": f"播放{track['title']}。", "yue": f"而家播{track['title']}。",
                  "en": f"Playing {track['title']}."}[lang]
        await self.emit("assistant", turn=self.epoch, text=spoken)
        intro = await asyncio.get_running_loop().run_in_executor(
            self.speech.tts_pool, self.speech.synth, spoken, self.voice, 1.0, lang)
        await self.play(intro, answer=True)
        start, seconds = (8, 52) if hold else (0, 300)
        pcm = await asyncio.to_thread(self.music.render, track, start=start, seconds=seconds)
        if not pcm:
            self.hold_floor = False
            await self.say(self.voice, lang, "news_miss" if hold else "music_miss")
            return
        await self.play(pcm, answer=True)
        self.pending_history = [{"role": "user", "content": spoken}, {"role": "assistant", "content": spoken}]

    async def perform_music(self, text, plan, voice, lang):
        """Play a saved skill now, or hand a first download to the background agent."""
        self.hold_floor = False
        speak = self.command_lang(text, lang)
        if plan["skill"] == "news":
            await self.say(voice, speak, "news_fetch")
            self.launch_fetch(plan, speak, "news")
            return
        track = self.music.choose() if plan["skill"] == "saved" else self.music.cached(plan["query"])
        if track:
            await self.play_media(track, speak, hold=False)
            return
        await self.say(voice, speak, "music_fetch")
        self.launch_fetch(plan, speak, "music")

    async def reply(self, text, voice, lang, style, speed):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=3)
        results = None
        research_query = None
        quick = self.memory.quick(text, lang)
        forget = bool(FORGET.fullmatch(text.strip(" 。！!.")))
        if forget:
            self.history.clear()
            self.pending_history.clear()
            await self.stop_research()
            await self.emit("forgotten")
        topic = news_topic(self.news_query) if self.news_query else ""
        now = time.monotonic()
        if self.news_query and now > self.more_until:
            await self.stop_research()
        if self.extra or self.digest:
            self.news_waiting = True
        compact = COMPACT.sub("", text)
        previous = self.latest_question
        short = bool(MORE.fullmatch(compact) or SHORT.fullmatch(compact))
        if not (short and previous):
            self.latest_question = text
        focus = previous if short and previous else text
        follow = self.news_query and (
            (self.news_waiting and MORE.fullmatch(compact))
            or UPDATE.search(text) or (NEWS.search(text) and topic and news_topic(text).lower() == topic.lower()))
        kind = ("news" if NEWS.search(text) or follow else "travel" if TRAVEL.search(text)
                else "search" if SEARCH.search(text) else None)
        if quick:
            kind = None
        compact_answer = COMPACT.sub("", text)
        if self.armed and NO.fullmatch(compact_answer):
            self.armed = None
            await self.say(voice, self.command_lang(text, lang), "music_skip")
            return
        if self.armed and YES.fullmatch(compact_answer):
            track = self.armed
            self.armed = None
            await self.play_media(track, self.command_lang(text, lang), hold=False)
            return
        elif (plan := self.music.interpret(text)):
            await self.perform_music(text, plan, voice, lang)
            return
        self.hold_floor = bool(kind == "news" or JOKE.search(text))
        if kind == "travel" and broad_trip(text):
            quick = TRIP[lang]
        if follow and kind == "news" and self.extra:
            results = self.extra[:2]
            if self.digest and self.digest[0] == lang:
                quick = self.digest[1]
            self.digest = None
            self.extra = self.extra[2:]
            self.news_waiting = False
            self.offered = True
        elif kind == "news" or (kind == "search" and self.brain.search_url):
            query = self.news_query if follow else text
            if kind == "news":
                await self.stop_research()
            await self.status("searching")
            lookup_started = time.monotonic()
            if kind == "news":
                await self.play(self.pick(voice, lang, "later").pcm)
            elif not self.first_audio:
                await self.play(self.pick(voice, lang, "search").pcm)
            try:
                results = await self.with_cues(self.brain.lookup(kind, query, lang), voice, lang, style)
            except Offline as exc:
                # Log only the exception type: HTTP errors can contain the spoken query.
                LOG.warning("Live lookup unavailable (%s)", exc)
                await self.perf(search=millis(lookup_started))
                await self.say(voice, lang, "offline")
                return
            await self.perf(search=millis(lookup_started))
            if kind == "news" and results:
                self.news_query = query
                self.more_until = time.monotonic() + 600
                research_query = query
        elif kind == "search":
            results = []
        if results:
            await self.emit("sources", turn=self.epoch, items=[
                {"title": item["title"], "url": item["url"]} for item in results])
        elif kind == "news":
            quick = NO_NEWS[lang]
        if not self.output_pending:
            await self.status("thinking")

        async def speak():
            while True:
                line = await self.with_cues(queue.get(), voice, lang, style)
                if line is None:
                    break
                if self.answer_hold and not self.answered_held:
                    self.answered_held = True
                    delay = self.last_endpoint + self.answer_hold - time.monotonic()
                    if delay > .35 and not self.bridged:
                        self.bridged = True
                        await self.play(self.pick(voice, lang, "bridge").pcm)
                        delay = self.last_endpoint + self.answer_hold - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                started = time.monotonic()
                work = loop.run_in_executor(self.speech.tts_pool, self.speech.synth, line, voice, speed, lang)
                raw = await self.with_cues(work, voice, lang, style)
                if raw and not self.first_answer:
                    await self.perf(tts=millis(started))
                await self.play(raw, answer=True)

        # The producer and audio worker run concurrently. Failure or barge-in
        # cancels both the token stream and any queued speech.
        user = {"role": "user", "content": text}
        async def generate():
            if quick:
                yield quick
                return
            start = time.monotonic()
            recall = None
            if kind != "news":
                recall = {"name": self.memory.get("name"), "turns": self.memory.recall(focus)}
                await self.perf(retrieval=millis(start))
            first = True
            prior = previous if previous and previous != text else ""
            async for token in self.brain.stream([user], lang, results, style=style, kind=kind,
                                                 today=time.strftime("%Y-%m-%d"), memory=recall, previous=prior):
                if first:
                    first = False
                    await self.perf(llm=millis(start))
                yield token

        answer = ""
        fact = states_fact(text)
        dropped = False
        self.answer_hold = 0 if quick else (ANSWER_HOLD if kind == "news" else 0)
        async with asyncio.TaskGroup() as group:
            group.create_task(speak())
            pending = ""
            async for token in generate():
                pending += token
                while True:
                    line, pending = split_phrase(pending)
                    if not line:
                        break
                    if kind in ("news", "travel") and re.search(r"[？?]", line):
                        continue
                    if acknowledgment(line) and not fact:
                        dropped = True
                        continue
                    known = self.memory.get("name")
                    if known and ASKS_NAME.search(line):
                        line = {"zh": f"你是{known}。", "yue": f"你係{known}。", "en": f"You're {known}."}[lang]
                    answer += line + (" " if lang == "en" else "")
                    await self.emit("assistant", turn=self.epoch, text=convert(answer.strip(), "zh-tw"))
                    await queue.put(line)
            if kind in ("news", "travel") and re.search(r"[？?]", pending):
                pending = ""
            if pending.strip() and acknowledgment(pending) and not fact:
                dropped = True
                pending = ""
            if not answer and not pending.strip() and kind in ("news", "travel"):
                pending = NO_NEWS[lang] if kind == "news" else TRIP[lang]
            elif not answer and not pending.strip() and dropped:
                pending = {"zh": "這題我聽到了。", "yue": "呢題我聽到喇。", "en": "I heard that."}[lang]
            known = self.memory.get("name")
            if known and pending.strip() and ASKS_NAME.search(pending):
                pending = {"zh": f"你是{known}。", "yue": f"你係{known}。", "en": f"You're {known}."}[lang]
            if pending.strip():
                answer += pending.strip()
                await self.emit("assistant", turn=self.epoch, text=convert(answer.strip(), "zh-tw"))
                await queue.put(pending.strip())
            await queue.put(None)
            if research_query:
                self.research = asyncio.create_task(self.deeper(research_query, lang, results))
                self.news_waiting = True
        if answer.strip() and not forget and not acknowledgment(answer):
            self.pending_history = [user, {"role": "assistant", "content": answer.strip()}]

    async def unclear(self, seconds):
        """Tell the user we couldn't make out the speech, at most once every few seconds."""
        now = time.monotonic()
        if seconds < .8 or now - self.last_unclear < UNCLEAR_GAP_SECONDS:
            await self.idle(away=True)
            return
        self.last_unclear = now
        self.active_until = now + WINDOW_SECONDS
        await self.emit("begin", turn=self.epoch, language=self.language)
        await self.status("listening")
        await self.say(self.voice, self.language, "unclear")
        await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
        await self.perf(generation=millis(self.last_endpoint))
        self.output_finished = True
        await self.emit("end_audio", turn=self.epoch)

    async def turn(self, samples):
        try:
            if self.research and self.extra and not self.research.done():
                # The GPU has one generation slot. Give live speech priority.
                self.research.cancel()
            self.last_endpoint = time.monotonic()
            self.first_audio = self.first_answer = self.bridged = self.answered_held = False
            self.answer_hold = 0.
            self.audio_until = 0.
            self.metrics = {}
            await self.perf(recording=round(len(samples) * 1000 / INPUT_RATE), vad_silence=round(VAD_SILENCE * 1000))
            loop = asyncio.get_running_loop()
            started = time.monotonic()
            recognition, voice = await asyncio.gather(
                loop.run_in_executor(self.speech.asr_pool, self.speech.recognize, samples),
                loop.run_in_executor(self.speech.speaker_pool, self.speech.voiceprint, samples),
            )
            await self.perf(asr=millis(started))
            woke, text = addressed_text(recognition.text[:400])
            resumed = woke and self.sleeping
            if not woke and (self.sleeping or (self.mode == "wake" and not self.active())):
                await self.attention("paused" if self.sleeping else "wake")
                await self.idle(away=True)
                return
            if text and SLEEP.fullmatch(COMPACT.sub("", text)):
                self.active_until = 0.
                self.sleeping = True
                self.memory.set("paused", "1")
                await self.attention("paused")
                await self.idle()
                return
            if resumed:
                self.sleeping = False
                self.memory.set("paused", "0")
            sim = self.profile.similarity(voice.embedding)
            gap = self.profile.gap(voice.db)
            heard = COMPACT.sub("", text)
            if not woke:
                if (recognition.event in IGNORED_EVENTS and len(heard) < 2) or (
                        not heard and voice.seconds < MIN_ENROLL_SECONDS):
                    await self.attention("other")
                    await self.idle(away=True)
                    return
                started = time.monotonic()
                verdict, reason = decide(
                    mode=self.mode, active=self.active(), sim=sim, gap=gap, named=bool(NAMED_CHATTER.match(text)),
                    noisy=recognition.event in NOISY_EVENTS,
                    garbled=voice.seconds >= MIN_ENROLL_SECONDS and len(heard) < 2,
                    seconds=voice.seconds,
                )
                if verdict == "check":
                    mixed = await loop.run_in_executor(self.speech.speaker_pool, self.speech.consistency, samples)
                    verdict, reason = decide(
                        mode=self.mode, active=self.active(), sim=sim, gap=gap, named=False, noisy=False,
                        garbled=False, seconds=voice.seconds, mixed=mixed is not None and mixed < MIXED,
                    )
                if verdict == "classify":
                    previous = self.history[-1]["content"] if self.history else ""
                    intent = (DIRECT_REQUEST.match(text) or requested_language(text)
                              or WHO.search(text) or RECAP.search(text) or introduction(text) or NEWS.search(text)
                              or TRAVEL.search(text) or self.news_query and MORE.fullmatch(COMPACT.sub("", text)))
                    if intent and (self.active() or self.mode == "semantic"):
                        verdict, reason = "addressed", "request"
                    else:
                        ongoing = self.active()
                        yes = await self.brain.classify(text, previous if ongoing else "", cold=not ongoing, ongoing=ongoing)
                        verdict, reason = ("addressed", "meaning") if yes else ("other", "meaning")
                await self.perf(attention=millis(started), similarity=None if sim is None else round(sim, 2),
                                volume_gap=None if gap is None else round(gap, 1))
                await self.emit("attention", reason=verdict if verdict != "addressed" else "addressed",
                                why=reason, similarity=None if sim is None else round(sim, 2),
                                gap=None if gap is None else round(gap, 1))
                if verdict == "other":
                    await self.idle(away=True)
                    return
                if verdict == "unclear":
                    await self.unclear(voice.seconds)
                    return
            if voice.embedding is not None and voice.seconds >= MIN_ENROLL_SECONDS and (
                    self.profile.vector is None or sim is None or sim >= LOW or woke):
                self.profile.update(voice.embedding, voice.db, replace=woke and sim is not None and sim < LOW)
            self.active_until = time.monotonic() + WINDOW_SECONDS
            requested = requested_language(text)
            if requested:
                self.language = requested
            await self.emit("begin", turn=self.epoch, language=self.language)
            if woke:
                await self.attention("addressed")
            await self.status("listening")
            if text:
                await self.emit("user", turn=self.epoch, text=text)
            if resumed:
                if text:
                    await self.play(self.pick(self.voice, self.language, "resume").pcm)
                else:
                    await self.say(self.voice, self.language, "resume")
            if requested and switch_only(text):
                await self.say(self.voice, self.language, "switch")
            elif text:
                await self.reply(text, self.voice, self.language, self.style, self.speed * STYLES[self.style]["speed"])
            elif not resumed:
                await self.play(self.pick(self.voice, self.language, "hello").pcm)
            if self.output_pending:
                rate = self.speech.rate
                await self.play(bytes(round(rate * AUDIO_TAIL_SECONDS) * 2))
                await self.perf(generation=millis(self.last_endpoint))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
            else:
                await self.idle()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("Local conversation turn failed")
            if self.output_pending:
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
            else:
                await self.idle(away=True)
            await self.emit("notice", text="小安剛才沒能回覆，請再說一次。", kind="temporary")

    async def close(self):
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        self.closed = True
        if self.fetch and not self.fetch.done():
            self.fetch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.fetch
        await self.stop_research()
        self.memory.close()
