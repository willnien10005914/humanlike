import asyncio
import base64
import hashlib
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
from orchestra import Orchestra
from engines import (
    INPUT_RATE, NEWS, RUNTIME_DIR, STOCK, STYLES, VAD_SILENCE, WHY_MOVE, Offline, new_vad, news_topic,
    stock_query,
    weather_intent, weather_place, weather_report, weather_when,
)
from knowledge import Knowledge
from memory import ASK_FRIEND, ASKS_NAME, FORGET, Memory, RECAP, WHO, acknowledgment, friend_name, introduction
from music import CommandAgent

LOG = logging.getLogger(__name__)
WINDOW_SECONDS = 25
# How early the mic opens before the prompt tone finishes, so the first word is not clipped.
PTT_LEAD = 0.4
PTT_MAX_SECONDS = 20
FILLER_SECONDS = float(os.environ.get("FILLER_SECONDS", ".5"))
# After「插話讓步」短句，忽略麥克風一小段，避免把喇叭回授再當成下一句問題。
YIELD_COOLDOWN = float(os.environ.get("YIELD_COOLDOWN", "2.5"))
YIELD_ECHO_GUARD = float(os.environ.get("YIELD_ECHO_GUARD", "0.7"))
ANSWER_HOLD = 1.5
def prompt_tone(rate):
    """Two-second low, soft tone. Generated here so the cue is not a downloaded sting."""
    cached = getattr(prompt_tone, "_pcm", None)
    if cached and cached[0] == rate:
        return cached[1]
    seconds = 2.0
    step = np.arange(int(rate * seconds), dtype=np.float64) / rate
    # A3 plus F4. Phone speakers barely play a lower tone, so this stays low but carries.
    wave = 0.62 * np.sin(2 * np.pi * 220.0 * step) + 0.28 * np.sin(2 * np.pi * 349.23 * step)
    envelope = np.minimum(1.0, step / 0.05) * np.minimum(1.0, np.maximum(0.0, (seconds - step) / 0.4))
    pcm = (np.clip(wave * envelope, -1, 1) * 32767).astype("<i2").tobytes()
    prompt_tone._pcm = (rate, pcm)
    return pcm


SHORT = re.compile(r"^(?:然後呢|那呢|接著呢|所以呢|然後|呢)$")
JOKE = re.compile(r"笑話|\bjokes?\b", re.I)
JOKE_ASK = re.compile(
    r"(?:講|說|來|聽).{0,6}笑話|(?:再|另|換).{0,4}(?:一個|一則|個)?笑話|(?:tell|say|give).{0,16}joke|^jokes?$",
    re.I,
)
MUSIC_ASK = re.compile(
    r"(?:流行歌|熱門.{0,4}歌|推薦歌|歌單|最近.*歌|有什麼歌|有哪些歌|有什麼音樂|有哪些音樂|"
    r"可以播什麼|能播什麼|現在有什麼.{0,4}(?:音樂|歌))|"
    r"(?:pop|hit) songs?|music chart|what(?: songs?| music) (?:can|do) you (?:play|have)",
    re.I,
)
KNOWLEDGE_VERSION = re.compile(
    r"(?:知識(?:庫)?|快取).{0,8}(?:版本|更新|日期|時間)|(?:最後|最近|上次).{0,6}(?:更新|刷新)|"
    r"知識(?:到|是到|更新到)|what(?:'s| is) (?:your |the )?(?:knowledge|cache) version|"
    r"(?:when|what).{0,16}(?:knowledge|cache).{0,16}(?:update|refresh|version)|"
    r"knowledge (?:base )?(?:version|updated|date)",
    re.I,
)
JOKES = {
    "zh": (
        "企鵝不開心，因為他覺得人生好冷。",
        "數學書很憂鬱，因為它的問題太多了。",
        "魚不敢玩手機，怕被網路釣走。",
        "咖啡去看醫生，醫生說你太濃了，要放鬆一下。",
        "日曆看起來很緊張，因為它的日子所剩不多。",
        "我跟電腦說笑話，它沒笑，說自己還在緩衝。",
        "書去游泳沉下去了，因為裡面裝的知識太重。",
        "鬧鐘很愛現，因為它每天都搶著出風頭。",
    ),
    "nan": (
        "企鵝無開心，因為伊感覺人生真寒。",
        "數學冊真煩惱，因為問題傷濟。",
        "魚毋敢玩手機，驚被網路釣走。",
        "咖啡去看醫生，醫生講伊太濃，愛放輕鬆。",
        "日曆真緊張，因為日子無剩外濟。",
        "我佮電腦講笑話，伊無笑，講家己猶閣咧緩衝。",
    ),
    "yue": (
        "企鵝唔開心，因為佢覺得人生好凍。",
        "數學書好愁，因為問題太多。",
        "魚唔敢玩手機，怕被網路釣走。",
        "咖啡去睇醫生，醫生話佢太濃，要放鬆啲。",
        "日曆好緊張，因為日子所剩無幾。",
        "我同電腦講笑話，佢冇笑，話自己仲緩衝緊。",
    ),
    "en": (
        "The math book looked sad because it had too many problems.",
        "The calendar seemed nervous because its days were numbered.",
        "I told my computer a joke. It didn't laugh. It was still buffering.",
        "The fish would not use a phone. It was afraid of getting hooked online.",
        "The coffee went to the doctor and was told to relax. It was too strong.",
        "The alarm clock loves attention. It goes off every single morning.",
    ),
}
YES = re.compile(r"^(?:好|好的|好呀|好啊|要|要播|播吧|可以|播放|yes|yeah|ok|okay|sure)$", re.I)
NO = re.compile(r"^(?:不用|不要|不用了|不要了|算了|no|nope)$", re.I)
STOP = re.compile(
    r"^(?:(?:請|麻煩|你|先|可以)*(?:停止說話|停止講話|停止|停一下|停下|別說了|別講了|不要講了|不要說了|先停|暫停|閉嘴)"
    r"(?:吧|了|啊|呀|喔)?|(?:please)?(?:stop|stoptalking|bequiet|shutup|pause))$",
    re.I,
)
WAKE = re.compile(
    r"^(?:(?:(?:嘿|嗨|喂|你好|hey|hi|hello)\s*[，,。.!！、]?\s*)?"
    r"(?:小[廣光]\s*同[學鞋雪靴]|曉[廣光]\s*同[學鞋雪靴]|"
    r"xiao[\s-]*guang(?:[\s-]*tong[\s-]*xue)?)(?=$|[^A-Za-z]))"
    r"[\s，,。.!！、:：？?]*",
    re.I,
)
SLEEP = re.compile(
    r"^(?:(?:請|麻煩|你|妳|先|我)*"
    r"(?:(?:等一下|等一等|等陣|等等)(?:(?:我|你|妳|先)*(?:不要|不用|別|唔好)(?:回話|回答|回覆|說話|出聲|講嘢|回))?|"
    r"(?:不用|不要|別|唔好)(?:再)?(?:回話|回答|回覆|說話|出聲|講嘢|回)|休息(?:一下|一會兒?|下|陣)?|"
    r"旁聽|停止對話|不在跟你說話|(?:們)?(?:在|要|先)?跟別人(?:說話|聊天))"
    r"(?:吧|喔|啦|啊|囉|好嗎)?(?:我們?(?:在|要|先)?跟別人(?:聊天|說話))?|"
    r"(?:please)?(?:gotosleep|stoplistening|takeabreak|holdon|stayquiet|dontreply))$", re.I)
YUE = re.compile(r"(?:廣東話|粵語|廣州話)|\b(?:in|speak|use|switch(?:\s+to)?|change(?:\s+to)?|reply in|answer in) Cantonese\b", re.I)
NAN = re.compile(r"(?:台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話)|\b(?:taiwanese|hokkien|minnan|min nan)\b", re.I)
REFUSE_YUE = re.compile(r"(?:不要|別再|別|唔好|唔使|停止).{0,8}(?:廣東話|粵語|廣州話)")
REFUSE_NAN = re.compile(r"(?:不要|別再|別|唔好|唔使|停止).{0,8}(?:台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話)")
REFUSE_LANG = re.compile(
    r"(?:不要|別再|別|唔好|唔使|停止).{0,4}?"
    r"(?:廣東話|粵語|廣州話|台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話|英文|英語|國語|普通話|中文|華語)"
)
ZH = re.compile(r"中文|國語|普通話|華語|\b(?:in|speak|use|switch(?:\s+to)?|change(?:\s+to)?|reply in|answer in) (?:traditional\s+)?(?:Mandarin|Chinese)\b", re.I)
SWITCH_VERB = re.compile(r"用|講|說|轉|換|改|切|答|回|聽|模式|speak|switch|change|use|reply|answer|respond", re.I)
TRAVEL = re.compile(r"旅遊|旅行|旅[行遊]景點|去哪[裡裏]玩|去邊度玩|\b(?:travel\w*|trip|vacation|holiday|destinations?)\b", re.I)
MORE = re.compile(r"^(?:好(?:的|呀|啊)?|可以|要|想聽|想|講吧|請?繼續(?:說|講)?|再說一點|說來聽聽|"
                  r"有咩補充|講多啲|yes|sure|goon|tellmemore|more|continue|ok(?:ay)?)$", re.I)
UPDATE = re.compile(r"(?:剛才|剛剛|之前|前面|那則|頭先|還有|更多|後續).{0,8}(?:新聞|消息|進展|補充|報導)|"
                    r"查到(?:了)?更多|有沒有(?:新|更多)消息|剛才.{0,5}查得怎麼樣|"
                    r"(?:新聞|消息).{0,6}(?:後續|進展|更新)|more news|any updates?|that story", re.I)
EN = re.compile(r"英文|英語|\benglish\b", re.I)
SEARCH = re.compile(r"上網|網路上|搜尋|幫我查|查一下|查一查|今日|今天.*(?:天氣|新聞|股價)|最新|"
                    r"\b(?:look up|search (?:for|the web)|latest|today's (?:news|weather)|current (?:price|weather))\b", re.I)
COMPACT = re.compile(r"[\W_]+")
UNCLEAR_GAP_SECONDS = 5
PUNCT = re.compile(r"[。！？!?；;\n]|\.(?=\s)")
NAMED_CHATTER = re.compile(
    r"^(?!小[廣光]同學)(?:(?:請問|你好)[，,\s]*)?(?:"
    r"(?:[\u3400-\u9fff]{1,3}(?:先生|小姐|女士|同學|老師)|爸爸|媽媽|阿公|阿嬤|老公|老婆)\s*[,，、:：]"
    r"|(?:爸|媽)(?:\s*[,，、:：]|(?=[我你妳他她先等要就媽爸]))"
    r"|(?:(?:hi|hey|dear)\s+)?(?:Mr|Mrs|Ms|Dr)\.?\s+\w+\s*[,，、:：]"
    r"|(?:Mom|Mum|Dad)\s*[,，、:：])", re.I)
DIRECT_REQUEST = re.compile(r"^(?:請問|請你|麻煩你|可以請你|能不能請你|幫我(?:查|搜尋)|"
                            r"(?:could you|can you|would you|please (?:tell|help|explain|look up))\b)", re.I)
MODES = ("wake", "semantic", "direct")
# MMS Min Nan and Yue VITS ship a single speaker id (male-sounding).
SINGLE_SPEAKER_LANGS = frozenset({"nan", "yue"})
VOICE_LOCK_NOTICE = {
    "nan": "台語本機模型只有男聲，已先改成男聲。",
    "yue": "廣東話本機模型只有單一聲線，已先改成男聲。",
}
AUDIO_TAIL_SECONDS = .26
TRIP = {
    "zh": "我會先挑台南。早上逛安平古堡，中午吃牛肉湯，傍晚去漁光島看夕陽，一天剛剛好。",
    "yue": "我會揀西貢。朝早行吓海旁，晏晝食海鮮，黃昏喺碼頭睇日落，幾舒服㗎。",
    "nan": "我會先揀台南。早起去安平古堡，中晝食牛肉湯，下晡去漁光島看日頭落山。",
    "en": "I'd pick Tainan. Start at Anping Fort, try beef soup for lunch, then catch sunset on Yuguang Island.",
}
NO_NEWS = {
    "zh": "目前沒找到可以核實的報導內容，先不亂猜。",
    "yue": "暫時搵唔到可靠嘅報道，我唔亂估喇。",
    "nan": "這馬揣無通證實的報導，我先毋亂猜。",
    "en": "I couldn't verify enough details to give you a reliable update.",
}
NO_QUOTE = {
    "zh": "我沒查到可以確認的股價，先不亂報數字。",
    "yue": "我搵唔到可以確認嘅股價，唔亂報數字。",
    "nan": "我揣無通確認的股價，先毋亂報數字。",
    "en": "I couldn't confirm a stock price, so I won't guess a number.",
}
QUOTE_LOOKUP = {
    "zh": "我查一下我的知識庫看看。",
    "yue": "等我查下知識庫先。",
    "nan": "我查一下知識庫看看。",
    "en": "Let me check my knowledge base.",
}
_WEB_QUOTE = re.compile(
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2}|未上市|沒有公開|not publicly|no public stock",
    re.I,
)


def web_quote_usable(results):
    """True when live search already contains a price or a not-listed statement."""
    blob = " ".join(f"{item.get('title', '')} {item.get('snippet', '')}" for item in results or [])
    return bool(_WEB_QUOTE.search(blob))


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
    """Choose an explicit language request. Mandarin wins when it and another language are both asked for."""
    # A bare language name after the wake word is also a switch:「小廣同學，台語」.
    _, bare = addressed_text(text or "")
    if re.fullmatch(r"(?:請)?(?:台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話)(?:模式)?[。！!？?\s]*", bare):
        return "nan"
    if re.fullmatch(r"(?:請)?(?:廣東話|粵語|廣州話)[。！!？?\s]*", bare):
        return "yue"
    if re.fullmatch(r"(?:請)?(?:中文|國語|普通話|華語)[。！!？?\s]*", bare):
        return "zh"
    if re.fullmatch(r"(?:請)?(?:英文|英語)[。！!？?\s]*", bare):
        return "en"
    verb = bool(SWITCH_VERB.search(text)) or bool(re.search(r"會.{0,4}(?:說|講)?.{0,4}(?:台語|臺語|台灣話|臺灣話|閩南)", text))
    if not verb:
        return None
    rest = REFUSE_LANG.sub("", text)
    if ZH.search(rest):
        return "zh"
    if EN.search(rest):
        return "en"
    if YUE.search(rest):
        return "yue"
    if NAN.search(rest):
        return "nan"
    if REFUSE_YUE.search(text) or REFUSE_NAN.search(text):
        return "zh"
    return None


def states_fact(text):
    return bool(introduction(text) or friend_name(text) or WHO.search(text) or ASK_FRIEND.search(text))


def wants_stop(text):
    compact = COMPACT.sub("", text)
    return bool(compact) and len(compact) <= 16 and bool(STOP.fullmatch(compact))


def wants_media_stop(text):
    """During a song or news clip, only these stop phrases cut playback."""
    compact = COMPACT.sub("", text or "").lower()
    phrases = (
        "請停止", "停止", "停下", "暫停", "請關掉", "請關掉音樂",
        "stop", "pleasestop",
        "pleaseturnoffthemusic", "pleaseturnoffmusic", "turnoffthemusic", "turnoffmusic",
    )
    if compact in phrases:
        return True
    # A short lead-in is fine: 「嗯請停止」. 「不要講了」 must not cut the clip.
    if not compact or len(compact) > 24 or "不要" in compact or compact.startswith("別"):
        return False
    return any(compact.endswith(phrase) for phrase in phrases)


def strip_latex(text):
    """Turn LaTeX fragments into spoken Chinese / plain text for UI and TTS."""
    if not text:
        return text
    text = re.sub(r"\$\$([^$]+)\$\$", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\\\[(.*?)\\\]", r"\1", text, flags=re.S)
    text = re.sub(r"\\\((.*?)\\\)", r"\1", text, flags=re.S)

    def spoken_frac(match):
        num, den = match.group(1), match.group(2)
        num = re.sub(r"\^2", "的平方", num)
        den = re.sub(r"\^2", "的平方", den)
        return f"{den}分之{num}"

    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", spoken_frac, text)
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"根號\1", text)
    text = re.sub(r"\\(?:left|right|cdot|times|div|pm|mp|leq|geq|neq|approx|cdotp)\b\s*", "", text)
    text = re.sub(r"\\[a-zA-Z]+\s*", "", text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    text = re.sub(r"\^2\b", "的平方", text)
    text = re.sub(r"\^=?", "的", text)
    text = re.sub(r"_\{?([0-9]+)\}?", r"下標\1", text)
    text = text.replace("\ufffd", "")
    return " ".join(text.split())


def normalize_units(text):
    """Convert clear numeric+unit pairs only; never rewrite algebra letters like g, a, b."""
    if not text:
        return text
    # Prefer longer units first. Require a digit immediately before optional space.
    text = re.sub(r"(?<=\d)\s*[Kk][Mm]\b", "公里", text)
    text = re.sub(r"(?<=\d)\s*[Cc][Mm]\b", "公分", text)
    text = re.sub(r"(?<=\d)\s*[Kk][Gg]\b", "公斤", text)
    text = re.sub(r"(?<=\d)\s*[Mm](?![a-zA-Z/])", "公尺", text)
    text = re.sub(r"(?<=\d)\s*米(?!尺)", "公尺", text)
    text = text.replace("籐", "公尺").replace("藤", "公尺")
    return text


def is_noise_input(text):
    """True for keyboard mash / filler / punctuation-only typed noise."""
    raw = (text or "").strip()
    if not raw:
        return True
    compact = COMPACT.sub("", raw)
    if not compact:
        return True
    if re.fullmatch(r"[.。…?？!！,~～、，\s]+", raw):
        return True
    if re.fullmatch(r"(?:嗯+|呃+|那個+|嗯那個|呃那個)+", compact):
        return True
    # Short real replies like「kpop」「yeah」must not look like mash.
    if re.fullmatch(r"[a-zA-Z]{4,}", compact) and not re.search(
        r"(?:weather|news|music|joke|hello|please|stop|time|clock|help|"
        r"k-?pop|j-?pop|pop|rock|jazz|blues|metal|disco|indie|folk|punk|soul|yeah|okay)",
        compact,
        re.I,
    ):
        lower = compact.lower()
        if re.search(r"asdf|qwer|zxcv|hjkl|yuiop|fghj|asdfghjkl", lower):
            return True
        if re.fullmatch(r"(?:asdf+|qwer+|zxcv+|hjkl+|aaa+|bbb+|test)+", lower):
            return True
        # Low alphabet diversity is only suspicious for longer gibberish.
        if len(compact) >= 6 and len(set(lower)) <= max(3, len(lower) // 4):
            return True
    return False


def mostly_cjk(text):
    """True when a reply is Chinese rather than the requested English."""
    cjk = len(re.findall(r"[\u3400-\u9fff]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    return cjk >= 2 and cjk > latin


def is_followup_only(text):
    compact = COMPACT.sub("", text or "")
    return bool(MORE.fullmatch(compact) or SHORT.fullmatch(compact))


def is_affirmation(text):
    """Yes / 對的 / yeah yes. Punctuation is ignored, so「Yeah, yes.」still counts."""
    compact = COMPACT.sub("", text or "")
    return bool(re.fullmatch(
        r"(?:對的?|對[啊呀]|是的?|是[啊呀]|沒錯的?|好的?|好[啊呀]|要|可以|"
        r"(?:yes|yeah|yep|yup|ok|okay|sure|right|correct)+)",
        compact, flags=re.I,
    ))


def agrees_to_play(text):
    """Yes, ok, or「請播」after「要不要播」. A different song title is not agreement."""
    compact = COMPACT.sub("", text or "")
    compact = re.sub(r"^(?:呃|嗯|恩|啊|欸|那個)+", "", compact)
    compact = re.sub(r"(?:啊|呀|吧|喔|哦|嗎|呢|了)+$", "", compact)
    if not compact:
        return False
    if YES.fullmatch(compact) or is_affirmation(compact):
        return True
    if re.fullmatch(r"(?:歐克|噢克|喔克|歐了|行|好滴|嗯好|恩好)", compact):
        return True
    rest = re.sub(
        r"^(?:好的?|好[呀啊喔哦]|要|可以|行|對的?|是的?|yes|yeah|yep|ok|okay|sure|歐克|噢克|喔克)+",
        "",
        compact,
        flags=re.I,
    )
    rest = re.sub(r"^(?:請|幫我|麻煩|你|妳|現在|馬上|就|快點?)*", "", rest)
    return bool(re.fullmatch(r"(?:播放|播|放|聽)(?:這首|那首|一下|音樂|歌曲|歌)?", rest))


def is_confirmation_question(text):
    return bool(re.search(r"did you mean|do you mean|mean to ask|是不是|對不對|要不要|你是指|你是說", text or "", re.I))


def confirmed_weather_place(question):
    """City named in a confirmation question, such as weather in Taipei."""
    if not is_confirmation_question(question):
        return ""
    match = re.search(r"weather\s+in\s+([A-Za-z][A-Za-z .'-]{1,24})", question or "", re.I)
    if match:
        return match.group(1).strip(" .?？")
    match = re.search(r"([\u3400-\u9fff]{2,8})的?天氣", question or "")
    return match.group(1) if match else ""


def _taipei_now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Asia/Taipei"))


def clock_reply(lang="zh"):
    now = _taipei_now()
    hour = now.hour
    minute = now.minute
    if lang == "en":
        return now.strftime("It's %I:%M %p in Taipei.").replace(" 0", " ", 1)
    period = "凌晨" if hour < 5 else "早上" if hour < 12 else "中午" if hour < 14 else "下午" if hour < 18 else "晚上"
    h12 = hour if 1 <= hour <= 12 else (12 if hour in (0, 12) else hour - 12)
    if lang == "yue":
        return f"而家係{period}{h12}點{minute}分。" if minute else f"而家係{period}{h12}點正。"
    if lang == "nan":
        return f"這馬是{period}{h12}點{minute}分。" if minute else f"這馬是{period}{h12}點正。"
    if minute == 0:
        return f"現在是{period}{h12}點整。"
    return f"現在是{period}{h12}點{minute}分。"


_WEEKDAYS = {
    "zh": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "yue": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "nan": ("拜一", "拜二", "拜三", "拜四", "拜五", "拜六", "禮拜"),
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
}


_RELATIVE_DAY = (
    (3, re.compile(r"大後天|大后天")),
    (2, re.compile(r"後天|后天|day after tomorrow", re.I)),
    (1, re.compile(r"明天|明日|聽日|tomorrow", re.I)),
    (-2, re.compile(r"前天|前日|day before yesterday", re.I)),
    (-1, re.compile(r"昨天|昨日|尋日|yesterday", re.I)),
)
_DAY_NAME = {
    0: "今天", 1: "明天", 2: "後天", 3: "大後天", -1: "昨天", -2: "前天",
}
_DAY_NAME_EN = {
    0: "Today", 1: "Tomorrow", 2: "The day after tomorrow", 3: "In three days",
    -1: "Yesterday", -2: "The day before yesterday",
}


def _calendar_offset(text):
    raw = text or ""
    for offset, pattern in _RELATIVE_DAY:
        if pattern.search(raw):
            return offset
    return 0


def calendar_reply(text, lang="zh"):
    """Answer weekday / calendar-date questions from the system clock (Asia/Taipei)."""
    from datetime import timedelta
    offset = _calendar_offset(text)
    now = _taipei_now() + timedelta(days=offset)
    weekday = _WEEKDAYS.get(lang, _WEEKDAYS["zh"])[now.weekday()]
    want_weekday = bool(re.search(r"星期幾|禮拜幾|星期几|禮拜几|what day|day of the week", text or "", re.I))
    want_date = bool(re.search(r"幾月幾號|几月几号|幾號|几号|什麼日子|什么日子|日期|what(?:'s| is) (?:the )?date", text or "", re.I))
    if lang == "en":
        label = _DAY_NAME_EN[offset]
        if want_weekday and not want_date:
            return f"{label} is {weekday}."
        if want_date and not want_weekday:
            return f"{label} is {now.strftime('%B')} {now.day}."
        return f"{label} is {weekday}, {now.strftime('%B')} {now.day}."
    label = _DAY_NAME[offset]
    link = "係" if lang == "yue" else "是"
    if lang == "nan" and offset == 0:
        label = "今仔日"
    date_line = f"{now.month}月{now.day}號"
    if want_weekday and not want_date:
        return f"{label}{link}{weekday}。"
    if want_date and not want_weekday:
        return f"{label}{link}{date_line}。"
    return f"{label}{link}{weekday}，{date_line}。"


def strip_language_request(text):
    """Remove language-switch phrasing so the remaining question can still be answered."""
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(
        r"\b(?:please\s+)?(?:reply|answer|respond|speak|switch|change)(?:\s+to|\s+in)?\s+(?:traditional\s+)?(?:english|mandarin|chinese|cantonese|taiwanese|hokkien)\b",
        " ",
        cleaned,
        flags=re.I,
    )
    # Allow discourse +「再」before the switch verb:「那你再講回中文，然後請問…」
    cleaned = re.sub(
        r"(?:那你|那麼|那|請你|請|麻煩|可以)?"
        r"(?:再)?"
        r"(?:講回|改回|換回|切回|改成|換成|切成|改做|換做|切做|轉做|改用|換用|講返|說回|用|講|說|轉|換|改|切)"
        r"(?:回|成|成用|做|返)?"
        r"(?:廣東話|粵語|廣州話|普通話|國語|中文|華文|華語|英文|英語|台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|"
        r"(?:in|speak|use|switch to)\s+(?:Mandarin|Chinese|English|Cantonese|Taiwanese|Hokkien))",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"(?:然後|接著|並且|而且|跟我)", " ", cleaned)
    cleaned = re.sub(r"(?:請問|問一下|告訴我)", " ", cleaned)
    cleaned = re.sub(r"^(?:那你|那麼|那|你)+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，,。.!！？?、")
    return cleaned


NOISE_REPLY = {
    "zh": "我沒聽清楚，可以再說一次嗎？",
    "yue": "我聽唔清楚，可唔可以再講一次？",
    "nan": "我聽無清楚，會當閣講一遍無？",
    "en": "I didn't catch that. Could you say it again?",
}
CAPABILITIES = {
    "zh": "我可以幫你查天氣、聽新聞、播音樂、講笑話，也可以陪你聊天或回答問題。",
    "yue": "我可以幫你查天氣、聽新聞、播音樂、講笑話，亦可以陪你傾偈同答問題。",
    "nan": "我會當共你查天氣、聽新聞、播音樂、講笑話，嘛會當陪你開講佮回答問題。",
    "en": "I can check the weather, play news or music, tell a joke, and chat with you.",
}
NOT_PLAYING = {
    "zh": "目前沒有在播音樂喔。",
    "yue": "而家冇播緊音樂喔。",
    "nan": "這馬無咧播音樂喔。",
    "en": "Nothing is playing right now.",
}
TW_HISTORY = re.compile(
    r"台灣(?:的)?歷史|臺灣(?:的)?歷史|介紹台灣|介紹臺灣|台灣故事|臺灣故事|"
    r"(?:taiwan(?:'s)? history)|history of taiwan",
    re.I,
)
CLOCK_ASK = re.compile(
    r"(?:現在|目前).{0,4}(?:幾點|什麼時候|時間)|幾點了|現在時間|"
    r"what(?:'s| is) the time|what time is it|current time",
    re.I,
)
DATE_ASK = re.compile(
    r"星期幾|禮拜幾|星期几|禮拜几|幾月幾號|几月几号|幾號|几号|什麼日子|什么日子|今天日期|今日日期|"
    r"(?:今天|今日|而家).{0,4}(?:星期|禮拜|日期)|"
    r"what day(?: is it)?|day of the week|what(?:'s| is) (?:the )?date|what(?:'s| is) today(?:'s)? date",
    re.I,
)
CAPS_ASK = re.compile(
    r"(?:你可以|你會|你能).{0,6}(?:做什麼|做些什麼|幹嘛|幹什麼)|有什麼功能|"
    r"what can you (?:do|help)|your (?:skills|capabilities|functions)",
    re.I,
)
MEDIA_STOP_ASK = re.compile(
    r"(?:停止|停下|別再|不要).{0,6}(?:播放|播歌|音樂|歌曲)|停止播放|"
    r"(?:stop|pause).{0,8}(?:music|playback|playing|song)",
    re.I,
)
IDIOM_ASK = re.compile(r"(?:用|以)[「『\"']?([^」』\"'\s]{2,8})[」』\"']?(?:來)?造(?:一個)?句子")
SIMPLIFY_ASK = re.compile(
    r"(?:再)?(?:講|說).{0,4}(?:簡單|清楚)|簡單一點|再說一次|什麼意思|什麼意思|"
    r"(?:say|explain).{0,12}(?:simpler|again|mean)",
    re.I,
)
TAIPEI_101 = re.compile(r"台北\s*101|臺北\s*101|台北一零一|臺北一零一|taipei\s*101", re.I)


def polish(line, lang):
    """Clean a spoken chunk: no LaTeX, fix units, avoid trailing 哦/喔, don't double-punctuate."""
    if not line:
        return line
    cleaned = normalize_units(strip_latex(line)).strip()
    if lang == "zh":
        cleaned = re.sub(r"[哦喔噢]+[～~\s。！!]*$", "", cleaned).strip()
        if not cleaned:
            return "好的。"
        # Chunk may already end with ，： etc. from split_phrase — do not append another 。
        if cleaned[-1] not in "。！!？?…～~；;：:，、,":
            cleaned += "。"
    return cleaned


def switch_only(text):
    _, text = addressed_text(text or "")
    rest = strip_language_request(text)
    rest = re.sub(
        r"請|麻煩|幫我|我|你|妳|以後|接下來|現在|可以|能不能|可不可以|不要|別再|別|唔好|唔該|唔使|停止|再|"
        r"回答|回覆|切換到|切換|改成|廣東話|廣州話|普通話|國語|中文|英文|英語|粵語|會|"
        r"台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話|"
        r"用|講|說|轉|換|改|切|返|回|來|聽|模式|要|"
        r"廣東話|粵語|廣州話|中文|國語|普通話|華語|英文|英語|"
        r"台語|臺語|台魚|臺魚|台文|台灣話|臺灣話|台灣語|臺灣語|閩南語|閩南話|閩南|河洛話|"
        r"mandarin|english|cantonese|taiwanese|hokkien|minnan|min nan|traditional|speak|switch|change|use|reply|answer|respond|please|in|做|吧|啊|呀|嗎|呢|了|喔|啦|好嗎|一下|"
        r"那|然後|接著|並且|而且|跟我|問一下|告訴我|請問|到|至|為|個|給|聽|\bto\b",
        "", rest, flags=re.I)
    return not COMPACT.sub("", rest)


_SWITCH_BACKREF = re.compile(
    r"剛才|剛剛|之前的?問題|上一題|頭先|再(?:說|講|答|回)(?:一次)?|那個問題|這個問題|"
    r"\b(?:again|that question|the last|previous question|same question)\b",
    re.I,
)


def switch_question(text):
    """A new question spoken together with a language switch.

    Empty when the user only changed language, or only pointed back at the
    question that was just answered. That must not be asked again.
    """
    if not text or not requested_language(text) or switch_only(text):
        return ""
    _, text = addressed_text(text)
    rest = strip_language_request(text).strip(" ，,。.!！？?、")
    if not rest or is_followup_only(rest):
        return ""
    if _SWITCH_BACKREF.search(rest):
        topic = _SWITCH_BACKREF.sub("", rest)
        topic = re.sub(r"回答|問題|一下|那個|這個|請|幫我|的", "", topic)
        if len(COMPACT.sub("", topic)) < 2:
            return ""
    if len(COMPACT.sub("", rest)) < 2:
        return ""
    return rest


async def _ack_switch_then_reply(session, text, voice, lang, style, speed):
    """Say the language changed. Answer only a new question in the same sentence."""
    await session.say(voice, lang, "switch")
    remainder = switch_question(text)
    if remainder:
        # fresh=True: do not reuse the question that was already answered.
        await session.reply(remainder, voice, lang, style, speed, fresh=True)


_LEAD_FILLER = re.compile(
    r"^(?:(?:呃|嗯|恩|啊|欸|诶|哦|喔|噢|唔|唉|哈)+[\s，,。.!！、:：？?]*)+"
)
# A clipped first wake: the microphone opened mid-word, so only the tail arrived.
PARTIAL_WAKE = re.compile(
    r"^(?:小[廣光]|曉[廣光]|[廣光]同[學鞋雪靴]|同[學鞋雪靴]|xiao[\s-]*guang)"
    r"[\s，,。.!！、:：？?]*",
    re.I,
)


def addressed_text(text, *, first=False):
    """Wake phrase at the start. `first` also accepts a clipped name on a new call."""
    raw = text or ""
    softened = _LEAD_FILLER.sub("", raw.strip())
    match = WAKE.match(softened)
    if not match and first:
        match = PARTIAL_WAKE.match(softened)
    if not match:
        return False, raw
    return True, softened[match.end():].strip()


# STT homophones heard in the 2026-12-16 voice test. Each fix is gated on
# context so ordinary sentences keep their words:「微達」only becomes「輝達」
# and "space act" only becomes SpaceX (SPCX) next to stock talk, and
# 「蓋成中文」only becomes「改成中文」in switch-command
# position (utterance start / after a clause break, optional 請/幫我/我要…,
# and nothing but a particle, 回答/模式, a clause break or the end after the
# language name) —「蓋成中文學校」or「招牌蓋成中文」stay untouched.
_STOCK_CONTEXT = re.compile(
    r"股價|股票|股市|報價|市值|收盤|開盤|漲|跌|\bnvda\b|\bnvidia\b|stock|share price|ticker|market cap", re.I)
# "SpaceX" misheard as "space act"/"spaceact". ASCII-letter lookarounds (not
# \b, which fails between Latin and CJK) allow「space act股價」while keeping
# "workspace act" and "space action" intact.
_SPACE_ACT = re.compile(r"(?<![A-Za-z])space[\s\-_]*acts?(?![A-Za-z])", re.I)
_COMMAND_HEAD = r"(^|[，,、：:\s])((?:請你|請|麻煩你|麻煩|幫我|我要|我想|那你|那|再|然後|你|妳)?)\s*"
_SWITCH_TAIL = (
    r"(?=$|[。！!？?\s]*$|[，,、；;：:]|(?:回答|回覆|模式)"
    r"|(?:吧|啊|呀|喔|啦|好嗎)(?:[。！!？?\s]|$))"
)
_TAIWANESE_MISHEARD = re.compile(
    _COMMAND_HEAD + r"(?:竊[臺台][宇語魚]|切[臺台]宇)" + _SWITCH_TAIL)
_GAI_SWITCH = re.compile(
    _COMMAND_HEAD + r"蓋成(中文|國語|普通話|華語|英文|英語|台語|臺語|廣東話|粵語)" + _SWITCH_TAIL)


def correct_homophones(text):
    """Fix known STT homophones in a spoken utterance, context permitting."""
    if not text:
        return text
    if _STOCK_CONTEXT.search(text):
        # (?!到) keeps a name arriving somewhere (「微達到機場」) intact.
        text = re.sub(r"微達(?!到)", "輝達", text)
        text = _SPACE_ACT.sub("SpaceX", text)
    text = _TAIWANESE_MISHEARD.sub(r"\1\2切台語", text)
    text = _GAI_SWITCH.sub(r"\1\2改成\3", text)
    return text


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


_DIALECT_MARKERS = {
    "yue": re.compile(r"喺|嘅|唔|咗|佢|我哋|冇|咩|邊度|而家|係|同你|傾偈|搵|俾|啲"),
    "nan": re.compile(r"這馬|今仔日|無|欲|會當|佇|咧|佮|阮|伊|閣|毋|袂|啥物|佗|真|嘛|著"),
}
_MANDARIN_MARKERS = re.compile(r"的|了|是在|不是|沒有|什麼|怎麼|可以|現在|今天|我們|你想|我可以|幫你")


def looks_like_mandarin(text, lang):
    """True when a yue/nan model reply slipped back into Mandarin."""
    if lang not in _DIALECT_MARKERS or not text:
        return False
    return bool(_MANDARIN_MARKERS.search(text)) and not _DIALECT_MARKERS[lang].search(text)


class Conversation:
    def __init__(self, socket, speech, brain, voice, *, vad=None, prefs=None, memory=None, knowledge=None):
        self.socket, self.speech, self.brain = socket, speech, brain
        self.preferred_voice = voice if voice in ("male", "female") else "female"
        self.voice, self.language = self.preferred_voice, "zh"
        self.style, self.speed, self.mode = "polite", 1.0, "wake"
        self.output_rate = 24000
        self.announced_rate = 24000
        self.vad = vad if vad is not None else new_vad()
        self.state = ""
        self.muted = (prefs or {}).get("muted") is True
        self.memory = memory or Memory()
        self.knowledge = knowledge if knowledge is not None else Knowledge()
        self.music = CommandAgent(RUNTIME_DIR / "music")
        self.orchestra = Orchestra(self)
        self.offline_preface = ""
        self.fetch = None
        self.pending_offer = None
        self.armed = None
        self.seeking_music = False
        self.christmas_played = False
        self.joke_at = None
        self.offering = False
        self.redownloaded = False
        self.closed = False
        self.watchers = set()
        self.lines = []
        self.sleeping = self.memory.get("paused") == "1"
        self.research = None
        self.extra = []
        self.digest = None
        self.news_query = ""
        self.news_waiting = False
        self.latest_question = ""
        self.last_assistant = ""
        self.confirmed_reply = ""
        self.answer_hold = 0.
        self.answered_held = False
        self.hold_floor = False
        self.floor_hold = False
        self.ptt = None
        self.ptt_pcm = bytearray()
        self.ptt_return = False
        self.ptt_wait = None
        self.listen_stop = False
        self.dropping = False
        self.stop_check = None
        self._stop_audio = None
        self.yielded = False
        self.last_yield_at = 0.
        self.echo_until = 0.
        self._retired = set()
        self.use_fillers = True
        self.woken_once = False
        self.offered = False
        self.more_until = 0.
        self.audio_until = 0.
        self.profile = Profile()
        self.last_unclear = 0.
        self._last_answered_key = ""
        self._last_answered_at = 0.
        self._last_audio_key = b""
        self._last_audio_at = 0.
        self.recent = {}
        self.active_until = 0.
        self.in_speech = False
        self.history = []
        self.pending_history = []
        self.task = None
        self.epoch = 0
        self.output_generation = 0
        self.suppress_output = False
        self.output_pending = False
        self.output_finished = False
        self.last_endpoint = 0.
        self.first_audio = False
        self.first_answer = False
        self.metrics = {}
        self.configure(prefs or {})
        self.announced_rate = self.output_rate
        if (prefs or {}).get("language") in ("en", "yue", "nan"):
            self.language = prefs["language"]
        if self.language in SINGLE_SPEAKER_LANGS:
            self.voice = "male"

    def configure(self, data):
        if data.get("voice") in ("male", "female"):
            self.preferred_voice = data["voice"]
            self.voice = "male" if self.language in SINGLE_SPEAKER_LANGS else self.preferred_voice
        if isinstance(data.get("style"), str) and data["style"] in STYLES:
            self.style = data["style"]
        speed = data.get("speed")
        if type(speed) in (float, int) and .75 <= speed <= 1.4:
            self.speed = speed
        if data.get("mode") in MODES and data["mode"] != self.mode:
            self.mode = data["mode"]
        if isinstance(data.get("fillers"), bool):
            self.use_fillers = data["fillers"]
        rate = data.get("rate")
        if rate in (16000, 24000, "16000", "24000"):
            self.output_rate = int(rate)
        # Single-speaker TTS cannot honour female yet; keep the preference for zh/en.
        if self.language in SINGLE_SPEAKER_LANGS:
            self.voice = "male"

    async def adopt_language(self, lang, *, remind=False):
        """Switch reply language; for nan/yue force male and optionally warn once."""
        previous = self.language
        self.language = lang
        locked = lang in SINGLE_SPEAKER_LANGS
        effective = "male" if locked else self.preferred_voice
        changed_voice = self.voice != effective
        self.voice = effective
        if changed_voice:
            await self.emit("voice", value=effective)
        if remind and locked and (previous != lang or changed_voice):
            await self.emit("notice", text=VOICE_LOCK_NOTICE[lang], kind="info")
        return changed_voice

    def active(self):
        return time.monotonic() < self.active_until

    def _duplicate_turn(self, text):
        """Same sentence re-delivered within seconds (VAD/recognition restart) is one turn."""
        key = COMPACT.sub("", text or "").lower()
        if requested_language(text or ""):
            # Repeating a switch command must re-apply/ack it, never be swallowed.
            self._last_answered_key, self._last_answered_at = key, time.monotonic()
            return False
        if len(key) < 4 or re.search(r"再|又|again|another|more", text or "", re.I):
            # 「再講一個笑話」is an intentional repeat, not a re-delivery.
            self._last_answered_key, self._last_answered_at = key, time.monotonic()
            return False
        now = time.monotonic()
        if key == self._last_answered_key and now - self._last_answered_at < 8:
            return True
        self._last_answered_key, self._last_answered_at = key, now
        return False

    async def emit(self, typ, **data):
        payload = {"type": typ, **data}
        if typ == "clear":
            self.lines.clear()
        elif typ in ("user", "assistant") and data.get("text"):
            self.lines.append({"type": typ, "text": data["text"], "turn": data.get("turn")})
            del self.lines[:-40]
        try:
            await self.socket.send_json(payload)
        finally:
            if typ in {"state", "user", "assistant", "sources", "attention", "notice", "clear", "download"}:
                await self._mirror(payload)

    async def add_watcher(self, socket):
        """Second device follows status and text only. It cannot steer this call."""
        if self.closed:
            with contextlib.suppress(Exception):
                await socket.send_json({"type": "watch_ended"})
            return
        self.watchers.add(socket)
        await socket.send_json({
            "type": "watching",
            "state": self.state or "standby",
            "lines": [dict(line) for line in self.lines],
        })

    async def _mirror(self, payload):
        dead = []
        for socket in list(self.watchers):
            try:
                await socket.send_json(payload)
            except Exception:
                dead.append(socket)
        for socket in dead:
            self.watchers.discard(socket)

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

    async def show_floor(self, hold):
        """Tell the phone to stop uploading the mic while a clip is playing."""
        hold = bool(hold)
        if hold == self.floor_hold:
            return
        self.floor_hold = hold
        self.listen_stop = False
        if hold and hasattr(self.vad, "reset"):
            self.vad.reset()
        await self.emit("floor", hold=hold)

    def _drain_vad(self):
        """Drop audio that was heard but not yet turned into a question."""
        vad = self.vad
        if hasattr(vad, "reset"):
            vad.reset()
        while hasattr(vad, "empty") and hasattr(vad, "pop") and not vad.empty():
            vad.pop()

    async def _cancel_jobs(self):
        """Stop every in-flight turn, download, lookup and research task."""
        jobs = []
        if self.stop_check and not self.stop_check.done():
            self.stop_check.cancel()
            jobs.append(self.stop_check)
        self.stop_check = None
        if self.research and not self.research.done():
            self.research.cancel()
            jobs.append(self.research)
        self.research = None
        if self.fetch and not self.fetch.done():
            self.fetch.cancel()
            jobs.append(self.fetch)
        self.fetch = None
        if self.task and not self.task.done():
            self.task.cancel()
            jobs.append(self.task)
        self.task = None
        jobs.extend(self.orchestra.cancel())
        for job in jobs:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job

    def _forget_turn_state(self):
        """Drop unfinished questions so the next utterance is not answered as a follow-up."""
        self.in_speech = False
        self.yielded = False
        self.pending_history = []
        self.history.clear()
        self.latest_question = ""
        self.last_assistant = ""
        self.confirmed_reply = ""
        self.armed = None
        self.pending_offer = None
        self.offering = False
        self.seeking_music = False
        self.christmas_played = False
        self.extra = []
        self.digest = None
        self.news_query = ""
        self.news_waiting = False
        self.offered = False
        self.hold_floor = False
        self.output_pending = self.output_finished = False
        self.audio_until = 0.
        self.echo_until = 0.
        self.answer_hold = 0.
        self._drain_vad()

    async def release(self):
        """Halt or end-call: free every running job, then be ready to hear a new utterance."""
        self.dropping = True
        self.suppress_output = True
        self.output_generation += 1
        self.epoch += 1
        self._forget_turn_state()
        await self._cancel_jobs()
        recycle = getattr(self.speech, "recycle_workers", None)
        if recycle:
            recycle()
        await self.show_floor(False)
        self._cancel_ptt_wait()
        self.output_generation += 1
        await self.emit("clear", turn=self.epoch)
        await self.emit("download", phase="hide", percent=0, label="", kind="")
        self.suppress_output = False

    async def quiet_stop(self):
        """Stop the current reply and any thinking, and forget queued speech."""
        self.dropping = True
        self.in_speech = False
        self.yielded = False
        self.pending_history = []
        self.latest_question = ""
        self.pending_offer = None
        self._drain_vad()
        await self._cancel_jobs()
        await self.interrupt()

    def _retire(self, task):
        """Keep a cancelled task alive until it stops, without blocking the caller."""
        if task is None or task.done():
            return
        self._retired.add(task)

        def _done(done):
            self._retired.discard(done)
            if done.cancelled():
                return
            done.exception()

        task.add_done_callback(_done)

    async def _stop_tasks(self, tasks, *, wait):
        pending = []
        for task in tasks:
            if task is None or task.done():
                continue
            task.cancel()
            pending.append(task)
        if wait:
            for task in pending:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        else:
            for task in pending:
                self._retire(task)

    async def interrupt(self, *, drain=True, wait=True):
        """Cancel the in-flight reply. drain=False keeps the utterance that just barged in.

        Bump the output generation before and after cancellation so a sentence that
        was already queued cannot speak on the new turn. wait=False lets microphone
        frames keep moving while the cancelled reply unwinds.
        """
        was_playing = self.hold_floor or self.floor_hold
        self.suppress_output = True
        self.output_generation += 1
        self.epoch += 1
        self.audio_until = 0.
        self.hold_floor = False
        await self.show_floor(False)
        self.output_pending = self.output_finished = False
        self.pending_history = []
        if drain:
            self._drain_vad()
        current = self.task
        self.task = None
        background = [current]
        if self.research and not self.research.done():
            background.append(self.research)
        self.research = None
        if self.fetch and not self.fetch.done():
            background.append(self.fetch)
        self.fetch = None
        self.pending_offer = None
        background.extend(self.orchestra.cancel())
        await self._stop_tasks(background, wait=wait)
        self.output_generation += 1
        await self.emit("clear", turn=self.epoch)
        self.suppress_output = False
        if was_playing:
            await self.emit("download", phase="hide", percent=0, label="", kind="")

    def _cancel_ptt_wait(self):
        wait = self.ptt_wait
        self.ptt_wait = None
        if wait and not wait.done():
            wait.cancel()

    async def _open_ptt_record(self, lead):
        try:
            if lead > 0:
                await asyncio.sleep(lead)
        except asyncio.CancelledError:
            return
        if self.ptt != "cue":
            return
        self.ptt = "record"
        await self.emit("ptt", phase="record")

    def _take_ptt_audio(self, payload):
        if self.ptt != "record" or not isinstance(payload, str):
            return
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception:
            return
        if len(raw) % 2:
            raw = raw[:-1]
        room = INPUT_RATE * PTT_MAX_SECONDS * 2 - len(self.ptt_pcm)
        if room <= 0 or not raw:
            return
        self.ptt_pcm.extend(raw[:room])

    async def begin_ptt(self):
        """Stop speech, news, and music, then play the held-talk cue and a low tone."""
        self.ptt = "cue"
        self.ptt_pcm = bytearray()
        self.ptt_return = False
        await self.quiet_stop()
        self.dropping = False
        # The cue is not the answer. Skip the latency sample that would otherwise
        # measure from a call that has not heard a question yet.
        self.first_audio = True
        await self.emit("ptt", phase="hold")
        await self.say(self.voice, self.language, "ptt_stop", answer=False)
        await self.emit("ptt", phase="tone")
        await self.play(prompt_tone(self.speech.rate))
        self._cancel_ptt_wait()
        lead = self.audio_until - time.monotonic() - PTT_LEAD
        self.ptt_wait = asyncio.create_task(self._open_ptt_record(lead))

    async def finish_ptt(self):
        """Ack the held audio, then answer it as an addressed turn."""
        if self.ptt is None:
            return
        self._cancel_ptt_wait()
        raw = bytes(self.ptt_pcm)
        self.ptt = None
        self.ptt_pcm = bytearray()
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768 if raw else np.zeros(0, np.float32)
        if samples.size < int(INPUT_RATE * 0.25):
            self.output_pending = self.output_finished = False
            await self.emit("notice", text="這次沒有收到聲音，已回到一般聆聽。", kind="info")
            await self.emit("ptt", phase="idle")
            await self.idle()
            return
        await self.say(self.voice, self.language, "ptt_ack", answer=False)
        loop = asyncio.get_running_loop()
        recognition = await loop.run_in_executor(self.speech.asr_pool, self.speech.recognize, samples)
        text = correct_homophones((recognition.text or "")[:400]).strip()
        if not text:
            self.output_pending = self.output_finished = False
            await self.emit("notice", text="這次沒有聽清楚，已回到一般聆聽。", kind="info")
            await self.emit("ptt", phase="idle")
            await self.idle()
            return
        self.woken_once = True
        self.sleeping = False
        self.ptt_return = True
        self.active_until = time.monotonic() + WINDOW_SECONDS
        await self.answer_text(text)
        if not self.output_pending:
            self.ptt_return = False
            await self.emit("ptt", phase="idle")

    async def control(self, data):
        typ = data.get("type")
        if typ == "voice" and data.get("value") in ("male", "female"):
            self.preferred_voice = data["value"]
            if self.language in SINGLE_SPEAKER_LANGS and data["value"] != "male":
                self.voice = "male"
                await self.emit("voice", value="male")
                await self.emit("notice", text=VOICE_LOCK_NOTICE[self.language], kind="info")
            else:
                self.voice = data["value"]
                await self.emit("voice", value=self.voice)
        elif typ == "settings":
            self.configure(data)
            await self.emit("applied", style=self.style, speed=self.speed, mode=self.mode,
                            voice=self.voice, fillers=self.use_fillers, rate=self.output_rate)
            if self.language in SINGLE_SPEAKER_LANGS:
                await self.emit("voice", value="male")
            if self.state in ("ready", "standby"):
                await self.idle()
                await self.attention("paused" if self.sleeping else self.mode)
        elif typ == "plan":
            await self.orchestra.handle(data)
        elif typ == "ping" and type(data.get("id")) is int:
            await self.emit("pong", id=data["id"])
        elif typ == "mute" and isinstance(data.get("value"), bool):
            self.in_speech = False
            if hasattr(self.vad, "reset"):
                self.vad.reset()
            if self.hold_floor:
                self.listen_stop = not data["value"]
                return
            self.muted = data["value"]
            if self.muted:
                await self.interrupt()
                self.active_until = 0.
                await self.idle()
            else:
                await self.idle()
        elif typ == "halt":
            await self.release()
            self.dropping = False
            self._cancel_ptt_wait()
            self.ptt = None
            self.ptt_pcm = bytearray()
            self.active_until = time.monotonic() + WINDOW_SECONDS
            await self.idle()
        elif typ == "ptt":
            phase = data.get("phase")
            if phase == "down":
                await self.begin_ptt()
            elif phase == "chunk":
                self._take_ptt_audio(data.get("audio"))
            elif phase == "up":
                await self.finish_ptt()
        elif typ == "end":
            await self.release()
            self.memory.wipe()
            self.woken_once = False
            self.sleeping = False
            self.dropping = False
            await self.emit("forgotten")
        elif typ == "unstable":
            await self.quiet_stop()
            self.dropping = True
            self.active_until = time.monotonic() + WINDOW_SECONDS
            await self.emit("begin", turn=self.epoch, language=self.language)
            await self.say(self.voice, self.language, "unstable")
            if self.output_pending:
                await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
            self.dropping = False
        elif typ == "llm" and isinstance(data.get("value"), str):
            await self._switch_llm(data["value"])
        elif typ == "text" and isinstance(data.get("text"), str):
            text = " ".join(data["text"].split())[:400]
            if text:
                await self.quiet_stop()
                self.dropping = False
                self.task = asyncio.create_task(self.answer_text(text))
        elif typ == "played" and data.get("turn") == self.epoch and self.output_finished:
            self.output_pending = self.output_finished = False
            self.hold_floor = False
            await self.show_floor(False)
            if self.pending_history:
                self.memory.save(*(m["content"] for m in self.pending_history))
            self.history = [*self.history, *self.pending_history][-10:]
            self.pending_history = []
            self.active_until = time.monotonic() + WINDOW_SECONDS
            await self.idle()
            await self.maybe_offer()
            if self.ptt_return:
                self.ptt_return = False
                await self.emit("ptt", phase="idle")

    async def frame(self, pcm):
        if self.dropping or self.ptt:
            return
        # A song or news clip must not be transcribed. That path shows「思考中」and stalls playback.
        if self.hold_floor and not self.listen_stop:
            return
        if self.muted:
            return
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.vad.accept_waveform(audio)
        detected = self.vad.is_speech_detected()
        if detected and not self.in_speech:
            speaking = self.output_pending or (self.task and not self.task.done())
            # Stop playback as soon as the user talks. Do not also speak「好」:
            # that canned line was a second response to the same interruption.
            # Keep the VAD buffer so the utterance that cut in is still answered.
            if speaking and not self.hold_floor:
                if self.output_pending:
                    self.active_until = time.monotonic() + WINDOW_SECONDS
                await self.interrupt(drain=False, wait=False)
        self.in_speech = detected
        while not self.vad.empty():
            samples = self.vad.front.samples.copy()
            self.vad.pop()
            # A stop phrase said after「說停止」must not be discarded as speaker echo.
            if time.monotonic() < self.echo_until and not (self.hold_floor and self.listen_stop):
                continue
            if self.hold_floor:
                if self.listen_stop:
                    self._stop_audio = samples
                    if not (self.stop_check and not self.stop_check.done()):
                        self.stop_check = asyncio.create_task(self._watch_stop())
                continue
            await self.begin_utterance(samples)
        if not detected and self.state == "ready" and not self.active() and self.mode != "direct":
            await self.idle()
            await self.attention(self.mode)

    async def begin_utterance(self, samples):
        """One completed utterance, one epoch, one task. Older work is cancelled first."""
        audio_key = hashlib.sha1(samples.tobytes()).digest() if hasattr(samples, "tobytes") else b""
        now = time.monotonic()
        if audio_key and audio_key == self._last_audio_key and now - self._last_audio_at < 8:
            return
        self._last_audio_key, self._last_audio_at = audio_key, now
        previous = self.task if self.task and not self.task.done() else None
        if previous is not None:
            previous.cancel()
            self._retire(previous)
        self.epoch += 1
        self.output_pending = False
        self.output_finished = False
        self.yielded = False
        self.last_endpoint = time.monotonic()
        self.first_audio = False
        self.first_answer = False
        self.metrics = {"stage": "stt", "queue": 1 + self.orchestra.running}
        self.task = asyncio.create_task(self.turn(samples))

    async def _switch_llm(self, model_id):
        """Speak one full line, then swap the local model without leaving old audio queued."""
        from llm_switch import switch_model
        await self.quiet_stop()
        self.dropping = True
        try:
            await self.emit("begin", turn=self.epoch, language=self.language)
            await self.say(self.voice, self.language, "switch_model")
            if self.output_pending:
                await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)

            async def emit(**payload):
                if not self.closed:
                    await self.emit("llm", **payload)

            async def run():
                try:
                    await switch_model(model_id, emit)
                finally:
                    self.dropping = False

            asyncio.create_task(run())
        except Exception:
            self.dropping = False
            raise

    async def play(self, raw, *, answer=False, pace=False, src_rate=None):
        if not raw or self.suppress_output:
            return
        src = int(src_rate or self.speech.rate)
        rate = int(self.output_rate)
        if src != rate:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
            if samples.size:
                positions = np.arange(round(samples.size * rate / src))
                samples = np.interp(positions * src / rate, np.arange(samples.size), samples)
                raw = np.clip(samples, -32768, 32767).astype("<i2").tobytes()
        if self.announced_rate != rate:
            self.announced_rate = rate
            await self.emit("rate", value=rate)
        generation = self.output_generation
        if not pace:
            self.audio_until = max(time.monotonic(), self.audio_until) + len(raw) / (2 * rate)
        if not self.first_audio:
            self.first_audio = True
            LOG.info("endpoint→first audio %.0f ms", (time.monotonic() - self.last_endpoint) * 1000)
            buffered = max(0, round((self.audio_until - time.monotonic()) * 1000))
            await self.perf(
                first_audio=millis(self.last_endpoint),
                buffer=buffered,
                stage="playback",
                queue=1 + self.orchestra.running,
            )
        if answer and not self.first_answer:
            self.first_answer = True
            LOG.info("endpoint→first answer %.0f ms", (time.monotonic() - self.last_endpoint) * 1000)
            await self.perf(answer=millis(self.last_endpoint))
        self.output_pending = True
        await self.status("speaking")
        prefix = struct.pack("<I", self.epoch)
        epoch = self.epoch
        step = rate * 2 if pace else 8192
        offset = 0
        while offset < len(raw):
            if self.epoch != epoch or self.output_generation != generation or self.suppress_output:
                return
            if pace and self.audio_until - time.monotonic() > 12:
                await asyncio.sleep(self.audio_until - time.monotonic() - 12)
                if self.epoch != epoch:
                    return
            chunk = raw[offset:offset + step]
            offset += len(chunk)
            if pace:
                self.audio_until = max(time.monotonic(), self.audio_until) + len(chunk) / (2 * rate)
            await self.socket.send_bytes(prefix + chunk)

    def pick(self, voice, lang, kind):
        """Random pre-rendered clip that never repeats the previous one."""
        clips = self.speech.clips[voice, lang, kind]
        index = random.randrange(len(clips))
        if len(clips) > 1 and index == self.recent.get(kind):
            index = (index + 1 + random.randrange(len(clips) - 1)) % len(clips)
        self.recent[kind] = index
        return clips[index]

    async def say(self, voice, lang, kind, *, answer=True):
        """Speak a canned reply and show its text as the answer."""
        clip = self.pick(voice, lang, kind)
        await self.emit("assistant", turn=self.epoch, text=convert(clip.text, "zh-tw"))
        await self.play(clip.pcm, answer=answer)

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

    async def cue_wait(self, voice, lang, style):
        """One waiting sentence when 語助詞 is on. Off stays quiet until the answer."""
        if self.use_fillers and not self.first_audio:
            await self.play(self.pick(voice, lang, f"filler:{style}").pcm)

    async def with_cues(self, work, voice, lang, style):
        """Optionally play one short filler while real work is still pending.

        Default is on. At most one opener, then the answer — never stack
        two「好／好的」back-to-back from a broken wait loop.
        """
        future = asyncio.ensure_future(work)
        try:
            if not self.use_fillers:
                return await future
            # One short opener only. A second「嗯／好」after it is what makes the reply feel cut in half.
            if not self.first_audio:
                try:
                    return await asyncio.wait_for(asyncio.shield(future), timeout=max(0.05, FILLER_SECONDS))
                except asyncio.TimeoutError:
                    await self.play(self.pick(voice, lang, f"filler:{style}").pcm)
            return await future
        finally:
            if not future.done():
                future.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await future

    async def _watch_stop(self):
        """Keep the newest utterance. A slow lyric transcript must not drop 「請停止」."""
        while self.hold_floor and self.listen_stop:
            samples = self._stop_audio
            self._stop_audio = None
            if samples is None:
                return
            await self.consider_stop(samples)

    async def consider_stop(self, samples):
        """During news or a joke, only an explicit stop cuts the audio."""
        if not self.hold_floor:
            return
        # The clip keeps playing. Use the latest part, where the stop phrase was said.
        tail = int(INPUT_RATE * 2.5)
        if getattr(samples, "size", 0) > tail:
            samples = samples[-tail:]
        loop = asyncio.get_running_loop()
        try:
            recognition = await loop.run_in_executor(self.speech.asr_pool, self.speech.recognize, samples)
        except Exception:
            LOG.exception("Stop check failed")
            return
        _, text = addressed_text((recognition.text or "")[:200])
        if not self.hold_floor or not wants_media_stop(text):
            return
        self.hold_floor = False
        await self.interrupt()
        await self.say(self.voice, self.language, "stop")
        await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
        self.output_finished = True
        await self.emit("end_audio", turn=self.epoch)

    def command_lang(self, text, lang):
        # The selected reply language wins; a Mandarin command must not flip
        # a Taiwanese/Cantonese session back to Mandarin.
        return lang

    def launch_fetch(self, plan, speak, kind):
        """Download in a background task. It must outlive this spoken turn."""
        if self.fetch and not self.fetch.done():
            self.fetch.cancel()
        self.fetch = asyncio.create_task(self._background(plan, speak, kind))

    def _music_picks(self, text):
        picker = getattr(self.knowledge, "music_picks", None)
        if not picker:
            return []
        return picker(text, limit=3) or []

    def _news_picks(self):
        picker = getattr(self.knowledge, "news_picks", None)
        if not picker:
            return []
        return picker(limit=3) or []

    async def _background(self, plan, speak, kind):
        track = None
        searching, fetching = {
            "news": ("正在搜尋新聞影片", "正在下載新聞"),
            "music": ("正在搜尋歌曲", "正在下載音樂"),
        }[kind if kind == "news" else "music"]
        loop = asyncio.get_running_loop()
        await self._download_ui("search", 0, searching, kind)

        def on_progress(percent):
            asyncio.run_coroutine_threadsafe(
                self._download_ui("download", percent, f"{fetching} {int(percent)}%", kind), loop)

        fallback = False
        for attempt in range(2):
            try:
                if kind == "news":
                    track = await asyncio.to_thread(self.music.find_breaking, on_progress)
                    fallback = False
                    if not track:
                        picks = self._news_picks()
                        if picks and hasattr(self.music, "find_known"):
                            track = await asyncio.to_thread(self.music.find_known, picks, on_progress)
                            fallback = bool(track)
                elif plan.get("skill") == "title" and plan.get("query") != "kpop official audio":
                    # The named song or genre (Christmas, a title) is searched as asked.
                    # Only an actual miss may use a catalog row that matches this request.
                    track = await asyncio.to_thread(self.music.find_title, plan["query"], on_progress)
                    if plan.get("switch") and track and "all i want" in str(track.get("title") or "").casefold():
                        track = await asyncio.to_thread(
                            self.music.find_title, "Wham Last Christmas official audio", on_progress)
                    fallback = False
                    if not track:
                        picks = self._music_picks(plan.get("query") or "")
                        if picks and hasattr(self.music, "find_known"):
                            track = await asyncio.to_thread(self.music.find_known, picks, on_progress)
                            fallback = bool(track)
                else:
                    picks = self._music_picks(plan.get("query") or "kpop")
                    track = None
                    if picks and hasattr(self.music, "find_known"):
                        track = await asyncio.to_thread(self.music.find_known, picks, on_progress)
                    if not track:
                        track = await asyncio.to_thread(self.music.find_popular, on_progress)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception("Background download failed")
                track = None
            if track or self.closed or attempt:
                break
            await asyncio.sleep(1.5)
        if self.closed:
            return
        await self._download_ui("done" if track else "error", 100 if track else 0,
                                "下載完成" if track else "下載沒有完成", kind)
        self.pending_offer = {
            "kind": kind, "track": track, "lang": speak, "fallback": bool(fallback and track),
            "announce": "found" if plan.get("switch") and track else "",
        }
        await self.maybe_offer()

    async def _download_ui(self, phase, percent, label, kind):
        await self.emit("download", phase=phase, percent=round(percent), label=label, kind=kind)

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
                self.arm(offer)
                if offer.get("announce") == "found":
                    await self.say(self.voice, offer["lang"], "music_found")
                else:
                    if offer.get("fallback"):
                        await self.say(self.voice, offer["lang"], "music_library")
                    await self.say(self.voice, offer["lang"], "music_ready")
            if self.output_pending:
                await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
        finally:
            self.offering = False

    def arm(self, offer):
        self.armed = {"track": offer["track"], "hold": offer["kind"] == "news"}

    def armed_media(self):
        item = self.armed or {}
        if isinstance(item, dict) and "track" in item and "hold" in item:
            return item["track"], bool(item["hold"])
        return item, False

    def take_offer(self):
        if self.offering or not self.pending_offer:
            return None
        offer = self.pending_offer
        self.pending_offer = None
        return offer

    def next_joke(self, lang):
        pool = JOKES.get(lang) or JOKES["zh"]
        choices = [index for index in range(len(pool)) if index != self.joke_at]
        self.joke_at = random.choice(choices or [0])
        return pool[self.joke_at]

    async def _speak_live(self, text, voice, speed, lang, *, answer=True):
        """Synthesize one live line at the selected rate. 24 kHz skips the downsample."""
        raw = await asyncio.get_running_loop().run_in_executor(
            self.speech.tts_pool, self.speech.synth, text, voice, speed, lang, self.output_rate)
        await self.play(raw, answer=answer, src_rate=self.output_rate)

    async def speak_joke(self, voice, lang, speed):
        self.hold_floor = True
        await self.show_floor(True)
        cached = self.knowledge.offline_answer("講個笑話", lang, kind="joke")
        text = ""
        if cached and cached.get("quick"):
            # Drop the offline preface when the live mic path still works; keep only the joke body.
            text = re.sub(r"^因為.*?版本。", "", cached["quick"]).strip()
            # Keep joke language aligned with the user (skip English dad-jokes in zh/yue/nan).
            if lang != "en" and re.search(r"[A-Za-z]{8,}", text) and not re.search(r"[\u3400-\u9fff]", text):
                text = ""
        if not text:
            text = self.next_joke(lang)
        await self.emit("assistant", turn=self.epoch, text=text)
        await self._speak_live(text, voice, speed, lang)

    async def remind_download(self, voice):
        """If a download finished during conversation, say so before this answer."""
        offer = self.take_offer()
        if not offer:
            return
        if not offer["track"]:
            await self.say(voice, offer["lang"], "news_miss" if offer["kind"] == "news" else "music_miss")
            return
        self.arm(offer)
        if offer["kind"] == "news":
            line = {"zh": "新聞下載好了，要現在播嗎？", "yue": "新聞下載好咗，而家播唔播？",
                    "nan": "新聞下載好矣，這馬愛播無？",
                    "en": "The news clip is ready. Should I play it?"}[offer["lang"]]
            await self.emit("assistant", turn=self.epoch, text=line)
            await self._speak_live(line, voice, 1.0, offer["lang"])
            return
        if offer.get("announce") == "found":
            await self.say(voice, offer["lang"], "music_found")
        else:
            if offer.get("fallback"):
                await self.say(voice, offer["lang"], "music_library")
            await self.say(voice, offer["lang"], "music_ready")

    async def play_media(self, track, lang, *, hold, label=None):
        """Play a clip without letting speaker bleed stop it. `hold` trims news to a minute."""
        self.hold_floor = True
        if hasattr(self.vad, "reset"):
            self.vad.reset()
        await self.show_floor(True)
        name = re.split(r"\s*(?:\(|\[|\||–|—|\bofficial\b)", str(track.get("title") or ""), maxsplit=1, flags=re.I)[0]
        name = name.strip(" -–—") or "這首歌"
        if re.search(r"[A-Za-z]", name) and not re.search(r"[\u3400-\u9fff]", name):
            # Keep English titles on word boundaries for the spoken label.
            if len(name) > 28:
                cut = name[:28].rsplit(" ", 1)[0] or name[:28]
                name = cut.rstrip(" ,.;:") + "…"
        else:
            name = name[:32]
        if label:
            await self.say(self.voice, lang, label)
        spoken = {"zh": f"播放{name}。", "yue": f"而家播{name}。", "nan": f"播{name}。", "en": f"Playing {name}."}[lang]
        await self.emit("assistant", turn=self.epoch, text=spoken)
        await self._speak_live(spoken, self.voice, 1.0, lang)
        start, seconds = (8, 52) if hold else (0, 300)
        kind_name = "news" if hold else "music"
        step = 15
        cursor = 0
        self.music.playback_rate = self.output_rate
        upcoming = asyncio.create_task(asyncio.to_thread(
            self.music.render, track, start=start, seconds=min(step, seconds)))
        try:
            while cursor < seconds:
                piece = await upcoming
                if not piece:
                    upcoming = None
                    if cursor == 0:
                        self.hold_floor = False
                        await self.show_floor(False)
                        if self.redownloaded:
                            await self.say(self.voice, lang, "news_miss" if hold else "music_miss")
                            return
                        self.redownloaded = True
                        forget = getattr(self.music, "forget", None)
                        if forget:
                            forget(track)
                        await self.say(self.voice, lang, "news_fetch" if hold else "music_fetch")
                        self.launch_fetch(
                            {"skill": "news"} if hold else {"skill": "title", "query": track.get("title", "")},
                            lang, kind_name)
                    return
                ask = min(step, seconds - cursor)
                cursor += ask
                upcoming = asyncio.create_task(asyncio.to_thread(
                    self.music.render, track, start=start + cursor, seconds=min(step, seconds - cursor)
                )) if cursor < seconds else None
                await self._download_ui("download", min(99, round(cursor / seconds * 100)),
                                        f"正在播放 {name}", kind_name)
                await self.play(piece, answer=True, pace=True, src_rate=self.output_rate)
                if len(piece) < self.output_rate * ask * 2 * 0.6:
                    break
        finally:
            if upcoming:
                upcoming.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await upcoming
        self.redownloaded = False
        await self._download_ui("done", 100, "播放完成", kind_name)
        self.pending_history = [{"role": "user", "content": spoken}, {"role": "assistant", "content": spoken}]

    async def perform_music(self, text, plan, voice, lang):
        """Play a saved skill now, or hand a first download to the background agent."""
        self.hold_floor = False
        speak = self.command_lang(text, lang)
        if plan["skill"] == "news":
            await self.say(voice, speak, "news_fetch")
            self.launch_fetch(plan, speak, "news")
            return
        if plan["skill"] == "christmas":
            await self._play_christmas(plan, voice, speak)
            return
        if plan["skill"] == "saved":
            picker = getattr(self.music, "choose_kpop", None)
            track = picker() if picker else self.music.choose()
        else:
            track = self.music.cached(plan["query"])
        if track:
            await self.play_media(track, speak, hold=False)
            return
        await self.say(voice, speak, "music_fetch")
        self.launch_fetch(plan, speak, "music")

    async def _play_christmas(self, plan, voice, speak):
        """Play the saved All I Want clip now. Another song is searched, then waited for."""
        if plan.get("switch"):
            self.seeking_music = True
            self.christmas_played = True
            await self.say(voice, speak, "music_seek")
            self.launch_fetch(
                {"skill": "title", "query": plan.get("query") or "christmas songs official audio", "switch": True},
                speak, "music")
            return
        first = getattr(self.music, "christmas_first", lambda: None)()
        if first:
            self.christmas_played = True
            self.seeking_music = False
            await self.say(voice, speak, "music_found")
            await self.play_media(first, speak, hold=False)
            return
        self.seeking_music = True
        await self.say(voice, speak, "music_seek")
        self.launch_fetch(
            {"skill": "title", "query": plan.get("query") or "christmas songs official audio"},
            speak, "music")

    async def reply(self, text, voice, lang, style, speed, *, fresh=False):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=3)
        results = None
        research_query = None
        self.offline_preface = ""
        quick = self.memory.quick(text, lang)
        # 「Yes」「Yeah, yes.」「對的」answers the question just asked. Do not ask it again.
        if not self.armed and is_affirmation(text) and is_confirmation_question(self.last_assistant):
            place_name = confirmed_weather_place(self.last_assistant)
            if place_name:
                text = f"weather in {place_name}"
                quick = None
            else:
                self.confirmed_reply = self.last_assistant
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
        plan_ack = await self.orchestra.start(text)
        if plan_ack:
            quick = plan_ack
            kind = None
        if is_noise_input(text):
            quick = NOISE_REPLY[lang]
            kind = None
            await self.emit("assistant", turn=self.epoch, text=quick)
            await self._speak_live(quick, voice, speed, lang)
            return
        compact = COMPACT.sub("", text)
        # A language switch must not pull the question that was just answered.
        previous = "" if fresh else self.latest_question
        short = False if fresh else is_followup_only(text)
        # Only carry the previous question into memory/LLM for explicit follow-ups.
        if short and previous:
            focus = previous
        else:
            self.latest_question = text
            focus = text
        follow = self.news_query and (
            (self.news_waiting and MORE.fullmatch(compact))
            or UPDATE.search(text) or (NEWS.search(text) and topic and news_topic(text).lower() == topic.lower()))
        kind = ("news" if WHY_MOVE.search(text) else "quote" if STOCK.search(text) else "news" if NEWS.search(text) or follow
                else "travel" if TRAVEL.search(text) else "search" if SEARCH.search(text) else None)
        if quick:
            kind = None
        place = weather_place(text)
        when = weather_when(text)
        # 「那東京呢？」only — never treat date/time/weekday questions as a city follow-up.
        if (
            not place
            and previous
            and (weather_intent(previous) or weather_place(previous))
            and not DATE_ASK.search(text)
            and not CLOCK_ASK.search(text)
            and not weather_intent(text)
        ):
            frag = re.sub(r"^(?:那|那麼|换|換|那裡|那里)", "", text.strip())
            frag = re.sub(r"[嗎呢啊呀？?\s]+$", "", frag).strip()
            frag = re.sub(r"^[呃嗯啊欸那個]+", "", frag)
            if frag and len(frag) <= 8 and not re.search(r"新聞|音樂|笑話|播歌|播放|知道|日期|星期|禮拜", frag):
                place = weather_place(f"{frag}的天氣") or (
                    frag if re.fullmatch(r"[\u3400-\u9fffA-Za-z .'-]{2,8}", frag) else ""
                )
        if (weather_intent(text) or place) and not DATE_ASK.search(text) and not CLOCK_ASK.search(text):
            if place and re.search(r"新聞|音樂|笑話|幾月|幾號|星期|禮拜", place):
                place = ""
            if place:
                kind = "weather"
        compact_answer = COMPACT.sub("", text)
        if MEDIA_STOP_ASK.search(text) and not self.hold_floor and not self.floor_hold:
            line = NOT_PLAYING[lang]
            await self.emit("assistant", turn=self.epoch, text=line)
            await self._speak_live(line, voice, speed, lang)
            return
        if self.armed and NO.fullmatch(compact_answer):
            self.armed = None
            await self.say(voice, self.command_lang(text, lang), "music_skip")
            return
        plan = self.music.interpret(text)
        if plan is None and self.christmas_played and re.search(r"換一?首|換別|另一首|下一首", text or ""):
            plan = {"skill": "christmas", "switch": True, "query": "christmas songs official audio"}
        wants_saved = agrees_to_play(text) or (plan and plan.get("skill") == "saved")
        # A Christmas search is still running or ready. 「請播放音樂」plays that song, not a random one.
        if wants_saved and self.seeking_music and not self.armed:
            if self.fetch and not self.fetch.done():
                await self.say(voice, self.command_lang(text, lang), "music_seek")
                return
            offer = self.take_offer()
            if offer and offer.get("track"):
                self.seeking_music = False
                await self.say(voice, offer.get("lang") or self.command_lang(text, lang), "music_found")
                await self.play_media(offer["track"], offer.get("lang") or self.command_lang(text, lang), hold=False)
                return
            await self.say(voice, self.command_lang(text, lang), "music_seek")
            return
        # 「找到歌了，要播嗎？」之後，ok / 請播 / 請播音樂都播剛才那首，不要再搜一次。
        if self.armed and wants_saved:
            self.seeking_music = False
            track, hold = self.armed_media()
            self.armed = None
            await self.play_media(track, self.command_lang(text, lang), hold=hold)
            return
        if plan:
            self.armed = None
            await self.perform_music(text, plan, voice, lang)
            return
        await self.remind_download(voice)
        if CLOCK_ASK.search(text) and not DATE_ASK.search(text):
            quick = clock_reply(lang)
            kind = None
        if DATE_ASK.search(text):
            quick = calendar_reply(text, lang)
            kind = None
        if CAPS_ASK.search(text):
            quick = CAPABILITIES[lang]
            kind = None
        if TAIPEI_101.search(text) and re.search(r"高|多高|幾層|height|tall", text, re.I):
            quick = {"zh": "臺北101大約高508公尺。", "yue": "臺北101大約高508公尺。",
                     "nan": "臺北101大約懸508公尺。", "en": "Taipei 101 is about 508 meters tall."}[lang]
            kind = None
        if TW_HISTORY.search(text) or (kind is None and re.search(r"很長的故事|講一個故事", text)):
            cached = self.knowledge.offline_answer("台灣歷史", lang, kind="travel")
            if cached and cached.get("quick"):
                quick = cached["quick"]
            else:
                quick = {
                    "zh": "台灣歷史很豐富：原住民族在此生活數千年，後來有荷西時期、明鄭、清治、日治，到二次大戰後的中華民國政府遷台，以及解嚴後的民主發展。若要某個朝代或時期，可以再說細一點。",
                    "yue": "台灣歷史好豐富：有原住民族、荷西、明鄭、清治、日治，同戰後嘅發展同民主化。想聽邊段可以再講。",
                    "nan": "台灣歷史真豐富：有原住民族、荷西、明鄭、清治、日治，佮戰後的發展佮民主化。想聽佗一段閣講。",
                    "en": "Taiwan's history includes Indigenous peoples, Dutch and Spanish periods, Ming Zheng, Qing rule, Japanese rule, the postwar ROC government, and democratization after martial law. Ask if you want a specific era.",
                }[lang]
            kind = None
        if KNOWLEDGE_VERSION.search(text):
            quick = self.knowledge.version_line(lang)
            kind = None
        if JOKE_ASK.search(text):
            await self.speak_joke(voice, lang, speed)
            return
        movie_line = self.knowledge.movie_speech(text, lang)
        movie_trending = bool(re.search(
            r"(?:最火紅|最紅|最熱門|最賣座|票房最高|熱門).{0,6}(?:電影|片)|"
            r"(?:電影|片).{0,6}(?:最火紅|最紅|最熱門|最賣座|票房最高)|"
            r"\b(?:most popular|hottest|top[- ]grossing|biggest) (?:movie|film)\b",
            text or "", re.I))
        if movie_trending and not movie_line and not quick:
            # No cache line names an actual movie: search the web, and if that
            # fails say so with today's date instead of inventing a title.
            if getattr(self.brain, "search_url", ""):
                kind = "search"
            else:
                today = time.strftime("%Y-%m-%d")
                quick = {
                    "zh": f"我今天（{today}）上網查不到目前最火紅的電影，不敢亂猜片名。",
                    "yue": f"我今日（{today}）上網查唔到而家最紅嘅電影，唔敢亂估戲名。",
                    "nan": f"我今仔日（{today}）上網揣無這馬上紅的電影，毋敢烏白猜片名。",
                    "en": f"I could not find today's ({today}) most popular movie online, so I will not guess a title.",
                }[lang]
                kind = None
        if movie_line:
            quick = movie_line
            kind = None
            results = [{
                "title": "知識庫電影",
                "url": "knowledge://movie",
                "snippet": movie_line,
            }]
        if MUSIC_ASK.search(text):
            spoken = self.knowledge.music_speech(text, lang) if hasattr(self.knowledge, "music_speech") else ""
            library = [] if spoken else [track for track in self.music.tracks() if track.get("genre") != "news"]
            if spoken:
                quick = spoken
                results = [{"title": "知識庫歌曲", "url": "knowledge://music", "snippet": spoken}]
                kind = None
            elif library:
                titles = "、".join(track["title"][:24] for track in library[:5])
                more = "也可以直接說播 kpop、聖誕歌，或歌名。"
                quick = {
                    "zh": f"現在可以播：{titles}。{more}",
                    "yue": f"而家可以播：{titles}。也可以直接講播 kpop、聖誕歌，或者歌名。",
                    "nan": f"這馬會當播：{titles}。嘛會當直接講播 kpop、聖誕歌，抑是歌名。",
                    "en": f"I can play: {titles}. Or say play kpop, a Christmas song, or a title.",
                }[lang]
                results = [{"title": track["title"], "url": f"local://music/{track['id']}"} for track in library[:5]]
                kind = None
            else:
                cached = self.knowledge.offline_answer(text, lang, kind="music")
                if cached and cached.get("quick"):
                    quick = cached["quick"]
                    results = cached.get("results") or []
                    kind = None
                else:
                    quick = {
                        "zh": "曲庫還在準備，跟我說播 kpop、聖誕歌，或歌名，我去找。",
                        "yue": "歌庫仲準備緊，你講播 kpop、聖誕歌，或者歌名，我幫你搵。",
                        "nan": "歌庫猶佇準備，你講播 kpop、聖誕歌，抑是歌名，我去揣。",
                        "en": "The library is still warming up. Say play kpop, a Christmas song, or a title.",
                    }[lang]
                    kind = None
        if SIMPLIFY_ASK.search(text) and self.history:
            last = next((m["content"] for m in reversed(self.history) if m.get("role") == "assistant"), "")
            if last:
                quick = last[:120] + ("…" if len(last) > 120 else "")
                kind = None
                results = None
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
        elif kind == "weather":
            place = place or weather_place(text)
            when = when or weather_when(text)
            await self.status("searching")
            await self.cue_wait(voice, lang, style)
            info = None
            try:
                info = await self.with_cues(self.brain.weather(place, lang, when=when), voice, lang, style)
            except Offline as exc:
                LOG.warning("Live lookup unavailable (%s)", exc)
                cached = self.knowledge.offline_answer(text, lang, kind="weather", place=place)
                if cached and cached.get("quick"):
                    quick = cached["quick"]
                    results = cached.get("results") or []
                else:
                    await self.say(voice, lang, "offline")
                    return
            if info:
                quick = weather_report(info, lang)
                results = [{"title": f"{place}天氣", "url": "https://open-meteo.com/"}]
            elif not quick:
                quick = {"zh": f"我沒查到{place}的天氣。", "yue": f"我搵唔到{place}嘅天氣。",
                         "nan": f"我揣無{place}的天氣。",
                         "en": f"I couldn't find the weather for {place}."}[lang]
        elif kind in ("news", "quote") or (kind == "search" and self.brain.search_url):
            query = stock_query(text) if kind == "quote" else (self.news_query if follow else text)
            if kind == "news" and WHY_MOVE.search(text) and previous and len(COMPACT.sub("", text)) <= 8:
                query = f"{previous} {text}"
            if kind == "news":
                await self.stop_research()
            await self.status("searching")
            lookup_started = time.monotonic()
            await self.cue_wait(voice, lang, style)
            try:
                results = await self.with_cues(self.brain.lookup(kind, query, lang), voice, lang, style)
            except Offline as exc:
                # Log only the exception type: HTTP errors can contain the spoken query.
                LOG.warning("Live lookup unavailable (%s)", exc)
                await self.perf(search=millis(lookup_started))
                if kind == "quote":
                    results = []
                    cached = None
                else:
                    cached = self.knowledge.offline_answer(query, lang, kind=kind)
                if kind == "quote":
                    pass
                elif cached:
                    results = cached.get("results") or []
                    if cached.get("quick"):
                        quick = cached["quick"]
                    else:
                        self.offline_preface = cached.get("preface") or ""
                        if cached.get("kind"):
                            kind = cached["kind"]
                else:
                    await self.say(voice, lang, "offline")
                    return
            await self.perf(search=millis(lookup_started))
            if kind == "news" and results and not self.offline_preface:
                self.news_query = query
                self.more_until = time.monotonic() + 600
                research_query = query
            if kind == "quote" and not web_quote_usable(results):
                spoken = self.knowledge.quote_speech(text, lang)
                if spoken:
                    quick = QUOTE_LOOKUP[lang] + spoken
                    results = [{
                        "title": "知識庫股價",
                        "url": "knowledge://quote",
                        "snippet": spoken,
                    }]
        elif kind == "search":
            results = []
        if movie_trending and kind == "search" and not results and not quick:
            today = time.strftime("%Y-%m-%d")
            quick = {
                "zh": f"我今天（{today}）上網查不到目前最火紅的電影，不敢亂猜片名。",
                "yue": f"我今日（{today}）上網查唔到而家最紅嘅電影，唔敢亂估戲名。",
                "nan": f"我今仔日（{today}）上網揣無這馬上紅的電影，毋敢烏白猜片名。",
                "en": f"I could not find today's ({today}) most popular movie online, so I will not guess a title.",
            }[lang]
        elif kind == "travel" and not quick:
            cached = self.knowledge.offline_answer(text, lang, kind="travel")
            # Travel turns do not call the live web; enrich the LLM with the cached itinerary.
            if cached and cached.get("results"):
                results = cached["results"]
        coffee = self.knowledge.coffee_reply(text, lang) if hasattr(self.knowledge, "coffee_reply") else ""
        if coffee:
            quick = coffee
            kind = None
            results = [{
                "title": "拿咖啡",
                "url": "knowledge://script",
                "snippet": coffee,
            }]
        if results:
            await self.emit("sources", turn=self.epoch, items=[
                {"title": item["title"], "url": item["url"]} for item in results])
        elif kind == "news":
            quick = NO_NEWS[lang]
        elif kind == "quote" and not quick:
            quick = NO_QUOTE[lang]
        if not self.output_pending:
            await self.status("thinking")

        async def speak():
            while True:
                line = await self.with_cues(queue.get(), voice, lang, style)
                if line is None:
                    break
                if self.answer_hold and not self.answered_held and not self.use_fillers:
                    self.answered_held = True
                    delay = self.last_endpoint + self.answer_hold - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                started = time.monotonic()
                # Synthesize immediately so the answer can queue behind the opener instead of after a gap.
                raw = await loop.run_in_executor(
                    self.speech.tts_pool, self.speech.synth, line, voice, speed, lang, self.output_rate)
                if raw and not self.first_answer:
                    await self.perf(tts=millis(started))
                await self.play(raw, answer=True, src_rate=self.output_rate)

        # The producer and audio worker run concurrently. Failure or barge-in
        # cancels both the token stream and any queued speech.
        user = {"role": "user", "content": text}
        if self.confirmed_reply:
            confirmed = self.confirmed_reply
            self.confirmed_reply = ""
            user["content"] = (
                "The user said yes. Answer the confirmed request now. Do not ask any question. Request: "
                + confirmed
            )
        elif lang == "en":
            user["content"] = (
                "Reply in spoken English only. Do not use any Chinese characters. "
                f"The user said: {text}"
            )
        elif lang == "yue":
            user["content"] = (
                "用香港口語廣東話回答，唔好用普通話。用戶講：" + text
            )
        elif lang == "nan":
            user["content"] = (
                "用台灣口語台語漢字回答，毋通講普通話。用戶講：" + text
            )
        epoch = self.epoch

        async def generate():
            if quick:
                yield quick
                return
            start = time.monotonic()
            await self.perf(stage="llm", queue=1 + self.orchestra.running)
            recall = None
            if kind != "news":
                recall = {"name": self.memory.get("name"), "turns": [] if fresh else self.memory.recall(focus)}
                await self.perf(retrieval=millis(start))
            first = True
            # Only inject the previous question for explicit follow-ups like「然後呢」.
            prior = previous if short and previous and previous != text else ""
            if lang == "en" and recall and recall.get("turns"):
                recall["turns"] = [turn for turn in recall["turns"] if not mostly_cjk(turn.get("reply", ""))]
            if recall and recall.get("turns"):
                recall["turns"] = [
                    turn for turn in recall["turns"] if not is_confirmation_question(turn.get("reply", ""))
                ]

            async def read_stream():
                async for token in self.brain.stream(
                    [user], lang, results, style=style, kind=kind,
                    today=time.strftime("%Y-%m-%d"), memory=recall, previous=prior,
                    offline_preface=self.offline_preface,
                ):
                    yield token

            source = read_stream()
            if lang in ("en", "yue", "nan") and not quick:
                preview = ""
                async for token in source:
                    preview += token.replace("\ufffd", "")
                    if re.search(r"[.!?。！？]", preview) or len(preview) >= 48:
                        break
                wrong_language = mostly_cjk(preview) if lang == "en" else looks_like_mandarin(preview, lang)
                if wrong_language:
                    user["content"] = {
                        "en": "Answer in English only. No Chinese characters. The user said: " + text,
                        "yue": "頭先答錯語言。而家全程用香港口語廣東話重新回答，唔好用普通話。用戶講：" + text,
                        "nan": "頭先答錯語言。這馬全程用台灣口語台語漢字重新回答，毋通講普通話。用戶講：" + text,
                    }[lang]
                    source = read_stream()
                    preview = ""
                if preview:
                    if first:
                        first = False
                        await self.perf(llm=millis(start), ttft=millis(start), stage="llm")
                    yield preview
            async for token in source:
                if self.epoch != epoch:
                    return
                if first:
                    first = False
                    await self.perf(llm=millis(start), ttft=millis(start), stage="llm")
                # Keep only well-formed Unicode; drop replacement chars from torn multibyte tokens.
                yield token.replace("\ufffd", "")
            usage = getattr(self.brain, "last_usage", None) or {}
            tokens = int(usage.get("completion_tokens") or 0)
            elapsed = max(time.monotonic() - start, 0.001)
            if tokens:
                await self.perf(llm_tokens=tokens, llm_tps=round(tokens / elapsed, 1), llm_total=round(elapsed * 1000))
            self.offline_preface = ""

        answer = ""
        fact = states_fact(text)
        dropped = False
        idiom_match = IDIOM_ASK.search(text)
        idiom_word = idiom_match.group(1) if idiom_match else None
        self.answer_hold = 0 if quick else (ANSWER_HOLD if kind == "news" else 0)
        async with asyncio.TaskGroup() as group:
            group.create_task(speak())
            pending = ""
            async for token in generate():
                if self.epoch != epoch:
                    break
                pending += token
                # Do not split until we have a complete UTF-8 / CJK-safe buffer end.
                if pending.endswith("\ufffd"):
                    continue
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
                        line = {"zh": f"你是{known}。", "yue": f"你係{known}。", "nan": f"你是{known}。",
                                "en": f"You're {known}."}[lang]
                    line = polish(line, lang)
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
                pending = {"zh": "這題我聽到了。", "yue": "呢題我聽到喇。", "nan": "這題我有聽著。",
                           "en": "I heard that."}[lang]
            known = self.memory.get("name")
            if known and pending.strip() and ASKS_NAME.search(pending):
                pending = {"zh": f"你是{known}。", "yue": f"你係{known}。", "nan": f"你是{known}。",
                           "en": f"You're {known}."}[lang]
            if pending.strip():
                pending = polish(pending.strip(), lang)
                answer += pending
                await self.emit("assistant", turn=self.epoch, text=convert(answer.strip(), "zh-tw"))
                await queue.put(pending)
            if idiom_word and answer.strip() and idiom_word not in answer:
                fix = {
                    "zh": f"用「{idiom_word}」造句：做事出了錯要趕緊{idiom_word}，才不會一錯再錯。",
                    "yue": f"用「{idiom_word}」造句：做錯就要快啲{idiom_word}，唔好一錯再錯。",
                    "nan": f"用「{idiom_word}」造句：若出錯著緊{idiom_word}，才袂一錯閣錯。",
                    "en": f'Example with "{idiom_word}": when something goes wrong, {idiom_word} before it gets worse.',
                }[lang]
                answer = fix
                await self.emit("assistant", turn=self.epoch, text=convert(answer, "zh-tw"))
                await queue.put(polish(fix, lang))
            await queue.put(None)
            if research_query:
                self.research = asyncio.create_task(self.deeper(research_query, lang, results))
                self.news_waiting = True
        if answer.strip():
            self.last_assistant = answer.strip()
        if answer.strip() and not forget and not acknowledgment(answer) and not is_confirmation_question(answer):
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

    async def answer_text(self, text):
        """Reply to a typed question, skipping the microphone and wake-word checks."""
        try:
            self.sleeping = False
            self.memory.set("paused", "0")
            self.last_endpoint = time.monotonic()
            self.first_audio = self.first_answer = self.bridged = self.answered_held = False
            self.answer_hold = 0.
            self.audio_until = 0.
            self.metrics = {}
            self.active_until = time.monotonic() + WINDOW_SECONDS
            if self._duplicate_turn(text):
                await self.idle()
                return
            requested = requested_language(text)
            if requested:
                await self.adopt_language(requested, remind=True)
            await self.emit("begin", turn=self.epoch, language=self.language, voice=self.voice)
            # Keep the user's typed characters as-is (do not force 台→臺 in the transcript).
            await self.emit("user", turn=self.epoch, text=text)
            await self.status("thinking")
            style = self.style
            speed = self.speed * STYLES[self.style]["speed"]
            if requested and switch_only(text):
                await self.say(self.voice, self.language, "switch")
            elif requested:
                await _ack_switch_then_reply(self, text, self.voice, self.language, style, speed)
            else:
                await self.reply(text, self.voice, self.language, style, speed)
            if self.output_pending:
                await self.play(bytes(round(self.speech.rate * AUDIO_TAIL_SECONDS) * 2))
                await self.perf(generation=millis(self.last_endpoint))
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
            else:
                await self.idle()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("Typed question failed")
            if self.output_pending:
                self.output_finished = True
                await self.emit("end_audio", turn=self.epoch)
            else:
                await self.idle()
            await self.emit("notice", text="小廣同學剛才沒能回覆，請再說一次。", kind="temporary")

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
            woke, text = addressed_text(recognition.text[:400], first=not self.woken_once)
            if woke:
                self.woken_once = True
            text = correct_homophones(text)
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
                              or TRAVEL.search(text) or DATE_ASK.search(text) or CLOCK_ASK.search(text)
                              or self.news_query and MORE.fullmatch(COMPACT.sub("", text)))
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
            if text and self._duplicate_turn(text):
                await self.idle(away=True)
                return
            if voice.embedding is not None and voice.seconds >= MIN_ENROLL_SECONDS and (
                    self.profile.vector is None or sim is None or sim >= LOW or woke):
                self.profile.update(voice.embedding, voice.db, replace=woke and sim is not None and sim < LOW)
            self.active_until = time.monotonic() + WINDOW_SECONDS
            requested = requested_language(text)
            if requested:
                await self.adopt_language(requested, remind=True)
            await self.emit("begin", turn=self.epoch, language=self.language, voice=self.voice)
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
            style = self.style
            speed = self.speed * STYLES[self.style]["speed"]
            if requested and switch_only(text):
                await self.say(self.voice, self.language, "switch")
            elif requested and text:
                await _ack_switch_then_reply(self, text, self.voice, self.language, style, speed)
            elif text:
                await self.reply(text, self.voice, self.language, style, speed)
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
            await self.emit("notice", text="小廣同學剛才沒能回覆，請再說一次。", kind="temporary")

    async def close(self):
        if self.closed:
            return
        self.closed = True
        watchers = list(self.watchers)
        self.watchers.clear()
        for socket in watchers:
            with contextlib.suppress(Exception):
                await socket.send_json({"type": "watch_ended"})
        self.suppress_output = True
        self._forget_turn_state()
        await self._cancel_jobs()
        recycle = getattr(self.speech, "recycle_workers", None)
        if recycle:
            recycle()
        self.memory.close()
