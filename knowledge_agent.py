#!/usr/bin/env python3
"""Standalone agent that caches weather, news, jokes, travel and tech into the offline RAG store.

Run on Jetson (or any machine with network):

    .venv/bin/python knowledge_agent.py
    .venv/bin/python knowledge_agent.py --once weather news
    KNOWLEDGE_DB=/path/store.sqlite .venv/bin/python knowledge_agent.py

Schedule with systemd timer or cron so 小安 still has fresh facts when the live net fails.
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import os
import re
import shutil
import sys
import urllib.parse
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree.ElementTree import ParseError

import aiohttp
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from zhconv import convert

from knowledge import Knowledge, cached_weather_line, coffee_script_row


LOG = logging.getLogger("knowledge_agent")
ROOT = Path(__file__).resolve().parent
# Wikimedia requires an identifying User-Agent; the aiohttp default gets 403/429 quickly.
HTTP_HEADERS = {
    "User-Agent": "HumanlikeKnowledgeBot/2.0 (offline RAG cache; local demo; +https://github.com/)",
    "Accept": "application/json, application/xml, text/xml, */*",
}

# (display name, geocode query, preferred country substrings)
WEATHER_CITIES = (
    ("台北", "Taipei", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("新北", "New Taipei", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("桃園", "Taoyuan", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("台中", "Taichung", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("台南", "Tainan", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("高雄", "Kaohsiung", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("新竹", "Hsinchu", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("基隆", "Keelung", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("宜蘭", "Yilan", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("花蓮", "Hualien", ("台湾", "台灣", "臺灣", "Taiwan")),
    ("紐約", "New York", ("United States", "USA", "美国", "美國")),
    ("洛杉磯", "Los Angeles", ("United States", "USA", "美国", "美國")),
    ("芝加哥", "Chicago", ("United States", "USA", "美国", "美國")),
    ("舊金山", "San Francisco", ("United States", "USA", "美国", "美國")),
    ("西雅圖", "Seattle", ("United States", "USA", "美国", "美國")),
    ("波士頓", "Boston", ("United States", "USA", "美国", "美國")),
    ("華盛頓", "Washington", ("United States", "USA", "美国", "美國")),
    ("邁阿密", "Miami", ("United States", "USA", "美国", "美國")),
    ("休士頓", "Houston", ("United States", "USA", "美国", "美國")),
    ("香港", "Hong Kong", ("香港", "Hong Kong")),
)

NEWS_FEEDS = (
    ("news", "https://feeds.feedburner.com/rsscna/intworld"),
    ("news", "https://feeds.feedburner.com/rsscna/politics"),
    ("news", "https://news.ltn.com.tw/rss/world.xml"),
    ("news", "https://news.ltn.com.tw/rss/focus.xml"),
    ("news", "https://news.google.com/rss/headlines/section/topic/WORLD?hl=zh-TW&gl=TW&ceid=TW:zh-Hant"),
    ("news", "https://news.google.com/rss?hl=zh-TW&gl=TW&ceid=TW:zh-Hant"),
    ("news", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("tech", "https://www.ithome.com.tw/rss"),
    ("tech", "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=zh-TW&gl=TW&ceid=TW:zh-Hant"),
    ("tech", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
)

MUSIC_QUERIES = (
    "A2O LITE NEON official audio",
    "BLACKPINK official audio",
    "NewJeans official audio",
    "aespa official audio",
    "ILLIT Magnetic official audio",
    "BTS Dynamite official audio",
    "ROSÉ APT official audio",
)
# Titles the voice can still play when a live YouTube search misses. video_id is optional.
SEED_MUSIC = (
    {"title": "NEON", "artist": "A2O LITE", "query": "A2O LITE NEON official audio", "video_id": "KGK2KZOFAPE"},
    {"title": "How You Like That", "artist": "BLACKPINK", "query": "BLACKPINK How You Like That official audio", "video_id": "mIuNiH2MAO8"},
    {"title": "Pink Venom", "artist": "BLACKPINK", "query": "BLACKPINK Pink Venom official audio"},
    {"title": "Shut Down", "artist": "BLACKPINK", "query": "BLACKPINK Shut Down official audio"},
    {"title": "Kill This Love", "artist": "BLACKPINK", "query": "BLACKPINK Kill This Love official audio"},
    {"title": "DDU-DU DDU-DU", "artist": "BLACKPINK", "query": "BLACKPINK DDU-DU DDU-DU official audio"},
    {"title": "Lovesick Girls", "artist": "BLACKPINK", "query": "BLACKPINK Lovesick Girls official audio"},
    {"title": "As If It's Your Last", "artist": "BLACKPINK", "query": "BLACKPINK As If It's Your Last official audio"},
    {"title": "Whistle", "artist": "BLACKPINK", "query": "BLACKPINK Whistle official audio"},
    {"title": "BOOMBAYAH", "artist": "BLACKPINK", "query": "BLACKPINK BOOMBAYAH official audio"},
    {"title": "Playing With Fire", "artist": "BLACKPINK", "query": "BLACKPINK Playing With Fire official audio"},
    {"title": "Dynamite", "artist": "BTS", "query": "BTS Dynamite official audio"},
    {"title": "Butter", "artist": "BTS", "query": "BTS Butter official audio"},
    {"title": "Supernova", "artist": "aespa", "query": "aespa Supernova official audio"},
    {"title": "APT.", "artist": "ROSÉ", "query": "ROSÉ APT official audio"},
    {"title": "Magnetic", "artist": "ILLIT", "query": "ILLIT Magnetic official audio"},
    {"title": "Super Shy", "artist": "NewJeans", "query": "NewJeans Super Shy official audio"},
    {"title": "How Sweet", "artist": "NewJeans", "query": "NewJeans How Sweet official audio"},
    {"title": "All I Want for Christmas Is You", "artist": "Mariah Carey", "query": "Mariah Carey All I Want for Christmas Is You official audio", "video_id": "bXlk2q_kt3I", "genre": "christmas"},
    {"title": "Last Christmas", "artist": "Wham!", "query": "Wham Last Christmas official audio", "video_id": "E8gmARGvPlI", "genre": "christmas"},
    {"title": "It's Beginning to Look a Lot Like Christmas", "artist": "Michael Bublé", "query": "Michael Buble It's Beginning to Look a Lot Like Christmas official audio", "video_id": "QJ5DOWPGxwg", "genre": "christmas"},
    {"title": "Meta apps outage", "artist": "BBC News", "query": "BBC News Meta outage", "video_id": "u56_4WK3CEw", "genre": "news"},
    {"title": "Meta privacy fine", "artist": "BBC News", "query": "BBC News Meta privacy fine", "video_id": "WN8ST2fj1FY", "genre": "news"},
    {"title": "OpenAI delays ChatGPT model", "artist": "BBC News", "query": "BBC News OpenAI ChatGPT model", "video_id": "4McMxLrom2M", "genre": "news"},
)

# (display name, zh.wikipedia title, en.wikipedia title)
TRAVEL_TOPICS = (
    ("台南", "臺南市", "Tainan"),
    ("台北", "臺北市", "Taipei"),
    ("高雄", "高雄市", "Kaohsiung"),
    ("花蓮", "花蓮縣", "Hualien County"),
    ("墾丁", "墾丁國家公園", "Kenting National Park"),
    ("京都", "京都市", "Kyoto"),
    ("沖繩", "沖繩縣", "Okinawa Prefecture"),
)

SEED_JOKES = (
    "企鵝不開心，因為他覺得人生好冷。",
    "數學書很憂鬱，因為它的問題太多了。",
    "魚不敢玩手機，怕被網路釣走。",
    "咖啡去看醫生，醫生說你太濃了，要放鬆一下。",
    "日曆看起來很緊張，因為它的日子所剩不多。",
    "我跟電腦說笑話，它沒笑，說自己還在緩衝。",
    "書去游泳沉下去了，因為裡面裝的知識太重。",
    "鬧鐘很愛現，因為它每天都搶著出風頭。",
    "電梯很有禮貌，因為它總是請人先走。",
    "雲端很健忘，因為它老是掉包。",
    "為什麼時鐘很忙？因為它分秒必爭。",
    "為什麼貓喜歡電腦？因為它想抓滑鼠。",
    "為什麼烏龜跑得慢？因為它把房子背在身上。",
    "為什麼橡皮擦很忙？因為大家都把錯誤交給它。",
    "為什麼火車不會迷路？因為它有軌道可走。",
    "為什麼鑰匙很孤單？因為它常常被鎖在門外。",
    "為什麼月亮晚上才出來？因為白天太陽太亮了。",
    "為什麼鉛筆總是很累？因為它一直被削。",
    "為什麼信箱很安靜？因為它只會收信，不會說話。",
    "為什麼雨傘不開心？因為它總是在淋雨。",
    "為什麼字典很厚？因為它單字太多。",
    "為什麼鞋子很累？因為它每天都在走路。",
    "為什麼冰箱很酷？因為它整天都在冷藏。",
    "為什麼橋很堅強？因為它不怕有人從身上走過去。",
    "小明問爸爸，為什麼晚上要關燈？爸爸說，因為燈泡也要睡覺。",
    "為什麼星星會眨眼？因為夜空太亮，它有點害羞。",
    "為什麼海很鹹？因為魚都不肯流汗。",
    "為什麼書包很重？因為它把今天的功課都背起來了。",
    "為什麼太陽不收費？因為它本來就是免費的光。",
    "為什麼雲很懶？因為它整天都在天上飄。",
)
_JOKE_BLOCK = re.compile(
    r"(?:死|殺|姦|淫|操|幹|媽|屎|尿|大便|屁股|廁所|鼻涕|裸|色情|嫖|妓|傻逼|傻B|\bSB\b|"
    r"流氓|吐血|太監|太监|醉|酒|屌|強姦|强奸|笨蛋|白痴|"
    r"女人|女生|黑人|白人|種族|和尚|老衲|師太|瘋|歧視|地獄|皇帝|太子|寶馬|買不起)",
    re.I,
)
_EN_JOKE_BLOCK = re.compile(
    r"\b(?:sex|sexual|naked|nude|damn|hell|kill|killed|dead|death|fart|poop|dick|"
    r"breast|porn|drunk|ass|shit|fuck|dysfunction)\b",
    re.I,
)
_ZH_JOKE_URL = "https://v.api.aa1.cn/api/api-wenan-gaoxiao/index.php?aa1=json"

TRAVEL_FALLBACK = {
    "台南": "台南適合一日遊：早上安平古堡，中午牛肉湯，傍晚漁光島看夕陽。",
    "台北": "台北可逛大安森林公園或博物館，晚上到夜市吃宵夜。",
    "高雄": "高雄建議駁二、愛河，再去西子灣看海。",
    "花蓮": "花蓮可走太魯閣與七星潭，行程以自然景觀為主。",
    "墾丁": "墾丁適合海邊與國家公園健行，注意防曬。",
    "京都": "京都可走清水寺、祇園，避開尖峰人潮較舒服。",
    "沖繩": "沖繩以海灘與美食為主，那霸市區適合第一天適應。",
}


def clean_html(text):
    text = html.unescape(re.sub("<[^>]+>", " ", text or ""))
    return " ".join(text.split())


def feed_items(body):
    items = []
    try:
        root = ElementTree.fromstring(body)
    except (ParseError, DefusedXmlException):
        return items
    for node in root.iterfind("./channel/item"):
        title = clean_html(node.findtext("title") or "")
        url = (node.findtext("link") or "").strip()
        summary = clean_html(node.findtext("description") or "")
        published = node.findtext("pubDate") or ""
        if published:
            try:
                age = time_age(published)
            except Exception:
                age = None
            if age is not None and not (-3600 < age < 7 * 24 * 3600):
                continue
        if not title or not url.startswith(("http://", "https://")):
            continue
        if summary.endswith(("…", "...")):
            end = summary.rfind("。")
            if end >= 28:
                summary = summary[: end + 1]
        body_text = summary or title
        body_text = convert(body_text, "zh-tw")[:420]
        items.append({
            "title": convert(title, "zh-tw")[:150],
            "body": body_text,
            "source": url[:300],
            "lang": "zh",
            "payload": {"published": published},
        })
    return items


def time_age(value):
    return time_module().time() - parsedate_to_datetime(value).timestamp()


def time_module():
    import time
    return time


async def fetch_bytes(http, url, timeout=8, retries=2):
    last_exc = None
    for attempt in range(retries + 1):
        try:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=timeout), allow_redirects=True) as response:
                if response.status in {429, 503} and attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return await response.read()
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            await asyncio.sleep(1.0 * (attempt + 1))
    raise last_exc  # pragma: no cover


async def fetch_json(http, url, params=None, timeout=8, retries=2):
    last_exc = None
    for attempt in range(retries + 1):
        try:
            async with http.get(url, params=params, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                if response.status in {429, 503} and attempt < retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 1.5 * (attempt + 1)
                    await asyncio.sleep(delay)
                    continue
                response.raise_for_status()
                return await response.json()
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            await asyncio.sleep(1.0 * (attempt + 1))
    raise last_exc  # pragma: no cover


async def wiki_summary(http, host, title):
    """Fetch a Wikipedia REST summary; skip disambiguation stubs."""
    encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
    data = await fetch_json(http, f"https://{host}/api/rest_v1/page/summary/{encoded}", timeout=10)
    if not isinstance(data, dict):
        return None
    if data.get("type") == "disambiguation":
        return None
    extract = clean_html(data.get("extract") or "")
    if not extract:
        return None
    return data


async def refresh_weather(http, store: Knowledge, stamp: str):
    rows = []
    for place, english, regions in WEATHER_CITIES:
        try:
            geo = await fetch_json(
                http,
                "https://geocoding-api.open-meteo.com/v1/search",
                {"name": english, "count": 5, "language": "zh"},
            )
            results = geo.get("results") or []
            found = None
            for item in results:
                country = str(item.get("country") or "")
                if any(name in country for name in regions):
                    found = item
                    break
            found = found or (results[0] if results else None)
            if not found:
                continue
            forecast = await fetch_json(
                http,
                "https://api.open-meteo.com/v1/forecast",
                {
                    "latitude": found["latitude"],
                    "longitude": found["longitude"],
                    "current": "temperature_2m,precipitation,weather_code",
                    "timezone": "auto",
                },
            )
            current = forecast["current"]
            payload = {
                "place": place,
                "temperature": current["temperature_2m"],
                "precipitation": current.get("precipitation") or 0,
                "code": current.get("weather_code") or 0,
            }
            line = cached_weather_line(payload, "zh")
            rows.append({
                "title": f"{place}天氣",
                "body": line,
                "place": place,
                "lang": "zh",
                "source": "https://open-meteo.com/",
                "payload": payload,
            })
            LOG.info("weather %s -> %s", place, line)
        except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as exc:
            LOG.warning("weather %s failed: %s", place, type(exc).__name__)
    if rows:
        store.replace_category("weather", rows, refreshed_at=stamp)
    return len(rows)


async def refresh_feeds(http, store: Knowledge, stamp: str):
    by_cat = {"news": [], "tech": []}
    for category, url in NEWS_FEEDS:
        try:
            body = await fetch_bytes(http, url, timeout=10)
            items = await asyncio.to_thread(feed_items, body)
            for item in items[:8]:
                item = {**item, "place": ""}
                by_cat[category].append(item)
            LOG.info("%s feed %s -> %s items", category, url, len(items))
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            LOG.warning("feed failed %s: %s", url, type(exc).__name__)
    total = 0
    for category, rows in by_cat.items():
        # Deduplicate by title.
        seen = set()
        unique = []
        for row in rows:
            key = row["title"]
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
        if unique:
            store.replace_category(category, unique[:36], refreshed_at=stamp)
            total += len(unique[:36])
    return total


def _music_row(title, artist, query, video_id="", source="", genre="kpop"):
    video_id = re.sub(r"[^A-Za-z0-9_-]", "", video_id or "")[:16]
    kind = genre or "kpop"
    body = f"{title}。{artist}" if kind == "news" else f"{title}，演唱：{artist}"
    return {
        "title": title[:120],
        "body": body[:420],
        "place": "",
        "lang": "zh",
        "source": (source or (f"https://www.youtube.com/watch?v={video_id}" if video_id else "seed"))[:300],
        "payload": {
            "artist": artist,
            "query": query,
            "video_id": video_id,
            "genre": kind,
        },
    }


async def refresh_music(http, store: Knowledge, stamp: str):
    """Cache popular K-pop titles via yt-dlp flat search. Audio is downloaded later, on play."""
    seeds = [dict(item) for item in SEED_MUSIC]
    extras = []
    seen = {item["title"].casefold() for item in seeds}
    ytdlp = ROOT / ".venv" / "bin" / "yt-dlp"
    cmd = [str(ytdlp if ytdlp.is_file() else "yt-dlp")]
    node = shutil.which("node") or ("/usr/bin/node" if Path("/usr/bin/node").is_file() else "")
    if node:
        cmd += ["--js-runtimes", f"node:{node}"]
    for query in MUSIC_QUERIES:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, "--flat-playlist", "--skip-download", "-J", f"ytsearch8:{query}",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=45)
            if proc.returncode != 0:
                LOG.warning("music search %s failed: %s", query, (err or b"")[:120].decode("utf-8", "replace"))
                continue
            data = json.loads(out.decode("utf-8", "replace") or "{}")
            for entry in data.get("entries") or []:
                title = clean_html(str(entry.get("title") or ""))
                video = re.sub(r"[^A-Za-z0-9_-]", "", str(entry.get("id") or ""))[:16]
                if not title or not video:
                    continue
                try:
                    duration = float(entry.get("duration"))
                except (TypeError, ValueError):
                    duration = 0
                if duration and not 45 <= duration <= 1800:
                    continue
                folded = title.casefold()
                for seed in seeds:
                    if seed.get("video_id"):
                        continue
                    if seed["title"].casefold() in folded and seed["artist"].split()[0].casefold() in folded:
                        seed["video_id"] = video
                if folded in seen:
                    continue
                seen.add(folded)
                url = str(entry.get("url") or entry.get("webpage_url") or "")
                if url and not url.startswith("http"):
                    url = f"https://www.youtube.com/watch?v={video}"
                artist = clean_html(str(entry.get("uploader") or entry.get("channel") or ""))
                extras.append(_music_row(convert(title, "zh-tw"), artist or "K-pop", query, video, url))
            LOG.info("music query %s -> %s", query, len(extras))
        except (asyncio.TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
            LOG.warning("music %s failed: %s", query, type(exc).__name__)
    rows = [
        _music_row(
            item["title"], item["artist"], item["query"], item.get("video_id") or "",
            genre=item.get("genre") or "kpop",
        )
        for item in seeds
    ]
    rows.extend(extras)
    if rows:
        store.replace_category("music", rows[:48], refreshed_at=stamp)
    LOG.info("music -> %s", len(rows[:48]))
    return len(rows[:48])


def _clean_joke(text, lang):
    text = " ".join((text or "").split()).strip()
    if lang == "zh":
        text = convert(text, "zh-tw")
        if len(text) < 8 or len(text) > 90 or _JOKE_BLOCK.search(text):
            return ""
        if not re.search(r"[\u3400-\u9fff]", text):
            return ""
        return text
    if len(text) < 12 or len(text) > 180 or _EN_JOKE_BLOCK.search(text):
        return ""
    if re.search(r"[\u3400-\u9fff]", text):
        return ""
    return text


async def _pull_jokes(http, url, pull, lang, limit, attempts):
    found = []
    seen = set()
    failures = 0
    headers = {**HTTP_HEADERS, "Accept": "application/json"}
    for _ in range(attempts):
        if len(found) >= limit or failures >= 3:
            break
        try:
            async with http.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as response:
                response.raise_for_status()
                data = await response.json(content_type=None)
            text = _clean_joke(pull(data), lang)
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, IndexError) as exc:
            LOG.warning("joke api failed: %s", type(exc).__name__)
            failures += 1
            continue
        failures = 0
        if not text or text in seen:
            continue
        seen.add(text)
        found.append(text)
    return found


async def refresh_jokes(http, store: Knowledge, stamp: str):
    rows = [{"title": f"笑話{i+1}", "body": joke, "lang": "zh", "source": "seed", "payload": {}}
            for i, joke in enumerate(SEED_JOKES)]
    seen = {row["body"] for row in rows}

    def zh_pull(data):
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return str(data[0].get("gaoxiao") or "")
        return ""

    fetched = await _pull_jokes(http, _ZH_JOKE_URL, zh_pull, "zh", limit=12, attempts=16)
    for joke in fetched:
        if joke not in seen:
            seen.add(joke)
            rows.append({
                "title": f"笑話{len(rows)+1}",
                "body": joke,
                "lang": "zh",
                "source": _ZH_JOKE_URL,
                "payload": {},
            })
    english = await _pull_jokes(
        http,
        "https://icanhazdadjoke.com/",
        lambda data: str((data or {}).get("joke") or ""),
        "en",
        limit=8,
        attempts=12,
    )
    for joke in english:
        rows.append({
            "title": "Dad joke",
            "body": joke,
            "lang": "en",
            "source": "https://icanhazdadjoke.com/",
            "payload": {},
        })
    store.replace_category("joke", rows, refreshed_at=stamp)
    LOG.info("jokes -> %s (zh seed %s, zh fetched %s, en %s)",
             len(rows), len(SEED_JOKES), len(fetched), len(english))
    return len(rows)


async def refresh_travel(http, store: Knowledge, stamp: str):
    rows = []
    for place, zh_title, english in TRAVEL_TOPICS:
        body = TRAVEL_FALLBACK.get(place, f"{place}適合安排一日遊，先抓重點景點再留彈性。")
        source = "local"
        data = None
        last_err = None
        for host, title in (
            ("zh.wikipedia.org", zh_title),
            ("zh.wikipedia.org", place),
            ("en.wikipedia.org", english),
        ):
            try:
                data = await wiki_summary(http, host, title)
                if data:
                    break
            except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError, ValueError, TypeError) as exc:
                last_err = exc
                data = None
            await asyncio.sleep(0.4)
        if data:
            extract = clean_html(data.get("extract") or "")
            body = convert(extract, "zh-tw")[:420]
            source = data.get("content_urls", {}).get("desktop", {}).get("page") or source
            LOG.info("travel wiki %s", place)
        elif last_err is not None:
            detail = getattr(last_err, "status", None) or type(last_err).__name__
            LOG.warning("travel %s fallback: %s", place, detail)
        else:
            LOG.warning("travel %s fallback: empty summary", place)
        rows.append({
            "title": f"{place}旅遊",
            "body": body,
            "place": place,
            "lang": "zh",
            "source": source if isinstance(source, str) else "local",
            "payload": {"english": english, "zh_title": zh_title},
        })
        await asyncio.sleep(0.6)
    store.replace_category("travel", rows, refreshed_at=stamp)
    return len(rows)


# Public prices. Aliases are what 小廣同學 matches in speech.
QUOTE_TARGETS = (
    {"name": "台灣加權指數", "symbol": "^TWII", "stooq": "^twii", "kind": "index",
     "aliases": ["台灣股市", "台股", "加權指數", "台灣加權", "台灣"]},
    {"name": "美國標普500", "symbol": "^GSPC", "stooq": "^spx", "kind": "index",
     "aliases": ["美國股市", "美股", "標普500", "標普", "美國"]},
    {"name": "日經指數", "symbol": "^N225", "stooq": "^nkx", "kind": "index",
     "aliases": ["日本股市", "日股", "日經指數", "日經", "日本"]},
    {"name": "韓國綜合指數", "symbol": "^KS11", "stooq": "^kospi", "kind": "index",
     "aliases": ["韓國股市", "韓股", "韓國綜合", "韓國"]},
    {"name": "廣達電腦", "symbol": "2382.TW", "stooq": "2382.tw", "kind": "stock",
     "aliases": ["廣達電腦", "廣達", "Quanta"]},
    {"name": "NVIDIA", "symbol": "NVDA", "stooq": "nvda.us", "kind": "stock",
     "aliases": ["NVIDIA", "Nvidia", "輝達", "英偉達", "NVDA"]},
    {"name": "Tesla", "symbol": "TSLA", "stooq": "tsla.us", "kind": "stock",
     "aliases": ["Tesla", "特斯拉", "TSLA"]},
    {"name": "Meta", "symbol": "META", "stooq": "meta.us", "kind": "stock",
     "aliases": ["Meta", "Facebook", "臉書", "META"]},
    {"name": "Intel", "symbol": "INTC", "stooq": "intc.us", "kind": "stock",
     "aliases": ["Intel", "英特爾", "INTC"]},
    {"name": "AMD", "symbol": "AMD", "stooq": "amd.us", "kind": "stock",
     "aliases": ["AMD", "超微"]},
    {"name": "SpaceX", "symbol": "SPCX", "stooq": "spcx.us", "kind": "stock",
     "aliases": ["SpaceX", "Space X", "SPCX", "太空探索"]},
    {"name": "Anthropic", "symbol": "ANT", "stooq": "ant.us", "kind": "stock",
     "aliases": ["Anthropic", "antrophic", "Antrophic", "ANT"]},
)


def _quote_body(item, price=None, currency=""):
    if item["kind"] == "private":
        return f"{item['name']}尚未上市，沒有公開股價。"
    if item["kind"] == "index":
        return f"{item['name']}是{price:,.0f}點。"
    unit = {"USD": "美元", "TWD": "台幣", "JPY": "日圓", "KRW": "韓元"}.get(currency, currency)
    return f"{item['name']}的股價是{price:,.2f}{unit}。"


async def _yahoo_quote(http, symbol):
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(symbol, safe="")
    async with http.get(url, params={"interval": "1d", "range": "5d"}) as response:
        response.raise_for_status()
        data = await response.json()
    meta = ((data.get("chart") or {}).get("result") or [None])[0]
    meta = (meta or {}).get("meta") or {}
    price = meta.get("regularMarketPrice")
    if price is None:
        raise ValueError("missing price")
    return float(price), str(meta.get("currency") or "")


async def _stooq_quote(http, symbol):
    async with http.get(
        "https://stooq.com/q/l/",
        params={"s": symbol, "f": "sd2t2ohlcv", "h": "", "e": "csv"},
    ) as response:
        response.raise_for_status()
        text = await response.text()
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or "N/D" in lines[1]:
        raise ValueError("stooq miss")
    close = lines[1].split(",")[6]
    return float(close), ""


async def refresh_quotes(http, store: Knowledge, stamp: str):
    """Cache index levels and large-cap prices."""
    rows = []
    for item in QUOTE_TARGETS:
        price = None
        currency = ""
        source = "local"
        if item["kind"] != "private":
            try:
                price, currency = await _yahoo_quote(http, item["symbol"])
                source = f"https://finance.yahoo.com/quote/{urllib.parse.quote(item['symbol'], safe='')}"
            except Exception as exc:
                LOG.warning("quote yahoo %s failed: %s", item["symbol"], type(exc).__name__)
                try:
                    price, currency = await _stooq_quote(http, item["stooq"])
                    source = "https://stooq.com/"
                except Exception as second:
                    LOG.warning("quote stooq %s failed: %s", item["stooq"], type(second).__name__)
                    continue
            await asyncio.sleep(0.25)
        if item["kind"] != "private" and price is None:
            continue
        body = _quote_body(item, price, currency)
        rows.append({
            "title": item["name"],
            "body": body,
            "place": item["name"],
            "lang": "zh",
            "source": source,
            "payload": {
                "name": item["name"],
                "symbol": item["symbol"],
                "kind": item["kind"],
                "public": item["kind"] != "private",
                "price": price,
                "currency": currency,
                "aliases": item["aliases"],
            },
        })
        LOG.info("quote %s -> %s", item["name"], body)
    store.replace_category("quote", rows, refreshed_at=stamp)
    return len(rows)


MOVIE_SNAPSHOT = (
    {
        "market": "world",
        "title": "2026全球最賣座",
        "source": "https://www.boxofficemojo.com/year/world/2026/",
        "speech": {
            "zh": "2026年全球最賣座，統計到12月17日，第一是蜘蛛人：重生日，約25.4億美元，接著是奧德賽約18.1億、玩具總動員5約11.5億、Michael約10.3億，以及超級瑪利歐銀河電影版約10.1億美元。",
            "en": "As of December 17, the biggest movies of 2026 are Spider-Man: Brand New Day at about 2.54 billion dollars, The Odyssey at 1.81 billion, Toy Story 5 at 1.15 billion, Michael at 1.03 billion, and The Super Mario Galaxy Movie at 1.01 billion.",
        },
    },
    {
        "market": "us",
        "title": "美國上映",
        "source": "https://www.boxofficemojo.com/weekend/2026W50/",
        "speech": {
            "zh": "美國12月11日至13日週末票房由 Zero A.D.: The Birth of Christ 領先，約1444萬美元，飢餓遊戲：黎明收割約1337萬，Focker In-Law 約600萬。復仇者聯盟：末日崛起和沙丘：第三部於12月18日在美國上映。",
            "en": "Over the December 11 to 13 weekend in the US, Zero A.D.: The Birth of Christ led with about 14.4 million dollars, followed by The Hunger Games: Sunrise on the Reaping at 13.4 million and Focker In-Law at 6 million. Avengers: Doomsday and Dune: Part Three open in the US on December 18.",
        },
    },
    {
        "market": "tw",
        "title": "台灣上映",
        "source": "https://premiere.itman.net.tw/",
        "speech": {
            "zh": "台灣上週票房由國片高寮大劫領先，累計約4316萬元。沙丘：第三部已於12月15日上映，復仇者聯盟：末日崛起已於12月16日上映。熱映中還有飢餓遊戲：黎明收割和哥吉拉-0.0。",
            "en": "In Taiwan, last week's box-office leader was the local film Gao Liao Da Jie at about 43 million New Taiwan dollars. Dune: Part Three opened on December 15, and Avengers: Doomsday opened on December 16. The Hunger Games: Sunrise on the Reaping and Godzilla Minus Zero are also playing.",
        },
    },
    {
        "market": "kr",
        "title": "韓國上映",
        "source": "https://www.yna.co.kr/view/AKR20261214035100005",
        "speech": {
            "zh": "韓國12月11日至13日週末，國片暴雪連續第四週票房第一，累計約131萬人次。蠟筆小新劇場版妖怪假期、吉伊卡哇和女巫王國也在熱映。",
            "en": "Over the December 11 to 13 weekend in Korea, the local thriller White Blast was number one for a fourth week, with about 1.31 million total admissions. Crayon Shin-chan's yokai vacation movie, Chiikawa, and Hexed are also in theaters.",
        },
    },
    {
        "market": "jp",
        "title": "日本上映",
        "source": "https://www.cinematoday.jp/news/N0158538",
        "speech": {
            "zh": "日本12月11日至13日週末由 VIVANT 連兩週拿下第一，公開十天票房破105億日圓。藥屋少女的呢喃劇場版、哥吉拉-0.0，以及累計195億日圓的吉伊卡哇人魚島的秘密也在上映。",
            "en": "Over the December 11 to 13 weekend in Japan, VIVANT was number one for a second week and passed 10.5 billion yen in ten days. The Apothecary Diaries movie, Godzilla Minus Zero, and Chiikawa, which has earned 19.5 billion yen, are also playing.",
        },
    },
)


async def refresh_movies(http, store: Knowledge, stamp: str):
    """Store the December 17, 2026 theatrical snapshot. Live pages are recorded as sources."""
    del http  # Figures checked on 2026-12-17 against Box Office Mojo, The Numbers, KOBIS, and Taiwan listings.
    rows = []
    for item in MOVIE_SNAPSHOT:
        body = item["speech"]["zh"]
        rows.append({
            "title": item["title"],
            "body": body,
            "place": item["market"],
            "lang": "zh",
            "source": item["source"],
            "payload": {
                "market": item["market"],
                "as_of": "2026-12-17",
                "speech": item["speech"],
            },
        })
    store.replace_category("movie", rows, refreshed_at=stamp)
    LOG.info("movies -> %s", len(rows))
    return len(rows)


async def run(categories, db_path=None):
    stamp = datetime.now().isoformat(timespec="seconds")
    store = Knowledge(db_path)
    timeout = aiohttp.ClientTimeout(total=20)
    counts = {}
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=HTTP_HEADERS) as http:
            if "weather" in categories:
                counts["weather"] = await refresh_weather(http, store, stamp)
            if "news" in categories or "tech" in categories:
                # Feeds refresh both news and tech together.
                total = await refresh_feeds(http, store, stamp)
                counts["news"] = store.count("news")
                counts["tech"] = store.count("tech")
                counts["feeds"] = total
            if "joke" in categories:
                counts["joke"] = await refresh_jokes(http, store, stamp)
            if "travel" in categories:
                counts["travel"] = await refresh_travel(http, store, stamp)
            if "music" in categories:
                counts["music"] = await refresh_music(http, store, stamp)
            if "quote" in categories:
                counts["quote"] = await refresh_quotes(http, store, stamp)
            if "movie" in categories:
                counts["movie"] = await refresh_movies(http, store, stamp)
            store.replace_category("script", [coffee_script_row()], refreshed_at=stamp)
            counts["script"] = store.count("script")
        store.set_meta("refreshed_at", stamp)
        store.set_meta("agent_version", "3")
        summary = {
            "refreshed_at": stamp,
            "path": str(store.path),
            "counts": {category: store.count(category)
                       for category in ("weather", "news", "joke", "travel", "tech", "music", "quote", "movie", "script")},
            "ran": counts,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    finally:
        store.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cache live facts into the offline knowledge SQLite store")
    parser.add_argument("categories", nargs="*",
                        default=["weather", "news", "tech", "joke", "travel", "music", "quote", "movie"],
                        help="Subset: weather news tech joke travel music quote movie")
    parser.add_argument("--db", default=None, help="SQLite path (default .runtime/knowledge/store.sqlite)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    wanted = []
    for name in args.categories:
        name = name.lower()
        if name == "all":
            wanted = ["weather", "news", "tech", "joke", "travel", "music", "quote", "movie"]
            break
        if name in {"weather", "news", "tech", "joke", "travel", "music", "quote", "movie"} and name not in wanted:
            wanted.append(name)
    if not wanted:
        parser.error("no valid categories")
    asyncio.run(run(wanted, args.db))


if __name__ == "__main__":
    main()
