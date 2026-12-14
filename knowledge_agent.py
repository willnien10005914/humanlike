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

from knowledge import Knowledge, cached_weather_line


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
    "華語流行歌 2024",
    "K-pop hits",
    "Billboard Hot 100",
    "泰勒絲 熱門歌曲",
    "周杰倫 經典歌",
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
)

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


async def refresh_music(http, store: Knowledge, stamp: str):
    """Cache popular track titles via yt-dlp flat search (text only, no audio download)."""
    rows = []
    seen = set()
    ytdlp = ROOT / ".venv" / "bin" / "yt-dlp"
    cmd = str(ytdlp if ytdlp.is_file() else "yt-dlp")
    for query in MUSIC_QUERIES:
        try:
            proc = await asyncio.create_subprocess_exec(
                cmd, "--flat-playlist", "--skip-download", "-J", f"ytsearch8:{query}",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=45)
            if proc.returncode != 0:
                LOG.warning("music search %s failed: %s", query, (err or b"")[:120].decode("utf-8", "replace"))
                continue
            data = json.loads(out.decode("utf-8", "replace") or "{}")
            for entry in data.get("entries") or []:
                title = clean_html(str(entry.get("title") or ""))
                if not title or title in seen:
                    continue
                seen.add(title)
                url = str(entry.get("url") or entry.get("webpage_url") or "")
                if url and not url.startswith("http"):
                    url = f"https://www.youtube.com/watch?v={url}"
                artist = clean_html(str(entry.get("uploader") or entry.get("channel") or ""))
                body = f"{title}" + (f"，演唱／頻道：{artist}" if artist else "")
                rows.append({
                    "title": convert(title, "zh-tw")[:120],
                    "body": convert(body, "zh-tw")[:420],
                    "place": "",
                    "lang": "zh",
                    "source": url[:300] or "youtube",
                    "payload": {"query": query, "artist": artist},
                })
            LOG.info("music query %s -> %s", query, len(rows))
        except (asyncio.TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
            LOG.warning("music %s failed: %s", query, type(exc).__name__)
    # Keep a small seed list so offline music answers still work if YouTube is blocked.
    for title, artist in (
        ("告白氣球", "周杰倫"),
        ("Shape of You", "Ed Sheeran"),
        ("Anti-Hero", "Taylor Swift"),
        ("七里香", "周杰倫"),
        ("Dynamite", "BTS"),
        ("花海", "周杰倫"),
        ("Blinding Lights", "The Weeknd"),
        ("晴天", "周杰倫"),
    ):
        if title not in seen:
            rows.append({
                "title": title,
                "body": f"{title}，演唱：{artist}",
                "lang": "zh",
                "source": "seed",
                "payload": {"artist": artist},
            })
    if rows:
        store.replace_category("music", rows[:40], refreshed_at=stamp)
    LOG.info("music -> %s", len(rows[:40]))
    return len(rows[:40])


async def refresh_jokes(http, store: Knowledge, stamp: str):
    rows = [{"title": f"笑話{i+1}", "body": joke, "lang": "zh", "source": "seed", "payload": {}}
            for i, joke in enumerate(SEED_JOKES)]
    headers = {"Accept": "application/json", "User-Agent": "humanlike-knowledge-agent"}
    for _ in range(5):
        try:
            async with http.get(
                "https://icanhazdadjoke.com/",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=6),
            ) as response:
                response.raise_for_status()
                data = await response.json()
            joke = str(data.get("joke") or "").strip()
            if joke:
                rows.append({"title": "Dad joke", "body": joke, "lang": "en",
                             "source": "https://icanhazdadjoke.com/", "payload": {}})
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError) as exc:
            LOG.warning("joke api failed: %s", type(exc).__name__)
            break
    store.replace_category("joke", rows, refreshed_at=stamp)
    LOG.info("jokes -> %s", len(rows))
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
        store.set_meta("refreshed_at", stamp)
        store.set_meta("agent_version", "2")
        summary = {
            "refreshed_at": stamp,
            "path": str(store.path),
            "counts": {category: store.count(category)
                       for category in ("weather", "news", "joke", "travel", "tech", "music")},
            "ran": counts,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    finally:
        store.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cache live facts into the offline knowledge SQLite store")
    parser.add_argument("categories", nargs="*",
                        default=["weather", "news", "tech", "joke", "travel", "music"],
                        help="Subset: weather news tech joke travel music")
    parser.add_argument("--db", default=None, help="SQLite path (default .runtime/knowledge/store.sqlite)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    wanted = []
    for name in args.categories:
        name = name.lower()
        if name == "all":
            wanted = ["weather", "news", "tech", "joke", "travel", "music"]
            break
        if name in {"weather", "news", "tech", "joke", "travel", "music"} and name not in wanted:
            wanted.append(name)
    if not wanted:
        parser.error("no valid categories")
    asyncio.run(run(wanted, args.db))


if __name__ == "__main__":
    main()
