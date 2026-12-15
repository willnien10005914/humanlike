"""Retrieve publisher descriptions, not link-only headline lists."""
import asyncio
import html
import os
import re
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote
from xml.etree.ElementTree import ParseError

import aiohttp
from zhconv import convert
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from memory import terms


FEEDS = {
    "zh": (("technology", "https://www.ithome.com.tw/rss"),
           ("world", "https://feeds.feedburner.com/rsscna/intworld"),
           ("world", "https://news.ltn.com.tw/rss/world.xml")),
    "yue": (("technology", "https://www.ithome.com.tw/rss"),
            ("world", "https://rthk.hk/rthk/news/rss/c_expressnews_cinternational.xml"),
            ("world", "https://feeds.feedburner.com/rsscna/intworld")),
    "en": (("technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
           ("world", "https://feeds.bbci.co.uk/news/world/rss.xml"),
           ("world", "https://feeds.bbci.co.uk/news/business/rss.xml")),
}
GOOGLE = {
    "zh": (("technology", "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=zh-TW&gl=TW&ceid=TW:zh-Hant"),
           ("world", "https://news.google.com/rss/headlines/section/topic/WORLD?hl=zh-TW&gl=TW&ceid=TW:zh-Hant")),
    "yue": (("technology", "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=zh-HK&gl=HK&ceid=HK:zh-Hant"),
            ("world", "https://news.google.com/rss/headlines/section/topic/WORLD?hl=zh-HK&gl=HK&ceid=HK:zh-Hant")),
    "en": (("technology", "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-US&gl=US&ceid=US:en"),
           ("world", "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-US&gl=US&ceid=US:en")),
}


def google_search(topic, lang):
    hl, gl, ceid = {"zh": ("zh-TW", "TW", "TW:zh-Hant"), "yue": ("zh-HK", "HK", "HK:zh-Hant"),
                    "en": ("en-US", "US", "US:en")}.get(lang, ("zh-TW", "TW", "TW:zh-Hant"))
    return f"https://news.google.com/rss/search?q={quote(topic)}&hl={hl}&gl={gl}&ceid={ceid}"


def prefer(items):
    """Lead with one technology story, then one world story. Prefer a real summary over a headline."""
    chosen = []
    for section in ("technology", "world"):
        group = [item for item in items if item.get("section") == section and item not in chosen]
        rich = [item for item in group if not item.get("headline")]
        match = next(iter(rich or group), None)
        if match:
            chosen.append(match)
    return chosen or list(items)


def published_age(value):
    try:
        return time.time() - parsedate_to_datetime(value).timestamp()
    except (ValueError, TypeError, OverflowError):
        pass
    try:
        stamp = datetime.fromisoformat(" ".join(value.split())).timestamp()
    except (ValueError, TypeError):
        return None
    return time.time() - stamp


def extract(body):
    items = []
    for node in ElementTree.fromstring(body).iterfind("./channel/item"):
        title = (node.findtext("title") or "").strip()
        url = (node.findtext("link") or "").strip()
        published = node.findtext("pubDate") or ""
        age = published_age(published)
        if age is None:
            continue
        if not -3600 < age < 48 * 3600 or not title or not url.startswith(("https://", "http://")):
            continue
        text = html.unescape(re.sub("<[^>]+>", " ", node.findtext("description") or ""))
        text = " ".join(text.split()).removeprefix(title).strip()
        text = re.sub(r"^〔[^〕]{0,40}〕", "", text)
        if text.endswith(("…", "...")):
            # A clipped clause can change who did what; prefer whole sentences.
            end = text.rfind("。")
            if end >= 28:
                text = text[:end+1]
            elif text.rfind("，") >= 28:
                text = text[:text.rfind("，")] + "。"
            else:
                continue
        headline = len(text) < 30
        if headline:
            # Google News usually repeats the title. Keep it, but do not let the model invent a body.
            text = re.sub(r"\s*[-–—|]\s*[^-–—|]{1,24}$", "", title).strip()
            if len(text) < 12:
                continue
            text = text[:120]
        items.append(dict(title=title[:150], url=url, snippet=text[:420], published=published, headline=headline))
    return items


def ranked(items, topic):
    if not topic:
        return items
    topic = convert(topic, "zh-cn").lower()
    query = set(terms(topic).split())

    def score(item):
        text = convert(item["snippet"], "zh-cn").lower()
        if topic in text:
            return 1.
        return len(query.intersection(terms(text).split())) / max(1, len(query))
    return sorted((item for item in items if score(item) >= .5), key=score, reverse=True)


class News:
    def __init__(self, http):
        self.http = http
        self.cache = {}

    async def feed(self, url):
        cached = self.cache.get(url)
        if cached and time.monotonic() - cached[0] < 180:
            return cached[1]
        timeout = aiohttp.ClientTimeout(total=8, sock_connect=4)
        last = None
        for attempt in range(2):
            try:
                async with self.http.get(url, timeout=timeout) as response:
                    response.raise_for_status()
                    body = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        body.extend(chunk)
                        if len(body) > 2_000_000:
                            raise ValueError("Oversize RSS")
                break
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                last = exc
                body = None
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise
        if body is None:
            raise last or aiohttp.ClientError("empty feed")
        try:
            items = await asyncio.to_thread(extract, bytes(body))
        except (ParseError, DefusedXmlException) as exc:
            raise ValueError("Invalid RSS") from exc
        self.cache[url] = time.monotonic(), items
        return items

    async def retrieve(self, topic, lang, search, *, extra=False):
        custom = os.getenv("NEWS_RSS_URL")
        catalog = ((None, custom),) if custom else tuple(FEEDS.get(lang, FEEDS["zh"])) + tuple(GOOGLE.get(lang, GOOGLE["zh"]))
        if topic and not custom:
            catalog += (("topic", google_search(topic, lang)),)
        batches = await asyncio.gather(*(self.feed(url) for _, url in catalog), return_exceptions=True)
        articles = [{**item, "section": section} for (section, _), batch in zip(catalog, batches)
                    if isinstance(batch, list) for item in batch]
        matches = ranked(articles, topic)
        if not topic:
            matches = prefer(matches)
        if topic and not custom and (not matches or extra):
            try:
                web = await search(topic, lang, news=True)
            except (aiohttp.ClientError, TimeoutError, ValueError, KeyError):
                if not matches:
                    raise
            else:
                matches.extend(ranked([x for x in web if len(x["snippet"]) >= 35
                                       and x["snippet"] != x["title"]], topic))
        if not matches and all(isinstance(batch, Exception) for batch in batches):
            raise aiohttp.ClientError("No reachable news feed")
        return matches[:8] if extra else matches[:2]
