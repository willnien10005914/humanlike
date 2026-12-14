"""Offline knowledge store: FTS retrieval for weather, news, jokes, travel and tech."""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from memory import terms


CATEGORIES = ("weather", "news", "joke", "travel", "tech", "music")
DEFAULT_PATH = Path(__file__).parent / ".runtime" / "knowledge" / "store.sqlite"

# Keep aliases local so the cache agent does not import sherpa via engines.
CITY_ALIASES = {
    "台北": "Taipei", "臺北": "Taipei", "台北市": "Taipei", "臺北市": "Taipei",
    "新北": "New Taipei", "新北市": "New Taipei",
    "桃園": "Taoyuan", "桃園市": "Taoyuan",
    "台中": "Taichung", "臺中": "Taichung", "台中市": "Taichung", "臺中市": "Taichung",
    "台南": "Tainan", "臺南": "Tainan", "台南市": "Tainan", "臺南市": "Tainan",
    "高雄": "Kaohsiung", "高雄市": "Kaohsiung",
    "新竹": "Hsinchu", "新竹市": "Hsinchu",
    "基隆": "Keelung", "基隆市": "Keelung",
    "嘉義": "Chiayi", "嘉義市": "Chiayi",
    "宜蘭": "Yilan", "花蓮": "Hualien", "台東": "Taitung", "臺東": "Taitung",
    "香港": "Hong Kong", "澳門": "Macau",
    "紐約": "New York", "洛杉磯": "Los Angeles", "芝加哥": "Chicago",
    "舊金山": "San Francisco", "西雅圖": "Seattle", "波士頓": "Boston",
    "華盛頓": "Washington", "邁阿密": "Miami", "休士頓": "Houston",
}

_WEATHER_ASK = re.compile(r"天氣|氣溫|下雨|降雨|會不會下雨|\bweather\b|\brain\b|\btemperature\b", re.I)
_NEWS_ASK = re.compile(r"新聞|頭條|快訊|時事|\bnews\b|\bheadlines?\b", re.I)
_TECH_ASK = re.compile(r"科技|技術|AI|人工智慧|晶片|半導體|台積電|\btech\b|\bAI\b|\bsemiconductor\b", re.I)
_TRAVEL_ASK = re.compile(r"旅遊|旅行|景點|去哪|推薦.*玩|\btravel\b|\btrip\b|\bvacation\b", re.I)
_JOKE_ASK = re.compile(r"笑話|\bjokes?\b", re.I)
_MUSIC_ASK = re.compile(r"流行歌|熱門歌|推薦歌|歌單|歌曲|\b(?:pop|hit|song|music|chart)s?\b", re.I)
_RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
_CONDITIONS = {
    0: {"zh": "晴天", "yue": "天晴", "nan": "好天", "en": "clear"},
    1: {"zh": "大致晴朗", "yue": "大致天晴", "nan": "大致好天", "en": "mostly clear"},
    2: {"zh": "多雲", "yue": "多雲", "nan": "多雲", "en": "cloudy"},
    3: {"zh": "陰天", "yue": "陰天", "nan": "陰天", "en": "overcast"},
    45: {"zh": "有霧", "yue": "有霧", "nan": "有霧", "en": "foggy"},
    48: {"zh": "有霧", "yue": "有霧", "nan": "有霧", "en": "foggy"},
    51: {"zh": "毛毛雨", "yue": "毛毛雨", "nan": "毛毛雨", "en": "drizzle"},
    61: {"zh": "下雨", "yue": "落雨", "nan": "落雨", "en": "rain"},
    71: {"zh": "下雪", "yue": "落雪", "nan": "落雪", "en": "snow"},
    80: {"zh": "陣雨", "yue": "驟雨", "nan": "陣雨", "en": "showers"},
    95: {"zh": "雷雨", "yue": "雷雨", "nan": "雷雨", "en": "a thunderstorm"},
}


def store_path(path=None):
    return Path(path) if path else Path(os.environ.get("KNOWLEDGE_DB", str(DEFAULT_PATH)))


def format_as_of(stamp):
    """Turn an ISO stamp into a short spoken Taiwan time."""
    if not stamp:
        return ""
    try:
        when = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp
    return f"{when.month}月{when.day}日{when.hour}點{when.minute:02d}分"


def offline_preface(lang, as_of):
    spoken = as_of or "稍早"
    return {
        "zh": f"因為現在沒有網路，我的知識是到{spoken}的版本。",
        "yue": f"因為而家冇網絡，我嘅知識係到{spoken}嘅版本。",
        "nan": f"因為這馬無網路，我的知識是到{spoken}的版本。",
        "en": f"I'm offline, so my knowledge is only current as of {spoken}.",
    }.get(lang, f"因為現在沒有網路，我的知識是到{spoken}的版本。")


def sky_name(code, lang):
    if code in _CONDITIONS:
        return _CONDITIONS[code][lang if lang in _CONDITIONS[code] else "zh"]
    for key, names in _CONDITIONS.items():
        if abs(key - code) <= 2:
            return names.get(lang, names["zh"])
    return {"zh": "天氣多變", "yue": "天氣多變", "nan": "天氣常變", "en": "changeable"}.get(lang, "天氣多變")


def cached_weather_line(info, lang):
    place = str(info.get("place") or "").strip()
    temp = int(round(float(info["temperature"])))
    code = int(info.get("code") or 0)
    rain_mm = float(info.get("precipitation") or 0)
    raining = rain_mm >= 0.1 or code in _RAIN_CODES
    sky = sky_name(code, lang)
    if raining and code not in _RAIN_CODES:
        sky = {"zh": "下雨", "yue": "落雨", "nan": "落雨", "en": "rain"}[lang]
    amount = f"{rain_mm:.1f}"
    if lang == "en":
        rain = f", {amount} millimeters" if raining and rain_mm >= 0.1 else ""
        dry = "" if raining else ", no rain"
        return f"{place} is {temp} degrees and {sky}{dry}{rain}."
    if lang == "yue":
        dry = "" if raining else "，冇落雨"
        extra = f"，降雨量 {amount} 毫米" if raining and rain_mm >= 0.1 else ""
        return f"{place}而家 {temp} 度，{sky}{dry}{extra}。"
    if lang == "nan":
        dry = "" if raining else "，無落雨"
        extra = f"，降雨量 {amount} 毫米" if raining and rain_mm >= 0.1 else ""
        return f"{place}這馬 {temp} 度，{sky}{dry}{extra}。"
    dry = "" if raining else "，沒有下雨"
    extra = f"，降雨量 {amount} 毫米" if raining and rain_mm >= 0.1 else ""
    return f"{place}現在 {temp} 度，{sky}{dry}{extra}。"


class Knowledge:
    """SQLite FTS5 RAG store shared by the cache agent and the voice app."""

    def __init__(self, path=None):
        self.path = store_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=2)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                place TEXT NOT NULL DEFAULT '',
                lang TEXT NOT NULL DEFAULT 'zh',
                source TEXT NOT NULL DEFAULT '',
                payload TEXT NOT NULL DEFAULT '{}',
                fetched_at TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                tokens, title, body, content='docs', content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
                INSERT INTO docs_fts(rowid, tokens, title, body)
                VALUES (new.id, new.title || ' ' || new.body || ' ' || new.place, new.title, new.body);
            END;
            CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
                INSERT INTO docs_fts(docs_fts, rowid, tokens, title, body)
                VALUES ('delete', old.id, old.title || ' ' || old.body || ' ' || old.place, old.title, old.body);
            END;
        """)

    def close(self):
        self.db.close()

    def get_meta(self, key, default=""):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def refreshed_at(self):
        return self.get_meta("refreshed_at")

    def as_of(self):
        return format_as_of(self.refreshed_at())

    def version_line(self, lang="zh"):
        """Answer questions about when the offline knowledge store was last refreshed."""
        stamp = self.refreshed_at()
        spoken = self.as_of()
        if not stamp:
            return {
                "zh": "本機知識庫還沒有更新過。",
                "yue": "本機知識庫仲未更新過。",
                "nan": "本機知識庫猶未更新過。",
                "en": "The local knowledge base has not been refreshed yet.",
            }.get(lang, "本機知識庫還沒有更新過。")
        counts = {category: self.count(category) for category in CATEGORIES if self.count(category)}
        summary = "、".join(f"{name}{n}筆" for name, n in counts.items()) if counts else "尚無條目"
        return {
            "zh": f"本機知識庫最近更新是{spoken}，目前有{summary}。",
            "yue": f"本機知識庫最近更新係{spoken}，而家有{summary}。",
            "nan": f"本機知識庫最近更新是{spoken}，這馬有{summary}。",
            "en": f"The local knowledge base was last updated at {spoken}. It currently holds {summary}.",
        }.get(lang, f"本機知識庫最近更新是{spoken}，目前有{summary}。")

    def count(self, category=None):
        if category:
            row = self.db.execute("SELECT COUNT(*) AS n FROM docs WHERE category=?", (category,)).fetchone()
        else:
            row = self.db.execute("SELECT COUNT(*) AS n FROM docs").fetchone()
        return int(row["n"])

    def replace_category(self, category, rows, *, refreshed_at=None):
        """Atomically replace one category and bump the global refresh stamp."""
        stamp = refreshed_at or datetime.now().isoformat(timespec="seconds")
        with self.db:
            old = self.db.execute("SELECT id FROM docs WHERE category=?", (category,)).fetchall()
            for row in old:
                self.db.execute("DELETE FROM docs WHERE id=?", (row["id"],))
            for item in rows:
                self.db.execute(
                    "INSERT INTO docs(category,title,body,place,lang,source,payload,fetched_at) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        category,
                        str(item["title"])[:200],
                        str(item["body"])[:2000],
                        str(item.get("place") or "")[:80],
                        str(item.get("lang") or "zh"),
                        str(item.get("source") or "")[:300],
                        json.dumps(item.get("payload") or {}, ensure_ascii=False),
                        stamp,
                    ),
                )
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("refreshed_at", stamp))
            self.db.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?)",
                (f"refreshed_at:{category}", stamp),
            )

    def search(self, query, *, category=None, place="", limit=4):
        token_text = terms(query or "")
        if place:
            token_text = (token_text + " " + terms(place)).strip()
        clauses = []
        args = []
        if category:
            clauses.append("d.category=?")
            args.append(category)
        if place:
            alias = CITY_ALIASES.get(place, place)
            clauses.append("(d.place=? OR d.place=? OR d.title LIKE ? OR d.body LIKE ?)")
            args.extend([place, alias, f"%{place}%", f"%{place}%"])
        where = (" AND " + " AND ".join(clauses)) if clauses else ""
        words = [word for word in dict.fromkeys(token_text.split()) if word]
        if words:
            match = " OR ".join(f'"{word}"' for word in words)[:800]
            sql = (
                f"SELECT d.* FROM docs_fts "
                f"JOIN docs d ON d.id=docs_fts.rowid "
                f"WHERE docs_fts MATCH ?{where} ORDER BY bm25(docs_fts) LIMIT ?"
            )
            try:
                rows = self.db.execute(sql, (match, *args, limit)).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if rows:
                return [dict(row) for row in rows]
        if category or place:
            sql = f"SELECT d.* FROM docs d WHERE 1=1{where} ORDER BY d.id DESC LIMIT ?"
            return [dict(row) for row in self.db.execute(sql, (*args, limit)).fetchall()]
        return []

    def guess_category(self, text, kind=None):
        if kind in CATEGORIES:
            return kind
        if kind == "search":
            if _TECH_ASK.search(text or ""):
                return "tech"
            if _NEWS_ASK.search(text or ""):
                return "news"
            if _TRAVEL_ASK.search(text or ""):
                return "travel"
            return "tech"
        if kind == "weather" or _WEATHER_ASK.search(text or ""):
            return "weather"
        if _JOKE_ASK.search(text or ""):
            return "joke"
        if kind == "music" or _MUSIC_ASK.search(text or ""):
            return "music"
        if kind == "travel" or _TRAVEL_ASK.search(text or ""):
            return "travel"
        if kind == "news" or _NEWS_ASK.search(text or ""):
            return "news"
        if _TECH_ASK.search(text or ""):
            return "tech"
        return "news"

    def retrieve_for(self, text, lang="zh", *, kind=None, place=""):
        category = self.guess_category(text, kind)
        if category == "weather":
            hits = self.search(text, category="weather", place=place or "", limit=2)
        elif category == "joke":
            hits = [dict(row) for row in self.db.execute(
                "SELECT * FROM docs WHERE category=? ORDER BY id DESC LIMIT 24", ("joke",)
            ).fetchall()]
            hits = [random.choice(hits)] if hits else []
        else:
            hits = self.search(text, category=category, limit=3)
            if not hits and category in ("news", "tech"):
                other = "tech" if category == "news" else "news"
                hits = self.search(text, category=other, limit=3)
            if not hits:
                hits = self.search(text, limit=3)
        return category, hits

    def weather_payload(self, hit):
        try:
            return json.loads(hit.get("payload") or "{}")
        except json.JSONDecodeError:
            return {}

    def speak_weather(self, hit, lang, place):
        data = self.weather_payload(hit)
        if {"temperature", "code"} <= data.keys():
            info = {
                "place": place or data.get("place") or hit.get("place") or hit["title"],
                "temperature": data["temperature"],
                "precipitation": data.get("precipitation") or 0,
                "code": data.get("code") or 0,
            }
            return cached_weather_line(info, lang)
        return hit["body"]

    def offline_answer(self, text, lang="zh", *, kind=None, place=""):
        """Build a spoken offline reply. Returns None when the store has nothing useful."""
        if self.count() == 0:
            return None
        category, hits = self.retrieve_for(text, lang, kind=kind, place=place)
        if not hits:
            return None
        preface = offline_preface(lang, self.as_of())
        if category == "weather":
            body = self.speak_weather(hits[0], lang, place)
            return {
                "category": category,
                "quick": f"{preface}{body}",
                "results": [{
                    "title": hits[0]["title"],
                    "url": hits[0].get("source") or "knowledge://weather",
                    "snippet": hits[0]["body"],
                }],
                "as_of": self.refreshed_at(),
            }
        if category == "joke":
            return {
                "category": category,
                "quick": f"{preface}{hits[0]['body'].strip()}",
                "results": [],
                "as_of": self.refreshed_at(),
            }
        if category == "music":
            titles = "、".join(hit["title"] for hit in hits[:5])
            body = {
                "zh": f"最近快取的流行歌有：{titles}。",
                "yue": f"最近快取嘅流行歌有：{titles}。",
                "nan": f"最近快取的流行歌有：{titles}。",
                "en": f"Cached pop tracks include: {titles}.",
            }.get(lang, f"最近快取的流行歌有：{titles}。")
            return {
                "category": category,
                "quick": f"{preface}{body}",
                "results": [{
                    "title": hit["title"],
                    "url": hit.get("source") or "knowledge://music",
                    "snippet": hit["body"],
                } for hit in hits[:5]],
                "as_of": self.refreshed_at(),
            }
        results = [
            {
                "title": hit["title"][:150],
                "url": hit.get("source") or f"knowledge://{hit['category']}",
                "snippet": hit["body"][:360],
            }
            for hit in hits
        ]
        return {
            "category": category,
            "quick": None,
            "preface": preface,
            "results": results,
            "as_of": self.refreshed_at(),
            "kind": "news" if category in ("news", "tech") else ("travel" if category == "travel" else category),
        }
