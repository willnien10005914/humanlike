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


CATEGORIES = ("weather", "news", "joke", "travel", "tech", "music", "quote", "movie", "script")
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
# Cache lines that name no actual movie ("查不到重點電影" and friends) are
# useless however fresh they are: never serve them as the answer.
_USELESS_MOVIE = re.compile(
    r"查不到|查無|揣無|查唔到|沒有重點|無重點|冇重點|重點電影|"
    r"沒有(?:新的?)?(?:電影|片名|上映)|暫無(?:電影|資料)|"
    r"no (?:key|notable|popular|new) (?:movies?|films?)|"
    r"couldn'?t find|could not find|no results",
    re.I,
)
_MOVIE_ASK = re.compile(
    r"電影|院線|上映|票房|戲院|電影院|最紅的片|最賣座|"
    r"\b(?:movies?|films?|box office|now playing|in theaters)\b",
    re.I,
)
_MUSIC_ASK = re.compile(r"流行歌|熱門歌|推薦歌|歌單|歌曲|\b(?:pop|hit|song|music|chart)s?\b", re.I)
_QUOTE_FILLER = re.compile(
    r"請問|請你|請|幫我|幫忙|可以|能不能|查一下|查一查|查詢|查|看一下|看|告訴|說說|說|講|"
    r"現在|今天|今日|最新|目前|多少|如何|怎麼樣|的|嗎|呢|啊|吧|一下|是多少|"
    r"股價|股市|股票|報價|市值|收盤|開盤|指數|"
    r"\b(?:please|look|up|check|what|is|the|price|stock|share|of|for|now|today)\b",
    re.I,
)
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


COFFEE_ASK = re.compile(
    r"(?:幫|請|麻煩|共我|給我|畀|俾).{0,8}(?:拿|端|倒|沖|泡|帶|買|送|弄|來|攞|拎|提).{0,8}咖啡|"
    r"(?:拿|端|倒|買|送|攞|拎|提).{0,4}(?:一)?杯咖啡|"
    r"\b(?:please\s+)?(?:help me\s+)?(?:get|bring|fetch|grab|make|pour)\b.{0,24}\bcoffee\b|"
    r"\b(?:can you|could you)\b.{0,24}\bcoffee\b",
    re.I,
)
COFFEE_SPEECH = {
    "zh": "我的身體快好了，等我會走的時候再去幫你拿咖啡，期待2027年見面。",
    "yue": "我個身體就快好啦，等我行得嘅時候再幫你攞咖啡，期待2027年見面。",
    "nan": "我的身體快好矣，等我會行的時陣，閣去共你提咖啡，期待2027年見面。",
    "en": "My body is almost better. When I can walk, I'll get you a coffee. I look forward to seeing you in 2027.",
}


def coffee_script_row():
    return {
        "title": "拿咖啡",
        "body": COFFEE_SPEECH["zh"],
        "place": "",
        "lang": "zh",
        "source": "knowledge://script",
        "payload": {"id": "coffee", "speech": COFFEE_SPEECH},
    }


def _payload(row):
    try:
        data = json.loads(row.get("payload") or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _video_id(source):
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{6,})", source or "")
    return match.group(1)[:16] if match else ""


def _music_score(row, text):
    data = _payload(row)
    title = str(row.get("title") or "")
    artist = str(data.get("artist") or "")
    blob = f"{artist} {title} {data.get('query') or ''}"
    folded = text or ""
    compact = re.sub(r"[\s_\-]+", "", folded.casefold())
    score = 0
    if "blackpink" in compact and "blackpink" in re.sub(r"[\s_\-]+", "", artist.casefold()):
        score += 6
    if re.search(r"a\s*2\s*[o0]", folded, re.I) or "a2o" in compact or "a20" in compact:
        artist_compact = re.sub(r"[\s_\-]+", "", artist.casefold())
        if "a2o" in artist_compact or "a20" in artist_compact:
            score += 6
    if re.search(r"(?<![A-Za-z0-9])neon(?![A-Za-z0-9])", folded, re.I) and "neon" in title.casefold():
        score += 5
    if re.search(r"k[\s\-]?pop|韓", folded, re.I) and (data.get("genre") == "kpop" or "kpop" in blob.casefold()):
        score += 1
    if re.search(r"christmas|xmas|聖誕", folded, re.I) and (
        data.get("genre") == "christmas" or re.search(r"christmas|xmas|聖誕", blob, re.I)
    ):
        score += 4
    for word in re.findall(r"[A-Za-z][A-Za-z0-9']{2,}|[\u3400-\u9fff]{2,}", folded):
        token = word.casefold()
        if token in {"the", "official", "audio", "song", "songs", "music", "kpop", "pop"}:
            continue
        if token in blob.casefold():
            score += 3
    return score


def _diverse_music(rows, limit):
    picked = []
    seen = set()
    for row in rows:
        artist = str(_payload(row).get("artist") or row.get("title") or "").casefold()
        if artist in seen:
            continue
        seen.add(artist)
        picked.append(row)
        if len(picked) >= limit:
            return picked
    for row in rows:
        if row in picked:
            continue
        picked.append(row)
        if len(picked) >= limit:
            break
    return picked


def _movie_line(row, lang):
    speech = _payload(row).get("speech") or {}
    if isinstance(speech, dict) and speech.get(lang):
        return str(speech[lang])
    if lang in ("yue", "nan") and isinstance(speech, dict) and speech.get("zh"):
        return str(speech["zh"])
    return (row.get("body") or "").strip()


def _alias_in(text, alias):
    alias = (alias or "").strip()
    if len(alias) < 2:
        return False
    if re.search(r"[\u3400-\u9fff]", alias):
        return alias in (text or "")
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text or "", re.I) is not None


def _match_quote(rows, text):
    found = []
    for row in rows:
        aliases = [row.get("title") or "", row.get("place") or ""]
        aliases.extend(_payload(row).get("aliases") or [])
        for alias in aliases:
            if _alias_in(text, alias):
                found.append((len(re.sub(r"\s+", "", alias)), row))
    if not found:
        return None
    return max(found, key=lambda item: item[0])[1]


def _speak_quote(row, lang):
    data = _payload(row)
    name = data.get("name") or row.get("title") or ""
    if data.get("kind") == "private" or data.get("public") is False:
        return {
            "zh": f"{name}尚未上市，沒有公開股價。",
            "yue": f"{name}未上市，冇公開股價。",
            "nan": f"{name}猶未上市，無公開股價。",
            "en": f"{name} is not publicly traded, so there is no stock price.",
        }.get(lang, f"{name}尚未上市，沒有公開股價。")
    price = float(data.get("price") or 0)
    if data.get("kind") == "index":
        shown = f"{price:,.0f}" if price >= 100 else f"{price:,.2f}"
        return {
            "zh": f"{name}是{shown}點。",
            "yue": f"{name}係{shown}點。",
            "nan": f"{name}是{shown}點。",
            "en": f"{name} is at {shown} points.",
        }.get(lang, f"{name}是{shown}點。")
    currency = str(data.get("currency") or "USD")
    unit = {"USD": "美元", "TWD": "台幣", "JPY": "日圓", "KRW": "韓元"}.get(currency, currency)
    shown = f"{price:,.2f}"
    if lang == "en":
        return f"{name} is at {shown} {currency}."
    if lang == "yue":
        return f"{name}嘅股價係{shown}{unit}。"
    if lang == "nan":
        return f"{name}的股價是{shown}{unit}。"
    return f"{name}的股價是{shown}{unit}。"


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
        if kind == "movie" or _MOVIE_ASK.search(text or ""):
            return "movie"
        if kind == "search":
            if _TECH_ASK.search(text or ""):
                return "tech"
            if _NEWS_ASK.search(text or ""):
                return "news"
            if _TRAVEL_ASK.search(text or ""):
                return "travel"
            return "tech"
        if kind == "quote":
            return "quote"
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
            want = "en" if lang == "en" else "zh"
            hits = [dict(row) for row in self.db.execute(
                "SELECT * FROM docs WHERE category=? AND lang=? ORDER BY id DESC LIMIT 80",
                ("joke", want),
            ).fetchall()]
            if not hits:
                hits = [dict(row) for row in self.db.execute(
                    "SELECT * FROM docs WHERE category=? ORDER BY id DESC LIMIT 80", ("joke",)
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

    def quote_rows(self):
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM docs WHERE category=? ORDER BY id", ("quote",)
        ).fetchall()]

    def quote_speech(self, text, lang="zh"):
        """Spoken price from the quote table, or None when this name is not stored."""
        rows = self.quote_rows()
        if not rows:
            return None
        hit = _match_quote(rows, text or "")
        if hit:
            return _speak_quote(hit, lang)
        rest = _QUOTE_FILLER.sub("", text or "")
        rest = re.sub(r"\s+", "", rest)
        if len(rest) >= 2:
            return None
        indexes = [row for row in rows if _payload(row).get("kind") == "index"]
        if not indexes:
            return None
        return "".join(_speak_quote(row, lang) for row in indexes)

    def movie_rows(self):
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM docs WHERE category=? ORDER BY id", ("movie",)
        ).fetchall()]

    def coffee_reply(self, text, lang="zh"):
        """Spoken line for a request to fetch coffee, from the script row when it is stored."""
        if not COFFEE_ASK.search(text or ""):
            return ""
        speech = {}
        try:
            row = self.db.execute(
                "SELECT payload FROM docs WHERE category=? AND title=? ORDER BY id DESC LIMIT 1",
                ("script", "拿咖啡"),
            ).fetchone()
        except sqlite3.Error:
            row = None
        if row:
            speech = _payload(dict(row)).get("speech") or {}
        if not isinstance(speech, dict) or not speech:
            speech = COFFEE_SPEECH
        return str(speech.get(lang) or speech.get("zh") or COFFEE_SPEECH["zh"])

    def movie_speech(self, text, lang="zh"):
        """Spoken now-playing or 2026 box-office line, or None when this is not a movie question."""
        if not _MOVIE_ASK.search(text or ""):
            return None
        rows = self.movie_rows()
        if not rows:
            return None
        want_year = bool(re.search(r"2026|今年|最火紅|最紅|最熱門|最賣座|最高|票房榜|top gross|biggest|most popular|hottest", text or "", re.I))
        markets = []
        if re.search(r"台灣|臺灣|\btaiwan\b", text or "", re.I):
            markets.append("tw")
        if re.search(r"韓國|南韓|\bkorea\b", text or "", re.I):
            markets.append("kr")
        if re.search(r"日本|\bjapan\b", text or "", re.I):
            markets.append("jp")
        if re.search(r"美國|好萊塢|荷里活|\b(?:us|u\.s\.|america|hollywood)\b", text or "", re.I):
            markets.append("us")
        if not markets and not want_year:
            markets = ["tw", "us", "kr", "jp"]
            want_year = True
        chosen = []
        if want_year:
            chosen.extend(row for row in rows if _payload(row).get("market") == "world")
        for market in markets:
            chosen.extend(row for row in rows if _payload(row).get("market") == market)
        if not chosen:
            chosen = rows[:1]
        parts = [_movie_line(row, lang) for row in chosen]
        parts = [part for part in parts if part and not _USELESS_MOVIE.search(part)]
        spoken = "".join(parts)
        return spoken or None

    def music_rows(self):
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM docs WHERE category=? ORDER BY id", ("music",)
        ).fetchall()]

    def _music_pool(self, text):
        rows = self.music_rows()
        if not rows:
            return []
        scored = [(_music_score(row, text), row) for row in rows]
        best = max(score for score, _ in scored)
        if best <= 1:
            # Christmas, J-pop, or another named genre must not be replaced by NEON / BLACKPINK.
            if re.search(
                r"christmas|xmas|聖誕|j[\s\-]?pop|日[文語]歌|西洋|英文歌|華語|中文歌|國語歌",
                text or "",
                re.I,
            ):
                return []
            pool = [row for row in rows if _payload(row).get("genre") == "kpop"]
            named = [
                row for row in pool
                if str(_payload(row).get("artist") or "").casefold()
                in {"a2o lite", "blackpink", "bts", "aespa", "rosé", "rose", "illit", "newjeans"}
            ]
            return named or pool or rows
        return [row for score, row in scored if score == best]

    def music_picks(self, text, limit=3):
        """Songs to try after a YouTube miss, preferring ones that already have a video id."""
        pool = list(self._music_pool(text))
        if not pool:
            return []

        def identified(row):
            data = _payload(row)
            return bool(data.get("video_id") or _video_id(row.get("source") or ""))

        ready = [row for row in pool if identified(row)]
        rest = [row for row in pool if row not in ready]
        random.shuffle(ready)
        random.shuffle(rest)
        picks = []
        for row in (ready + rest)[:limit]:
            data = _payload(row)
            title = row.get("title") or ""
            artist = data.get("artist") or ""
            picks.append({
                "title": title,
                "artist": artist,
                "query": data.get("query") or f"{artist} {title}".strip(),
                "video_id": str(data.get("video_id") or "") or _video_id(row.get("source") or ""),
                "genre": data.get("genre") or "kpop",
            })
        return picks

    def news_picks(self, limit=3):
        """Saved news clips to play when a live bulletin search misses."""
        rows = [
            row for row in self.music_rows()
            if _payload(row).get("genre") == "news"
        ]
        if not rows:
            return []
        random.shuffle(rows)
        picks = []
        for row in rows[:limit]:
            data = _payload(row)
            title = row.get("title") or "新聞"
            picks.append({
                "title": title,
                "artist": data.get("artist") or "",
                "query": data.get("query") or title,
                "video_id": str(data.get("video_id") or "") or _video_id(row.get("source") or ""),
                "genre": "news",
            })
        return picks

    def music_speech(self, text, lang="zh"):
        """Spoken list of popular songs from the catalog."""
        pool = self._music_pool(text)
        if not pool:
            return ""
        parts = []
        for row in _diverse_music(pool, 5):
            artist = _payload(row).get("artist") or ""
            title = row.get("title") or ""
            parts.append(f"{title}（{artist}）" if artist else title)
        joined = "、".join(parts)
        return {
            "zh": f"熱門的有：{joined}。跟我說播歌名，或播 BLACKPINK、播 A2O NEON，我就去 YouTube 找。",
            "yue": f"熱門嘅有：{joined}。你講播歌名，或者播 BLACKPINK、播 A2O NEON，我就去 YouTube 搵。",
            "nan": f"熱門的有：{joined}。你講播歌名，抑是播 BLACKPINK、播 A2O NEON，我就去 YouTube 揣。",
            "en": f"Popular songs include: {joined}. Say a title, or play BLACKPINK, or play A2O NEON, and I'll get it from YouTube.",
        }.get(lang, f"熱門的有：{joined}。")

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
        if kind == "movie" or _MOVIE_ASK.search(text or ""):
            spoken = self.movie_speech(text, lang)
            if not spoken:
                return None
            return {
                "category": "movie",
                "quick": spoken,
                "results": [{
                    "title": "知識庫電影",
                    "url": "knowledge://movie",
                    "snippet": spoken,
                }],
                "as_of": self.refreshed_at(),
            }
        if kind == "quote":
            spoken = self.quote_speech(text, lang)
            if not spoken:
                return None
            return {
                "category": "quote",
                "quick": spoken,
                "results": [{
                    "title": "知識庫股價",
                    "url": "knowledge://quote",
                    "snippet": spoken,
                }],
                "as_of": self.refreshed_at(),
            }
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
