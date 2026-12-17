"""Voice-command music agent. Saved tracks are skills; a title asks for a new one."""
import io
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

LOG = logging.getLogger(__name__)
POPULAR = (
    ("kpop", "kpop official audio"),
    ("western", "western pop hit official audio"),
    ("japanese", "jpop official audio"),
    ("chinese", "華語流行 官方音源"),
)
BREAKING = (
    "CNN breaking news",
    "BBC news bulletin",
    "BBC global news podcast",
)
GENERIC = re.compile(
    r"^(?:播放|點播|播|放|聽|來).{0,6}(?:一個|一首|首)?(?:音樂|歌曲|首歌)$|"
    r"^(?:隨機|隨便).{0,6}(?:音樂|歌曲|首歌)$|"
    r"^(?:please)?play(?:some|a|an)?(?:music|song)$|"
    r"^(?:播放|點播|播|放|聽|來).{0,6}(?:一首)?(?:輕鬆|輕快|放鬆|快樂|開心|安靜|舒緩)(?:的)?(?:音樂|歌曲|歌)$",
    re.I,
)
MOOD = re.compile(r"^(?:輕鬆|輕快|放鬆|快樂|開心|安靜|舒緩)(?:的)?(?:音樂|歌曲|歌)?$")
NAMED = re.compile(
    r"^(?:播放|點播|播一首|放一首|聽一首|來一首|播首|放首|聽首|來首|play|播(?!音樂|歌)|放(?!鬆))\s*(.*)$",
    re.I,
)
GENRE_QUERY = (
    (re.compile(r"k[\s\-]?pop(?:op)?|韓[語文團](?:流行|音樂|歌)?", re.I), "kpop official audio"),
    (re.compile(r"christmas|xmas|聖誕", re.I), "christmas songs official audio"),
    (re.compile(r"j[\s\-]?pop|日[文語]歌", re.I), "jpop official audio"),
    (re.compile(r"西洋|英文歌", re.I), "western pop hit official audio"),
    (re.compile(r"華語|中文歌|國語歌", re.I), "華語流行 官方音源"),
)
CATALOG_QUERIES = frozenset(query for _, query in GENRE_QUERY)
ARTIST_QUERY = (
    (re.compile(r"(?<![A-Za-z0-9])black\s*pink(?![A-Za-z0-9])", re.I), "BLACKPINK"),
    (re.compile(
        r"(?<![A-Za-z0-9])a\s*2\s*[o0](?:\s*lite)?(?![A-Za-z0-9])|(?<![A-Za-z0-9])neon(?![A-Za-z0-9])",
        re.I,
    ), "A2O LITE NEON"),
)
_ARTIST_FILLER = re.compile(
    r"播放|點播|播|放|聽|play|音樂|歌曲|歌|的|一首|一個|一下|給我|lite|official|audio",
    re.I,
)
POLITE = re.compile(
    r"^(?:那|那麼|請|幫我|可以|能不能|可不可以|我想|想要|想|來|給我|你|妳|麻煩)+"
)
GENERIC_QUERY = re.compile(r"^(?:音樂|歌曲|首歌|一首歌|一個音樂|歌|music|song|songs)$", re.I)
CHRISTMAS = re.compile(r"chris\w{0,3}mas|xmas|聖誕", re.I)
SONG_SWITCH = re.compile(
    r"換一?首|換別|別的一首|另一首|其他首|下一首|another|different song|next song",
    re.I,
)
NEWS_PLAY = re.compile(
    r"^(?:播放|播|放|聽).{0,8}(?:新聞|快訊|breaking)|"
    r"(?:cnn|bbc).{0,16}(?:新聞|news|podcast)|"
    r"^play(?:the)?(?:breaking)?news$",
    re.I,
)


def artist_request(text):
    """Map A2O NEON / BLACKPINK onto a YouTube search, including a song title after the artist."""
    for pattern, mapped in ARTIST_QUERY:
        if not pattern.search(text or ""):
            continue
        rest = pattern.sub(" ", text)
        rest = _ARTIST_FILLER.sub(" ", rest)
        rest = re.sub(r"[\W_]+", " ", rest, flags=re.UNICODE).strip()
        if mapped == "A2O LITE NEON" and rest and not re.fullmatch(r"neon", rest, re.I):
            continue
        if not rest or re.fullmatch(r"neon", rest, re.I):
            return mapped
        return f"{mapped} {rest}"[:60]
    return ""


def audio_query(query):
    text = (query or "").strip()
    if re.search(r"official|音源|\baudio\b", text, re.I):
        return text[:140]
    return f"{text} official audio"[:140]


def _node():
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/usr/bin/node", "/usr/local/bin/node"):
        if Path(candidate).is_file():
            return candidate
    return ""


def _ytdlp(*args):
    command = [_tool("yt-dlp")]
    node = _node()
    if node:
        command += ["--js-runtimes", f"node:{node}"]
    command += list(args)
    return command


def _tool(name):
    sibling = Path(sys.executable).with_name(name)
    if sibling.is_file():
        return str(sibling)
    return shutil.which(name) or name


def _run(args, timeout):
    try:
        return subprocess.run(args, check=True, capture_output=True, timeout=timeout, text=True)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", "") or ""
        LOG.warning("Command failed (%s) %s", type(exc).__name__, detail[-180:].replace("\n", " "))
        return None


def progress_percent(line):
    """yt-dlp prints `[download]  12.5%` when `--newline` is set."""
    match = re.search(r"\[download\]\s+(\d+(?:\.\d+)?)%", line or "")
    return float(match.group(1)) if match else None


def pcm_from_wav(blob):
    """This Jetson's ffmpeg has a wav muxer and no raw s16le muxer."""
    try:
        with wave.open(io.BytesIO(blob)) as src:
            return src.readframes(src.getnframes())
    except (wave.Error, EOFError):
        return b""


def choose_entry(entries):
    """Skip livestreams and tiny titles. Prefer an official audio upload."""
    playable = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("id") or not entry.get("title"):
            continue
        title = str(entry["title"]).strip()
        if len(title) < 8:
            continue
        try:
            duration = float(entry.get("duration"))
        except (TypeError, ValueError):
            continue
        if not 45 <= duration <= 1800:
            continue
        entry["title"] = title
        playable.append(entry)
    playable.sort(key=lambda item: 0 if re.search(r"official|audio|bulletin|podcast|音源", item["title"], re.I) else 1)
    return playable[0] if playable else None


class MusicAgent:
    def __init__(self, directory):
        self.directory = Path(directory)

    def interpret(self, text):
        """Pick a skill. `saved` plays the library; `title` fetches that song."""
        stripped = POLITE.sub("", text.strip())
        stripped = re.sub(r"[嗎呢啊呀吧喔哦～~？?！!。.\s]+$", "", stripped)
        compact = re.sub(r"[\W_]+", "", stripped, flags=re.UNICODE)
        if NEWS_PLAY.search(compact):
            return {"skill": "news"}
        if CHRISTMAS.search(stripped) or CHRISTMAS.search(compact):
            return {
                "skill": "christmas",
                "switch": bool(SONG_SWITCH.search(stripped)),
                "query": "christmas songs official audio",
            }
        if GENERIC.search(compact):
            return {"skill": "saved"}
        if (artist := artist_request(stripped)):
            return {"skill": "title", "query": artist}
        # Bare genre replies after「想聽哪種」:「kpop」「聖誕歌」.
        for pattern, mapped in GENRE_QUERY:
            if not pattern.search(stripped):
                continue
            rest = pattern.sub(" ", stripped)
            rest = re.sub(
                r"播放|點播|播|放|聽|play|音樂|歌曲|歌|的|一首|一個|一下|給我",
                " ",
                rest,
                flags=re.I,
            )
            rest = re.sub(r"\b(?:song|songs|music)\b", " ", rest, flags=re.I)
            if not re.sub(r"[\W_]+", "", rest, flags=re.UNICODE):
                return {"skill": "title", "query": mapped}
        match = NAMED.match(stripped)
        if not match:
            return None
        query = re.sub(r"(?:這首|這首歌|給我聽|好嗎|一下)+$", "", match.group(1)).strip(" ，,。.!！？?、嗎呢")
        query = re.sub(r"(?:的)?(?:歌曲|音樂|歌)$", "", query).strip()
        # 「放輕鬆」means relax, not play music. Mood+music is handled by GENERIC above.
        if re.fullmatch(r"放輕鬆(?:點|一下)?", stripped):
            return None
        if MOOD.fullmatch(query) or query in {"輕鬆", "輕鬆點", "輕鬆一下", "放鬆", "快樂", "安靜"}:
            return {"skill": "saved"}
        if len(query) < 2 or GENERIC_QUERY.fullmatch(re.sub(r"[\W_]+", "", query)):
            return {"skill": "saved"}
        if re.fullmatch(r"(?:熱門|流行|韓|韓國)(?:的)?", query):
            return {"skill": "title", "query": "kpop official audio"}
        if (artist := artist_request(query)):
            return {"skill": "title", "query": artist}
        for pattern, mapped in GENRE_QUERY:
            if pattern.search(query):
                return {"skill": "title", "query": mapped}
        return {"skill": "title", "query": query[:60]}

    def forget(self, track):
        """Drop a file that cannot be decoded so the next request downloads again."""
        if not track:
            return
        data = self._catalog()
        data["tracks"] = [item for item in data["tracks"] if item.get("id") != track.get("id")]
        self._write(data)
        path = self.directory / str(track.get("file") or "")
        if path.is_file():
            path.unlink()

    def _catalog(self):
        file = self.directory / "library.json"
        if not file.is_file():
            return {"next": 0, "tracks": []}
        try:
            data = json.loads(file.read_text())
        except (OSError, json.JSONDecodeError):
            return {"next": 0, "tracks": []}
        data.setdefault("tracks", [])
        data.setdefault("next", 0)
        return data

    def _write(self, data):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / "library.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False))
        temporary.replace(target)

    def tracks(self):
        return [dict(item) for item in self._catalog()["tracks"]
                if (self.directory / item.get("file", "")).is_file()]

    def choose(self):
        found = [track for track in self.tracks() if track.get("genre") != "news"]
        return random.choice(found) if found else None

    def choose_kpop(self):
        found = [track for track in self.tracks() if track.get("genre") == "kpop"]
        return random.choice(found) if found else None

    def christmas_first(self):
        """The pre-downloaded All I Want clip, else any saved Christmas track."""
        found = [
            track for track in self.tracks()
            if track.get("genre") == "christmas" or CHRISTMAS.search(track.get("title") or "")
        ]
        for track in found:
            if "all i want" in track.get("title", "").casefold():
                return track
        return found[0] if found else None

    def cached(self, query):
        needle = query.casefold()
        for track in self.tracks():
            title = track["title"].casefold()
            if needle in title or title in needle:
                return track
        return None

    def _search(self, query):
        completed = _run(_ytdlp(
            "--flat-playlist", "--no-warnings", "-J", f"ytsearch6:{query[:120]}",
        ), 40)
        if not completed:
            # First search after boot often dies while yt-dlp warms its player cache.
            completed = _run(_ytdlp(
                "--flat-playlist", "--no-warnings", "-J", f"ytsearch6:{query[:120]}",
            ), 40)
        if not completed:
            return None
        try:
            entries = json.loads(completed.stdout).get("entries") or []
        except json.JSONDecodeError:
            return None
        return choose_entry(entries)

    def _download(self, video, on_progress):
        command = _ytdlp(
            "-f", "ba[acodec=opus]/251/250/249/ba", "--no-playlist", "--newline",
            "-o", str(self.directory / f"{video}.%(ext)s"),
            f"https://www.youtube.com/watch?v={video}",
        )
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            LOG.warning("Command failed (%s)", type(exc).__name__)
            return False
        last = -1.0
        try:
            for line in process.stdout:
                percent = progress_percent(line)
                if percent is None or not on_progress or (percent - last < 4 and percent < 100):
                    continue
                last = percent
                on_progress(percent)
            return process.wait(timeout=90) == 0
        except subprocess.TimeoutExpired:
            process.kill()
            LOG.warning("Command failed (TimeoutExpired)")
            return False

    def _store(self, entry, genre, on_progress=None):
        video = re.sub(r"[^A-Za-z0-9_-]", "", str(entry["id"]))[:16]
        if not video:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        audio = next((path for path in self.directory.glob(video + ".*")
                      if path.suffix.lower() in {".m4a", ".webm", ".opus", ".mp3", ".mp4", ".wav"}), None)
        if audio is not None and not self.render({"file": audio.name}, seconds=1):
            audio.unlink()
            audio = None
        if audio is None:
            fetched = self._download(video, on_progress)
            audio = next((path for path in self.directory.glob(video + ".*")
                          if path.suffix.lower() in {".m4a", ".webm", ".opus", ".mp3", ".mp4", ".wav"}), None)
            if not fetched or audio is None:
                return None
        data = self._catalog()
        title = str(entry["title"])[:120]
        record = {"id": video, "title": title, "genre": genre, "file": audio.name}
        data["tracks"] = [item for item in data["tracks"] if item.get("id") != video]
        data["tracks"].append(record)
        data["tracks"] = data["tracks"][-24:]
        self._write(data)
        return record

    def find_popular(self, on_progress=None):
        data = self._catalog()
        genre, query = POPULAR[data.get("next", 0) % len(POPULAR)]
        entry = self._search(query)
        if not entry:
            return None
        saved = self._store(entry, genre, on_progress)
        if saved:
            data = self._catalog()
            data["next"] = data.get("next", 0) + 1
            self._write(data)
        return saved

    def find_title(self, query, on_progress=None, genre=""):
        entry = self._search(audio_query(query))
        if not entry:
            return None
        if not genre:
            genre = "kpop" if re.search(r"kpop|blackpink|a2o|neon", query or "", re.I) else "request"
        return self._store(entry, genre, on_progress)

    def find_known(self, picks, on_progress=None):
        """Play a knowledge-base song. A stored YouTube id is tried before a new search."""
        for pick in list(picks or [])[:3]:
            title = str(pick.get("title") or "song")[:120]
            genre = pick.get("genre") or "kpop"
            video = re.sub(r"[^A-Za-z0-9_-]", "", str(pick.get("video_id") or ""))[:16]
            if video:
                saved = self._store({"id": video, "title": title}, genre, on_progress)
                if saved:
                    return saved
            query = str(pick.get("query") or f"{pick.get('artist') or ''} {title}").strip()
            if not query:
                continue
            saved = self.find_title(query, on_progress, genre=genre)
            if saved:
                return saved
        return None

    def find_breaking(self, on_progress=None):
        """One CNN, BBC, or podcast bulletin. The caller trims it to about a minute."""
        data = self._catalog()
        query = BREAKING[data.get("news_next", 0) % len(BREAKING)]
        entry = self._search(query)
        if not entry:
            return None
        saved = self._store(entry, "news", on_progress)
        if saved:
            data = self._catalog()
            data["news_next"] = data.get("news_next", 0) + 1
            self._write(data)
        return saved

    def probe(self, track):
        return bool(self.render(track, seconds=1))

    def render(self, track, *, start=0, seconds=300):
        """Mono PCM at playback_rate (16 or 24 kHz). News asks for roughly one minute."""
        source = self.directory / track["file"]
        rate = int(getattr(self, "playback_rate", None) or 24000)
        if rate not in (16000, 24000):
            rate = 24000
        args = [_tool("ffmpeg"), "-v", "error"]
        if start:
            args += ["-ss", str(start)]
        args += ["-t", str(seconds), "-i", str(source), "-ac", "1", "-ar", str(rate), "-f", "wav", "pipe:1"]
        try:
            completed = subprocess.run(args, check=True, capture_output=True, timeout=90)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            LOG.warning("Audio decode failed (%s)", type(exc).__name__)
            return b""
        return pcm_from_wav(completed.stdout)


class CommandAgent(MusicAgent):
    """Music and breaking-news playback are skills of this one command agent."""
