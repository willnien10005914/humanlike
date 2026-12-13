"""Voice-command music agent. Saved tracks are skills; a title asks for a new one."""
import json
import logging
import random
import re
import shutil
import subprocess
import sys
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
    r"^(?:播放|點播|播|放|聽|來).{0,4}(?:音樂|歌曲|首歌)$|"
    r"^(?:隨機|隨便).{0,6}(?:音樂|歌曲|首歌)$|"
    r"^play(?:some)?music$",
    re.I,
)
NAMED = re.compile(r"^(?:播放|點播|播一首|放一首|聽一首|來一首|play|播(?!音樂|歌))\s*(.*)$", re.I)
POLITE = re.compile(r"^(?:請|幫我|可以|我想|想要|想|來|給我|你|麻煩)+")
GENERIC_QUERY = re.compile(r"^(?:音樂|歌曲|首歌|一首歌|歌|music|song|songs)$", re.I)
NEWS_PLAY = re.compile(
    r"^(?:播放|播|放|聽).{0,8}(?:新聞|快訊|breaking)|"
    r"(?:cnn|bbc).{0,16}(?:新聞|news|podcast)|"
    r"^play(?:the)?(?:breaking)?news$",
    re.I,
)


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


class MusicAgent:
    def __init__(self, directory):
        self.directory = Path(directory)

    def interpret(self, text):
        """Pick a skill. `saved` plays the library; `title` fetches that song."""
        stripped = POLITE.sub("", text.strip())
        compact = re.sub(r"[\W_]+", "", stripped, flags=re.UNICODE)
        if NEWS_PLAY.search(compact):
            return {"skill": "news"}
        if GENERIC.search(compact):
            return {"skill": "saved"}
        match = NAMED.match(stripped)
        if not match:
            return None
        query = re.sub(r"(?:這首|這首歌|給我聽|好嗎|一下)+$", "", match.group(1)).strip(" ，,。.!！？?、")
        if len(query) < 2 or GENERIC_QUERY.fullmatch(re.sub(r"[\W_]+", "", query)):
            return {"skill": "saved"}
        return {"skill": "title", "query": query[:60]}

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

    def cached(self, query):
        needle = query.casefold()
        for track in self.tracks():
            title = track["title"].casefold()
            if needle in title or title in needle:
                return track
        return None

    def _search(self, query):
        completed = _run([
            _tool("yt-dlp"), "--flat-playlist", "--no-warnings", "-J", f"ytsearch6:{query[:120]}",
        ], 25)
        if not completed:
            return None
        try:
            entries = json.loads(completed.stdout).get("entries") or []
        except json.JSONDecodeError:
            return None
        playable = []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("id") or not entry.get("title"):
                continue
            title = str(entry["title"]).strip()
            if len(title) < 8:
                continue
            duration = entry.get("duration") or 0
            if duration and not 45 <= duration <= 1800:
                continue
            entry["title"] = title
            playable.append(entry)
        playable.sort(key=lambda item: 0 if re.search(r"official|audio|bulletin|podcast|音源", item["title"], re.I) else 1)
        return playable[0] if playable else None

    def _store(self, entry, genre):
        video = re.sub(r"[^A-Za-z0-9_-]", "", str(entry["id"]))[:16]
        if not video:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        audio = next((path for path in self.directory.glob(video + ".*")
                      if path.suffix.lower() in {".m4a", ".webm", ".opus", ".mp3", ".mp4", ".wav"}), None)
        if audio is None:
            fetched = _run([
                _tool("yt-dlp"), "-f", "ba[ext=m4a]/ba/b", "--no-playlist", "--no-warnings",
                "-o", str(self.directory / f"{video}.%(ext)s"),
                f"https://www.youtube.com/watch?v={video}",
            ], 90)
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

    def find_popular(self):
        data = self._catalog()
        genre, query = POPULAR[data.get("next", 0) % len(POPULAR)]
        entry = self._search(query)
        if not entry:
            return None
        saved = self._store(entry, genre)
        if saved:
            data = self._catalog()
            data["next"] = data.get("next", 0) + 1
            self._write(data)
        return saved

    def find_title(self, query):
        entry = self._search(f"{query} official audio")
        if not entry:
            return None
        return self._store(entry, "request")

    def find_breaking(self):
        """One CNN, BBC, or podcast bulletin. The caller trims it to about a minute."""
        data = self._catalog()
        query = BREAKING[data.get("news_next", 0) % len(BREAKING)]
        entry = self._search(query)
        if not entry:
            return None
        saved = self._store(entry, "news")
        if saved:
            data = self._catalog()
            data["news_next"] = data.get("news_next", 0) + 1
            self._write(data)
        return saved

    def render(self, track, *, start=0, seconds=300):
        """24 kHz mono PCM. News asks for roughly one minute."""
        source = self.directory / track["file"]
        args = [_tool("ffmpeg"), "-v", "error"]
        if start:
            args += ["-ss", str(start)]
        args += ["-t", str(seconds), "-i", str(source), "-ac", "1", "-ar", "24000", "-f", "s16le", "pipe:1"]
        try:
            completed = subprocess.run(args, check=True, capture_output=True, timeout=60)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            LOG.warning("Audio decode failed (%s)", type(exc).__name__)
            return b""
        return completed.stdout


class CommandAgent(MusicAgent):
    """Music and breaking-news playback are skills of this one command agent."""
