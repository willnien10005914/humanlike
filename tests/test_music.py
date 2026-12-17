import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import io
import wave

from music import MusicAgent, audio_query, choose_entry, pcm_from_wav, progress_percent


class MusicAgentTests(unittest.TestCase):
    def test_commands_choose_a_skill(self):
        agent = MusicAgent(Path(tempfile.mkdtemp()))
        self.assertEqual(agent.interpret("播音樂"), {"skill": "saved"})
        self.assertEqual(agent.interpret("請幫我放一首歌"), {"skill": "saved"})
        self.assertEqual(agent.interpret("那你可以播一個音樂嗎？"), {"skill": "saved"})
        self.assertEqual(agent.interpret("play some music"), {"skill": "saved"})
        self.assertEqual(agent.interpret("please play music"), {"skill": "saved"})
        self.assertEqual(agent.interpret("播一首輕鬆的音樂"), {"skill": "saved"})
        self.assertEqual(agent.interpret("放輕鬆的歌"), {"skill": "saved"})
        self.assertEqual(agent.interpret("播放七里香"), {"skill": "title", "query": "七里香"})
        self.assertEqual(agent.interpret("播 Supernova"), {"skill": "title", "query": "Supernova"})
        self.assertEqual(agent.interpret("我想聽聖誕歌"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("請你找音樂播有關christmas的歌"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("請你找音樂播有關christamas的歌"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("播一首chrismas的歌"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("聖誕歌換一首"), {
            "skill": "christmas", "switch": True, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("播kpop"), {"skill": "title", "query": "kpop official audio"})
        self.assertEqual(agent.interpret("kpop"), {"skill": "title", "query": "kpop official audio"})
        self.assertEqual(agent.interpret("播 blackpink"), {"skill": "title", "query": "BLACKPINK"})
        self.assertEqual(agent.interpret("blackpink"), {"skill": "title", "query": "BLACKPINK"})
        self.assertEqual(agent.interpret("播 A20 NEON"), {"skill": "title", "query": "A2O LITE NEON"})
        self.assertEqual(agent.interpret("播放 A2O LITE"), {"skill": "title", "query": "A2O LITE NEON"})
        self.assertEqual(agent.interpret("播 neon"), {"skill": "title", "query": "A2O LITE NEON"})
        self.assertEqual(audio_query("BLACKPINK"), "BLACKPINK official audio")
        self.assertEqual(audio_query("kpop official audio"), "kpop official audio")
        self.assertEqual(agent.interpret("K popop"), {"skill": "title", "query": "kpop official audio"})
        self.assertEqual(agent.interpret("放一首 Christmas"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("christmas songs"), {
            "skill": "christmas", "switch": False, "query": "christmas songs official audio",
        })
        self.assertEqual(agent.interpret("播新聞"), {"skill": "news"})
        self.assertEqual(agent.interpret("播放 CNN 新聞"), {"skill": "news"})
        self.assertIsNone(agent.interpret("放輕鬆"))
        self.assertIsNone(agent.interpret("今天有什麼新聞"))
        self.assertIsNone(agent.interpret("講個笑話"))
        self.assertIsNone(agent.interpret("你現在有什麼音樂可以播？"))

    def test_saved_skill_is_random_and_titles_are_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.wav").write_bytes(b"a")
            (root / "b.wav").write_bytes(b"b")
            (root / "library.json").write_text(json.dumps({"next": 0, "tracks": [
                {"id": "a", "title": "Supernova", "genre": "kpop", "file": "a.wav"},
                {"id": "b", "title": "七里香", "genre": "chinese", "file": "b.wav"},
            ]}))
            agent = MusicAgent(root)
            self.assertEqual(agent.cached("七里")["id"], "b")
            self.assertIn(agent.choose()["id"], {"a", "b"})
            with patch.object(agent, "_search", return_value={"id": "abc123", "title": "New Song", "duration": 180}):
                with patch.object(agent, "_store", return_value={"id": "abc123", "title": "New Song", "file": "abc123.wav"}) as store:
                    self.assertEqual(agent.find_title("New Song")["title"], "New Song")
                    store.assert_called_once()
                    self.assertEqual(agent.find_popular()["id"], "abc123")

    def test_catalog_video_is_used_before_another_search(self):
        agent = MusicAgent(Path(tempfile.mkdtemp()))
        with patch.object(agent, "_store", return_value={"id": "KGK2KZOFAPE", "title": "NEON", "file": "a.webm"}) as store:
            with patch.object(agent, "_search") as search:
                got = agent.find_known([{
                    "title": "NEON", "video_id": "KGK2KZOFAPE", "genre": "kpop",
                    "query": "A2O LITE NEON official audio",
                }])
        self.assertEqual(got["title"], "NEON")
        search.assert_not_called()
        store.assert_called_once()

    def test_progress_and_playable_audio(self):
        self.assertEqual(progress_percent("[download]  42.5% of 3.00MiB"), 42.5)
        self.assertIsNone(progress_percent("Destination: song.m4a"))
        self.assertIsNone(choose_entry([{"id": "live", "title": "CNN Live News", "duration": None}]))
        self.assertEqual(choose_entry([
            {"id": "short", "title": "Pop", "duration": 20},
            {"id": "ok", "title": "Official Audio Track", "duration": 200},
        ])["id"], "ok")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as src:
            src.setnchannels(1)
            src.setsampwidth(2)
            src.setframerate(24000)
            src.writeframes(b"\x01\x02" * 8)
        self.assertEqual(pcm_from_wav(buffer.getvalue()), b"\x01\x02" * 8)


if __name__ == "__main__":
    unittest.main()
