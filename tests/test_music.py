import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from music import MusicAgent


class MusicAgentTests(unittest.TestCase):
    def test_commands_choose_a_skill(self):
        agent = MusicAgent(Path(tempfile.mkdtemp()))
        self.assertEqual(agent.interpret("播音樂"), {"skill": "saved"})
        self.assertEqual(agent.interpret("請幫我放一首歌"), {"skill": "saved"})
        self.assertEqual(agent.interpret("play some music"), {"skill": "saved"})
        self.assertEqual(agent.interpret("播放七里香"), {"skill": "title", "query": "七里香"})
        self.assertEqual(agent.interpret("播 Supernova"), {"skill": "title", "query": "Supernova"})
        self.assertEqual(agent.interpret("播新聞"), {"skill": "news"})
        self.assertEqual(agent.interpret("播放 CNN 新聞"), {"skill": "news"})
        self.assertIsNone(agent.interpret("放輕鬆"))
        self.assertIsNone(agent.interpret("今天有什麼新聞"))
        self.assertIsNone(agent.interpret("講個笑話"))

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


if __name__ == "__main__":
    unittest.main()
