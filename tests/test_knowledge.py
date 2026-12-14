import tempfile
import unittest
from pathlib import Path

from knowledge import Knowledge, format_as_of, offline_preface


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = Knowledge(Path(self.folder.name) / "kb.sqlite")

    def tearDown(self):
        self.store.close()
        self.folder.cleanup()

    def test_weather_rag_mentions_version(self):
        self.store.replace_category("weather", [{
            "title": "高雄天氣",
            "body": "高雄現在 28 度，晴天，沒有下雨。",
            "place": "高雄",
            "payload": {"place": "高雄", "temperature": 28, "precipitation": 0, "code": 0},
        }], refreshed_at="2026-12-14T08:15:00")
        hit = self.store.offline_answer("高雄會不會下雨", "zh", kind="weather", place="高雄")
        self.assertIsNotNone(hit)
        self.assertIn("沒有網路", hit["quick"])
        self.assertIn("8點15分", hit["quick"])
        self.assertIn("28", hit["quick"])

    def test_news_and_tech_search(self):
        self.store.replace_category("tech", [{
            "title": "台積電進度",
            "body": "台積電公布先進製程產能規劃。",
            "source": "https://example.test/tsmc",
        }], refreshed_at="2026-12-14T08:00:00")
        hit = self.store.offline_answer("有什麼科技新聞", "zh", kind="search")
        self.assertEqual(hit["category"], "tech")
        self.assertTrue(hit["results"])
        self.assertIn("台積電", hit["results"][0]["snippet"])
        self.assertTrue(hit["preface"].startswith("因為現在沒有網路"))

    def test_travel_and_joke(self):
        self.store.replace_category("travel", [{
            "title": "台南旅遊",
            "body": "台南早上安平，中午牛肉湯，傍晚漁光島。",
            "place": "台南",
        }], refreshed_at="2026-12-14T08:00:00")
        self.store.replace_category("joke", [{
            "title": "笑話1",
            "body": "電梯很有禮貌，因為它總是請人先走。",
        }], refreshed_at="2026-12-14T08:00:00")
        travel = self.store.offline_answer("推薦旅遊景點", "zh", kind="travel")
        self.assertEqual(travel["kind"], "travel")
        self.assertIn("台南", travel["results"][0]["snippet"])
        joke = self.store.offline_answer("講個笑話", "zh", kind="joke")
        self.assertIn("電梯", joke["quick"])

    def test_as_of_formatting(self):
        self.assertEqual(format_as_of("2026-12-14T07:05:00"), "12月14日7點05分")
        self.assertIn("沒有網路", offline_preface("zh", "12月14日7點05分"))

    def test_version_line(self):
        self.store.replace_category("news", [{
            "title": "快訊",
            "body": "測試新聞。",
        }], refreshed_at="2026-12-14T15:26:00")
        line = self.store.version_line("zh")
        self.assertIn("15點26分", line)
        self.assertIn("news", line)

    def test_music_and_us_weather(self):
        self.store.replace_category("music", [{
            "title": "告白氣球",
            "body": "告白氣球，演唱：周杰倫",
        }], refreshed_at="2026-12-14T08:00:00")
        hit = self.store.offline_answer("有什麼流行歌", "zh", kind="music")
        self.assertIn("告白氣球", hit["quick"])
        self.assertIn("知識是到", hit["quick"])
        self.store.replace_category("weather", [{
            "title": "紐約天氣",
            "body": "紐約現在 5 度，陰天，沒有下雨。",
            "place": "紐約",
            "payload": {"place": "紐約", "temperature": 5, "precipitation": 0, "code": 3},
        }], refreshed_at="2026-12-14T08:00:00")
        weather = self.store.offline_answer("紐約天氣", "zh", kind="weather", place="紐約")
        self.assertIn("紐約", weather["quick"])
        self.assertIn("5", weather["quick"])
