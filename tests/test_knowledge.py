import tempfile
import unittest
from pathlib import Path

from knowledge import Knowledge, format_as_of, offline_preface
from knowledge_agent import QUOTE_TARGETS


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = Knowledge(Path(self.folder.name) / "kb.sqlite")

    def tearDown(self):
        self.store.close()
        self.folder.cleanup()

    def test_quote_matches_company_and_market(self):
        self.store.replace_category("quote", [
            {
                "title": "NVIDIA",
                "body": "NVIDIA的股價是100.00美元。",
                "place": "NVIDIA",
                "payload": {
                    "name": "NVIDIA", "kind": "stock", "public": True,
                    "price": 100, "currency": "USD", "aliases": ["NVIDIA", "輝達"],
                },
            },
            {
                "title": "SpaceX",
                "body": "SpaceX尚未上市，沒有公開股價。",
                "place": "SpaceX",
                "payload": {
                    "name": "SpaceX", "kind": "private", "public": False,
                    "aliases": ["SpaceX", "Space X"],
                },
            },
            {
                "title": "台灣加權指數",
                "body": "台灣加權指數是20000點。",
                "place": "台灣加權指數",
                "payload": {
                    "name": "台灣加權指數", "kind": "index", "public": True,
                    "price": 20000, "currency": "TWD", "aliases": ["台灣股市", "台股"],
                },
            },
        ])
        nvidia = self.store.offline_answer("請查一下 nvidia 的股價", "zh", kind="quote")
        self.assertIn("100.00", nvidia["quick"])
        self.assertNotIn("沒有網路", nvidia["quick"])
        spacex = self.store.quote_speech("請查一下space X的股價", "zh")
        self.assertIn("尚未上市", spacex)
        market = self.store.quote_speech("請查一下今天的股市", "zh")
        self.assertIn("20000", market.replace(",", ""))

    def test_spacex_and_anthropic_are_listed_quotes(self):
        targets = {item["name"]: item for item in QUOTE_TARGETS}
        self.assertEqual(targets["SpaceX"]["symbol"], "SPCX")
        self.assertEqual(targets["SpaceX"]["kind"], "stock")
        self.assertEqual(targets["Anthropic"]["symbol"], "ANT")
        self.assertEqual(targets["Anthropic"]["kind"], "stock")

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

    def test_joke_prefers_user_language(self):
        self.store.replace_category("joke", [
            {"title": "en", "body": "The fish was afraid of getting hooked online.", "lang": "en"},
            {"title": "zh", "body": "電梯很有禮貌，因為它總是請人先走。", "lang": "zh"},
        ], refreshed_at="2026-12-14T08:00:00")
        for _ in range(6):
            spoken = self.store.offline_answer("講個笑話", "zh", kind="joke")["quick"]
            self.assertIn("電梯", spoken)
            self.assertNotIn("fish", spoken.lower())

    def test_movie_speech_picks_market_or_year(self):
        self.store.replace_category("movie", [
            {
                "title": "台灣上映",
                "body": "台灣目前最賣座的新片是高寮大劫。",
                "payload": {"market": "tw", "speech": {"zh": "台灣目前最賣座的新片是高寮大劫。"}},
            },
            {
                "title": "2026",
                "body": "2026年全球最賣座是蜘蛛人：重生日。",
                "payload": {"market": "world", "speech": {"zh": "2026年全球最賣座是蜘蛛人：重生日。"}},
            },
        ], refreshed_at="2026-12-15T22:00:00")
        taiwan = self.store.movie_speech("台灣最近有什麼電影上映", "zh")
        self.assertIn("高寮大劫", taiwan)
        self.assertNotIn("蜘蛛人", taiwan)
        year = self.store.movie_speech("2026最紅的電影", "zh")
        self.assertIn("蜘蛛人", year)
        self.assertNotIn("高寮大劫", year)
        self.assertIsNone(self.store.movie_speech("今天天氣如何", "zh"))

    def test_movie_speech_bypasses_useless_cache(self):
        # Fresh-but-useless cache (names no movie) must not be served, however
        # new it is; a line naming a real movie still answers.
        self.store.replace_category("movie", [
            {
                "title": "台灣上映",
                "body": "查不到重點電影。",
                "payload": {"market": "tw", "speech": {"zh": "查不到重點電影。"}},
            },
            {
                "title": "2026",
                "body": "2026年全球最賣座是蜘蛛人：重生日。",
                "payload": {"market": "world", "speech": {"zh": "2026年全球最賣座是蜘蛛人：重生日。"}},
            },
        ], refreshed_at="2026-12-16T23:00:00")
        spoken = self.store.movie_speech("最火紅的電影是什麼", "zh")
        self.assertIn("蜘蛛人", spoken)
        self.assertNotIn("查不到", spoken)
        self.store.replace_category("movie", [
            {
                "title": "台灣上映",
                "body": "查不到重點電影，沒有重點片名。",
                "payload": {"market": "tw", "speech": {"zh": "查不到重點電影，沒有重點片名。"}},
            },
        ], refreshed_at="2026-12-16T23:05:00")
        self.assertIsNone(self.store.movie_speech("最火紅的電影是什麼", "zh"))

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
        self.store.replace_category("music", [
            {
                "title": "NEON",
                "body": "NEON，演唱：A2O LITE",
                "source": "https://www.youtube.com/watch?v=KGK2KZOFAPE",
                "payload": {
                    "artist": "A2O LITE", "query": "A2O LITE NEON official audio",
                    "video_id": "KGK2KZOFAPE", "genre": "kpop",
                },
            },
            {
                "title": "How You Like That",
                "body": "How You Like That，演唱：BLACKPINK",
                "payload": {"artist": "BLACKPINK", "query": "BLACKPINK How You Like That official audio", "genre": "kpop"},
            },
            {
                "title": "Pink Venom",
                "body": "Pink Venom，演唱：BLACKPINK",
                "payload": {"artist": "BLACKPINK", "query": "BLACKPINK Pink Venom official audio", "video_id": "pink1", "genre": "kpop"},
            },
        ])
        neon = self.store.music_picks("播 A20 NEON", limit=1)
        self.assertEqual(neon[0]["title"], "NEON")
        self.assertEqual(neon[0]["video_id"], "KGK2KZOFAPE")
        pink = self.store.music_picks("blackpink", limit=3)
        self.assertTrue(all(item["artist"] == "BLACKPINK" for item in pink))
        self.assertEqual(pink[0]["video_id"], "pink1")
        self.assertEqual(self.store.music_picks("christmas"), [])
        self.assertEqual(self.store.music_picks("聖誕歌"), [])
        self.assertEqual(self.store.music_picks("christmas songs official audio"), [])
        spoken = self.store.music_speech("有哪些熱門的歌", "zh")
        self.assertIn("NEON", spoken)
        self.assertIn("BLACKPINK", spoken)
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

    def test_coffee_request_uses_the_script_in_each_language(self):
        self.assertIn("2027", self.store.coffee_reply("請幫我拿一杯咖啡", "zh"))
        self.assertIn("攞咖啡", self.store.coffee_reply("唔該幫我攞杯咖啡", "yue"))
        self.assertIn("提咖啡", self.store.coffee_reply("請你共我提一杯咖啡", "nan"))
        self.assertIn("2027", self.store.coffee_reply("please get me a cup of coffee", "en"))
        self.assertEqual(self.store.coffee_reply("今天天氣如何", "zh"), "")
        self.store.replace_category("script", [{
            "title": "拿咖啡",
            "body": "自訂",
            "payload": {"speech": {
                "zh": "自訂咖啡回覆2027",
                "yue": "自訂",
                "nan": "自訂",
                "en": "custom 2027",
            }},
        }])
        self.assertEqual(self.store.coffee_reply("請幫我拿一杯咖啡", "zh"), "自訂咖啡回覆2027")
        self.assertEqual(self.store.coffee_reply("can you bring me a coffee", "en"), "custom 2027")
