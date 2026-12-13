import unittest
from datetime import datetime
from email.utils import formatdate
from unittest.mock import AsyncMock, patch

from news import News, extract, prefer, ranked


class NewsTests(unittest.IsolatedAsyncioTestCase):
    def test_only_fresh_descriptions_match(self):
        def rss(date, description):
            return f"""<rss><channel><item>
                <title>台積電今日消息</title><link>https://example.org/item</link>
                <pubDate>{date}</pubDate><description>{description}</description>
                </item></channel></rss>""".encode()
        snippet = "台積電說明新廠的建設進度，預計明年開始量產，第一批設備已經進駐。至於下一期...…"
        self.assertFalse(extract(rss(formatdate(0), snippet)))
        self.assertFalse(extract(rss(formatdate(), "台積電今日消息")))
        iso = rss(datetime.now().strftime("%Y-%m-%d  %H:%M:%S"), snippet)
        self.assertEqual(len(extract(iso)), 1)
        items = extract(rss(formatdate(), snippet))
        self.assertEqual(len(items), 1)
        self.assertNotIn("下一期", items[0]["snippet"])
        self.assertEqual(ranked(items, "臺積電"), items)
        ordered = prefer([
            {"section": "technology", "title": "thin", "headline": True},
            {"section": "technology", "title": "rich"},
            {"section": "world", "title": "w"},
        ])
        self.assertEqual([item["title"] for item in ordered], ["rich", "w"])
        title = "路透揭秘黃樂在上海豪宅操盤輝達晶片"
        google = f"""<rss><channel><item><title>{title} - Yahoo新聞</title>
            <link>https://news.google.com/rss/articles/x</link><pubDate>{formatdate()}</pubDate>
            <description>&lt;a href="https://news.google.com/rss/articles/x"&gt;{title} - Yahoo新聞&lt;/a&gt;</description>
            </item></channel></rss>""".encode()
        headlines = extract(google)
        self.assertEqual(len(headlines), 1)
        self.assertTrue(headlines[0]["headline"])
        self.assertNotIn("Yahoo", headlines[0]["snippet"])
        self.assertFalse(ranked(items, "日本"))

    async def test_fallback_if_primary_is_down(self):
        news = News(None)
        world = dict(snippet="國際新聞的完整摘要，說明這件事的經過與結果，字數已經超過三十。", url="https://example.org/w", title="world")
        tech = dict(snippet="科技新聞的完整摘要，說明新服務如何運作以及影響了哪些人。", url="https://example.org/t", title="tech")
        news.feed = AsyncMock(side_effect=[TimeoutError(), [world], [], [tech], []])
        with patch.dict("os.environ", NEWS_RSS_URL=""):
            found = await news.retrieve("", "zh", None)
            self.assertEqual([item["title"] for item in found], ["tech", "world"])
            self.assertEqual([item["section"] for item in found], ["technology", "world"])
