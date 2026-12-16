import unittest

from engines import choose_location, geocode_query, weather_place, weather_report


class WeatherTests(unittest.TestCase):
    def test_place_comes_from_the_question(self):
        from engines import weather_intent, weather_when
        self.assertEqual(weather_place("幫我查台北的天氣"), "台北")
        self.assertEqual(weather_place("高雄現在會不會下雨"), "高雄")
        self.assertEqual(weather_place("上海氣溫多少"), "上海")
        self.assertEqual(weather_place("紐約現在幾度"), "紐約")
        self.assertEqual(weather_place("weather in Taipei"), "Taipei")
        self.assertEqual(weather_place("今天天氣如何"), "")
        self.assertEqual(weather_place("那我們聊聊天氣吧"), "")
        self.assertEqual(weather_place("天氣新聞音樂笑話"), "")
        self.assertEqual(weather_place("幫我查一下呃臺北的天氣"), "臺北")
        self.assertEqual(weather_place("呃臺北的天氣"), "臺北")
        self.assertEqual(weather_place("幾月幾號的天氣"), "")
        self.assertTrue(weather_intent("新竹這週末適合出去玩嗎"))
        self.assertEqual(weather_when("高雄明天會下雨嗎"), "tomorrow")
        self.assertEqual(weather_when("這週末天氣"), "weekend")

    def test_local_names_geocode_to_the_right_city(self):
        self.assertEqual(geocode_query("高雄"), "Kaohsiung")
        self.assertEqual(geocode_query("東京"), "Tokyo")
        self.assertEqual(geocode_query("臺北"), "Taipei")
        self.assertEqual(geocode_query("呃臺北"), "Taipei")
        chosen = choose_location("高雄", [
            {"name": "高雄", "country": "中国", "population": 10, "latitude": 31.3, "longitude": 105.3},
            {"name": "高雄市", "country": "台湾", "population": 2700000, "latitude": 22.6, "longitude": 120.3},
        ])
        self.assertEqual(chosen["name"], "高雄市")

    def test_report_states_temperature_and_rain(self):
        wet = weather_report({"place": "台北", "temperature": 18.2, "precipitation": 1.2, "code": 61}, "zh")
        self.assertEqual(wet, "台北現在 18 度，下雨，降雨量 1.2 毫米。")
        dry = weather_report({"place": "東京", "temperature": 12.4, "precipitation": 0, "code": 2}, "zh")
        self.assertEqual(dry, "東京現在 12 度，多雲，沒有下雨。")
        spoken = weather_report({"place": "台北", "temperature": 18.2, "precipitation": 1.2, "code": 61}, "nan")
        self.assertEqual(spoken, "台北這馬十八度，落雨，降雨量一點二毫米。")

    def test_report_states_daily_high_low_and_rain_chance(self):
        today = weather_report({"place": "台北", "temperature": 23, "precipitation": 0, "code": 3,
                                "rain_chance": 2, "high": 23, "low": 17}, "zh")
        self.assertIn("降雨機率約 2%", today)
        self.assertIn("最高 23 度、最低 17 度", today)
        tomorrow = weather_report({"place": "台北", "when": "tomorrow", "temperature": 21,
                                   "precipitation": 1.0, "code": 51, "rain_chance": 84,
                                   "high": 21, "low": 19}, "zh")
        self.assertIn("明天", tomorrow)
        self.assertIn("最高 21 度、最低 19 度", tomorrow)
