import unittest

from taiwanese import han_int, to_poj


class TaiwaneseTests(unittest.TestCase):
    def test_numbers_are_spoken(self):
        self.assertEqual(han_int(18), "十八")
        self.assertEqual(han_int(22), "二十二")
        self.assertIn("cha̍p", to_poj("二十二"))

    def test_han_becomes_poj_without_digits(self):
        roman = to_poj("你好，我這馬用台語佮你講。22度")
        self.assertIn("tâi-gú", roman)
        self.assertNotRegex(roman, r"\d")
        self.assertNotRegex(roman, r"[，。]")
