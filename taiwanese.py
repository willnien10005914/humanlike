"""Turn Taiwanese Han text into the Pe̍h-ōe-jī the Min Nan voice can read."""
import re

_DIGITS = "零一二三四五六七八九"
# MMS Min Nan tokens are lowercase POJ letters, tone marks, space, apostrophe and hyphen.
_KEEP = set(" abcdefghijklmnopqrstuvwxyz'-àáâèéêìíîòóôùúûāēīńōūǹḿ\u0302\u0304\u030d\u0358")
_CONVERTER = None


def han_int(number):
    """Speak a whole number in Chinese numerals, so the voice is not given digits."""
    number = int(number)
    if number < 0:
        return "負" + han_int(-number)
    if number < 10:
        return _DIGITS[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return ("" if tens == 1 else _DIGITS[tens]) + "十" + (_DIGITS[ones] if ones else "")
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        tail = ""
        if rest:
            tail = ("零" if rest < 10 else "") + han_int(rest)
        return _DIGITS[hundreds] + "百" + tail
    if number < 10000:
        thousands, rest = divmod(number, 1000)
        tail = ""
        if rest:
            tail = ("零" if rest < 100 else "") + han_int(rest)
        return _DIGITS[thousands] + "千" + tail
    return "".join(_DIGITS[int(digit)] for digit in str(number))


def speak_numbers(text):
    def replace(match):
        spoken = han_int(int(match.group(1)))
        if match.group(2):
            spoken += "點" + "".join(_DIGITS[int(digit)] for digit in match.group(2))
        return spoken

    return re.sub(r"(\d+)(?:\.(\d+))?", replace, text)


def to_poj(text):
    """Romanize Taiwanese Han. Unknown letters are dropped so the voice model only sees its tokens."""
    global _CONVERTER
    if _CONVERTER is None:
        from taibun import Converter
        _CONVERTER = Converter(system="POJ", dialect="南", punctuation="none")
    roman = _CONVERTER.get(speak_numbers(text or "")).lower()
    roman = "".join(char if char in _KEEP else " " for char in roman)
    return re.sub(r"\s+", " ", roman).strip()
