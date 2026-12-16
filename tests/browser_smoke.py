"""Use Chromium's synthetic microphone on the HTTPS mobile web UI."""
import argparse
import os
import re
import tempfile
import wave
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main(url, fixture, screenshot):
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "microphone.wav"
        with wave.open(str(fixture), "rb") as src, wave.open(str(audio), "wb") as target:
            target.setparams(src.getparams())
            target.writeframes(bytes(src.getframerate() * src.getsampwidth() * 2))
            target.writeframes(src.readframes(src.getnframes()))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={audio}%noloop",
            ])
            page = browser.new_page(
                **pw.devices["Pixel 7"], permissions=["microphone"],
            )
            failures = []
            page.on("pageerror", lambda exc: failures.append(str(exc)))
            page.on("console", lambda msg: print(msg.type, msg.text, flush=True) if msg.type in ("warning", "error") else None)
            page.goto(url, wait_until="networkidle")
            if "Caution" in page.title():
                page.get_by_role("button", name=re.compile(r"^Enter\b")).click()
            expect(page.get_by_role("heading", name="準備通話")).to_be_visible()
            page.get_by_label("連線碼").fill(os.environ["HUMANLIKE_CODE"])
            page.get_by_role("button", name="開始通話").click()
            expect(page.get_by_role("heading", name="旁聽中")).to_be_visible(timeout=12000)
            page.get_by_text("對話文字", exact=True).click()
            expect(page.get_by_role("log")).to_contain_text(re.compile("簡短|你是誰"), timeout=18000)
            expect(page.get_by_role("log")).to_contain_text("小廣同學", timeout=25000)
            expect(page.get_by_role("heading", name="等待你說話")).to_be_visible(timeout=45000)
            if screenshot:
                page.screenshot(path=screenshot, animations="disabled")
            page.get_by_role("button", name="靜音", exact=True).click()
            expect(page.get_by_role("heading", name="麥克風已靜音")).to_be_visible()
            page.get_by_role("button", name="結束通話").click()
            expect(page.get_by_role("heading", name="準備通話")).to_be_visible()
            assert not failures, failures
            print("Passed: real HTTPS, WSS, AudioWorklet microphone, reply playback, mute and hangup.")
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--screenshot")
    options = parser.parse_args()
    main(options.url, options.fixture, options.screenshot)
