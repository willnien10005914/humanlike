"""Verify phone UI, local fallback sound and recovery using a real Pinggy socket."""
import argparse
import os
import re
import tempfile
import wave
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main(url, fixture, language, silent):
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "microphone.wav"
        with wave.open(str(fixture), "rb") as src, wave.open(str(audio), "wb") as target:
            target.setparams(src.getparams())
            target.writeframes(bytes(src.getframerate() * src.getsampwidth() * 2))
            target.writeframes(src.readframes(src.getnframes()))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", args=[
                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={audio}%noloop",
            ])
            page = browser.new_page(**pw.devices["Pixel 7"], permissions=["microphone"])
            page.add_init_script("""
                Math.random = () => .1;
                window.testAudioStarts = 0;
                const start = AudioBufferSourceNode.prototype.start;
                AudioBufferSourceNode.prototype.start = function(...args) {
                    window.testAudioStarts++; return start.apply(this, args);
                };
            """)
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            blocked = False
            last = None

            def gate(ws):
                nonlocal last
                if blocked:
                    ws.close()
                else:
                    last = ws
                    server = ws.connect_to_server()
                    server.on_message(lambda msg: None if blocked and silent else ws.send(msg))

            page.route_web_socket("**/voice", gate)
            page.goto(url, wait_until="networkidle")
            if "Caution" in page.title():
                page.get_by_role("button", name=re.compile(r"^Enter\b")).click()
            page.get_by_label("語意情緒").select_option("sad")
            page.get_by_label("注意力").select_option("semantic")
            slider = page.locator("#speed")
            slider.press("Home")
            for _ in range(4):
                slider.press("ArrowRight")
            page.get_by_label("連線碼").fill(os.environ["HUMANLIKE_CODE"])
            page.get_by_role("button", name="開始通話").click()
            expect(page.get_by_role("heading", name="旁聽中")).to_be_visible(timeout=20000)
            page.get_by_text("對話文字", exact=True).click()
            snippet = re.compile("plus|two|four", re.I) if language == "en" else re.compile("簡短|你是誰")
            expect(page.get_by_role("log")).to_contain_text(snippet, timeout=22000)
            expect(page.get_by_role("heading", name="等待你說話")).to_be_visible(timeout=45000)
            page.get_by_text("反應時間分析", exact=True).click()
            for name in ("asr", "network", "llm", "tts", "answer", "buffer"):
                expect(page.locator(f"#metric-{name}")).to_contain_text(" s")
            baseline = page.evaluate("window.testAudioStarts")
            blocked = True
            if not silent:
                last.close()
            expect(page.get_by_role("heading", name=re.compile("正在重連"))).to_be_visible(timeout=14000)
            lost = "Give me a second" if language == "en" else "我目前離線"
            waiting = "where was I again" if language == "en" else "講到哪裡啦"
            recovered = "I'm back" if language == "en" else "我回來了"
            expect(page.get_by_role("alert")).to_contain_text(lost)
            expect(page.get_by_role("alert")).to_contain_text(waiting, timeout=16000)
            assert page.evaluate("window.testAudioStarts") >= baseline + 2
            blocked = False
            expect(page.get_by_role("alert")).to_contain_text(recovered, timeout=22000)
            expect(page.get_by_role("heading", name="旁聽中")).to_be_visible()
            assert page.evaluate("window.testAudioStarts") >= baseline + 3
            expect(page.get_by_role("log")).to_contain_text(snippet)
            page.get_by_role("button", name="結束通話").click()
            expect(page.get_by_role("heading", name="準備通話")).to_be_visible()
            assert not errors, errors
            print(f"Passed {language}: real call, timing metrics, {'silent' if silent else 'closed'} socket, "
                  "local initial/wait/recovered playback, reconnect, retained transcript and hangup.")
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()
    main(args.url, args.fixture, args.language, args.silent)
