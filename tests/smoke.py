"""Replay audio in real time through the deployed WebSocket."""
import argparse
import asyncio
import contextlib
import os
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np


def load(file):
    with wave.open(str(file), "rb") as wav:
        rate = wav.getframerate()
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    positions = np.arange(round(len(raw) * 16000 / rate)) * rate / 16000
    pcm = np.interp(positions, np.arange(len(raw)), raw).astype("<i2").tobytes()
    return pcm + bytes((-len(pcm)) % 1024)


class Client:
    def __init__(self, socket, fixtures):
        self.socket, self.fixtures = socket, fixtures
        self.events = []

    async def read(self):
        async for message in self.socket:
            if message.type == aiohttp.WSMsgType.TEXT:
                event = message.json()
                self.events.append(event)
                if event["type"] not in ("assistant", "perf", "pong"):
                    print(event, flush=True)
            elif message.type == aiohttp.WSMsgType.BINARY:
                turn = int.from_bytes(message.data[:4], "little")
                if not any(x["type"] == "audio" and x["turn"] == turn for x in self.events):
                    self.events.append({"type": "audio", "turn": turn})

    async def frames(self, pcm):
        start = time.monotonic()
        for i in range(0, len(pcm), 1024):
            now = time.monotonic()
            await asyncio.sleep(max(0, start + i / 1024 * .032 - now))
            await self.socket.send_bytes(pcm[i:i + 1024])
        await asyncio.sleep(max(0, start + len(pcm) / 1024 * .032 - time.monotonic()))

    async def say(self, name):
        await self.frames(load(self.fixtures / f"{name}.wav"))

    async def wait(self, typ, check=lambda _: True, seconds=45, after=0):
        async with asyncio.timeout(seconds):
            while True:
                for event in self.events[after:]:
                    if event["type"] == typ and check(event):
                        return event
                await asyncio.sleep(.035)


async def check_attention(ws, client):
    await ws.send_json({"type": "settings", "mode": "semantic", "style": "happy", "speed": 1.15})
    start = len(client.events)
    await client.say("bystander")
    await client.wait("attention", lambda e: e["reason"] == "other", seconds=10, after=start)
    assert not any(e["type"] == "user" for e in client.events[start:])
    start = len(client.events)
    await client.say("no_wake")
    utterance = await client.wait("user", after=start, seconds=12)
    assert "小安" not in utterance["text"]
    await client.wait("end_audio", after=start)
    timings = [e["values"] for e in client.events[start:] if e["type"] == "perf"
               and "tts" in e["values"] and "attention" in e["values"]]
    assert timings
    print("No-wake stage timings (ms):", timings[-1], flush=True)


async def main(url, folder, test_search, test_attention=False, attention_only=False):
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"{url}/voice") as ws:
            await ws.send_json({"type": "start", "code": "incorrect-code"})
            assert (await ws.receive_json())["type"] == "error"
        async with http.ws_connect(f"{url}/voice", heartbeat=15) as ws:
            await ws.send_json({"type": "start", "code": os.environ["HUMANLIKE_CODE"], "voice": "female"})
            client = Client(ws, folder)
            reader = asyncio.create_task(client.read())
            try:
                await client.wait("started", seconds=8)
                if attention_only:
                    await check_attention(ws, client)
                    return
                await client.say("bystander")
                await asyncio.sleep(.6)
                assert not any(e["type"] == "user" for e in client.events)
                start = len(client.events)
                await client.say("zh")
                zh = await client.wait("user", after=start)
                assert any("\u4e00" <= c <= "\u9fff" for c in zh["text"])
                await client.wait("audio", lambda event: event["turn"] == zh["turn"])
                start = len(client.events)
                await client.say("interrupt")
                await client.wait("clear", after=start)
                await client.wait("state", lambda e: e["value"] == "standby", after=start)
                assert not any(e["type"] == "user" for e in client.events[start:])
                await ws.send_json({"type": "voice", "value": "male"})
                start = len(client.events)
                await client.say("en")
                en = await client.wait("user", after=start)
                await client.wait("end_audio", lambda event: event["turn"] == en["turn"])
                answer = [e["text"] for e in client.events if e["type"] == "assistant" and e["turn"] == en["turn"]][-1]
                assert "four" in answer.lower() or "4" in answer, answer
                print("English reply:", answer, flush=True)
                await ws.send_json({"type": "played", "turn": en["turn"]})
                await client.wait("state", lambda e: e["value"] == "ready", after=start)
                start = len(client.events)
                await client.say("bystander")
                await client.wait("state", lambda e: e["value"] == "standby", seconds=10, after=start)
                assert not any(e["type"] == "user" for e in client.events[start:])
                if test_search:
                    start = len(client.events)
                    await client.say("search")
                    await client.wait("sources", after=start)
                    audio_end = await client.wait("end_audio", after=start)
                    await ws.send_json({"type": "played", "turn": audio_end["turn"]})
                if test_attention:
                    await check_attention(ws, client)
            finally:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.url.rstrip("/"), args.fixtures, args.search, args.attention, args.attention_only))
