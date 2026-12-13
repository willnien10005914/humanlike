"""Replay a private synthetic voice profile across two calls on a running Jetson."""
import asyncio
import os
import secrets
from pathlib import Path

import aiohttp

from tests.smoke import Client


async def heartbeat(ws):
    while True:
        await asyncio.sleep(2)
        await ws.send_json({"type": "ping", "id": 1})


async def run():
    profile = secrets.token_hex(32)
    async with aiohttp.ClientSession() as http:
        for call in (("intro", "rest"), ("no_wake", "wake", "who", "trip", "news", "yue", "who")):
            async with http.ws_connect("http://127.0.0.1:8080/voice", heartbeat=5) as ws:
                await ws.send_json(dict(type="start", code=os.environ["HUMANLIKE_CODE"], memory=profile, mode="direct"))
                client = Client(ws, Path(".runtime/test-audio"))
                reader = asyncio.create_task(client.read())
                pulse = asyncio.create_task(heartbeat(ws))
                try:
                    started = await client.wait("started", seconds=5)
                    assert started["paused"] == (call[0] == "no_wake")
                    for name in call:
                        offset = len(client.events)
                        await client.say(name)
                        if name in ("rest", "no_wake"):
                            await client.wait("attention", lambda e: e["reason"] == "paused", after=offset, seconds=4)
                            assert not any(e["type"] in ("audio", "user") for e in client.events[offset:])
                            continue
                        end = await client.wait("end_audio", after=offset, seconds=55)
                        events = client.events[offset:]
                        reply = [e["text"] for e in events if e["type"] == "assistant"][-1]
                        print(name, reply, flush=True)
                        assert any(e["type"] == "audio" for e in events)
                        if name == "who":
                            assert "小明" in reply
                        if name == "trip":
                            assert "安平" in reply
                        if name == "news":
                            sources = next(e["items"] for e in events if e["type"] == "sources")
                            assert sources[0]["title"] not in reply and "？" not in reply
                        if name == "yue":
                            assert any(e["type"] == "begin" and e["language"] == "yue" for e in events)
                        await ws.send_json(dict(type="played", turn=end["turn"]))
                        await client.wait("state", lambda e: e["value"] == "ready", after=offset, seconds=5)
                finally:
                    reader.cancel()
                    pulse.cancel()
                    await asyncio.gather(reader, pulse, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run())
