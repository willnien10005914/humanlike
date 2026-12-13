"""Live checks for voiceprint continuation, other speakers, crowd noise and news (run on the Jetson)."""
import argparse
import asyncio
import contextlib
import os
from pathlib import Path

import aiohttp

from tests.smoke import Client


async def main(url, folder, offline):
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"{url}/voice", heartbeat=15) as ws:
            await ws.send_json({"type": "start", "code": os.environ["HUMANLIKE_CODE"], "voice": "female"})
            client = Client(ws, folder)
            reader = asyncio.create_task(client.read())
            try:
                await client.wait("started", seconds=8)
                await ws.send_json({"type": "settings", "style": "happy", "mode": "wake"})
                await client.wait("applied", seconds=5)
                start = len(client.events)
                await client.say("news")
                user = await client.wait("user", after=start)
                if offline:
                    reply = await client.wait("assistant", after=start, seconds=20)
                    print("OFFLINE LINE:", reply["text"])
                else:
                    await client.wait("sources", after=start, seconds=20)
                    reply = await client.wait("end_audio", after=start, seconds=60)
                    texts = [e["text"] for e in client.events[start:] if e["type"] == "assistant"]
                    print("NEWS REPLY:", texts[-1])
                await client.wait("end_audio", after=start, seconds=60)
                await ws.send_json({"type": "played", "turn": user["turn"]})
                await client.wait("state", lambda e: e["value"] == "ready", after=start)

                start = len(client.events)
                await client.say("follow")
                answered = await client.wait("attention", after=start, seconds=12)
                perf = [e["values"] for e in client.events[start:] if e["type"] == "perf"][-1:]
                print("SAME VOICE ->", answered, perf)
                assert answered["reason"] == "addressed", answered
                end = await client.wait("end_audio", after=start, seconds=60)
                await ws.send_json({"type": "played", "turn": end["turn"]})
                await client.wait("state", lambda e: e["value"] == "ready", after=start)

                start = len(client.events)
                await client.say("other_voice")
                other = await client.wait("attention", after=start, seconds=12)
                print("OTHER VOICE ->", other)
                await asyncio.sleep(.5)

                start = len(client.events)
                await client.say("crowd")
                crowd = await client.wait("attention", after=start, seconds=12)
                print("CROWD ->", crowd)
                if crowd["reason"] == "unclear":
                    text = await client.wait("assistant", after=start, seconds=10)
                    print("UNCLEAR LINE:", text["text"])
                    await client.wait("end_audio", after=start, seconds=20)
            finally:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.url.rstrip("/"), args.fixtures, args.offline))
