import asyncio
import hmac
import json
import logging
import os
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from conversation import Conversation
from engines import Brain, FRAME, INPUT_RATE, RUNTIME_DIR, Speech
from memory import Memory

STATIC = Path(__file__).parent / "web"
CONFIG = web.AppKey("config", str)
RUNTIME = web.AppKey("runtime", dict)


@web.middleware
async def headers(request, handler):
    response = await handler(request)
    if not isinstance(response, web.WebSocketResponse):
        response.headers.update({
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; connect-src 'self' wss:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            "Permissions-Policy": "microphone=(self), camera=()",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        })
    return response


def decode(message):
    if message.type != aiohttp.WSMsgType.TEXT:
        return {}
    try:
        data = json.loads(message.data)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


async def status(request):
    ready = await request.app[RUNTIME]["brain"].ready()
    return web.json_response({"ready": ready}, status=200 if ready else 503)


async def offline_audio(request):
    pack = RUNTIME_DIR / "offline-pack.json"
    if not pack.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(pack)


async def socket(request):
    state = request.app[RUNTIME]
    if state["connecting"] >= 6:
        raise web.HTTPServiceUnavailable()
    ws = web.WebSocketResponse(heartbeat=20, receive_timeout=15, max_msg_size=4096, compress=False)
    state["connecting"] += 1
    try:
        await ws.prepare(request)
        try:
            login = decode(await ws.receive(timeout=5))
        except TimeoutError:
            await ws.close(code=1008, message=b"Login timed out")
            return ws
        token = login.get("code")
        if login.get("type") != "start" or not isinstance(token, str) or not hmac.compare_digest(
            token.encode("utf-8", errors="replace"), request.app[CONFIG].encode("utf-8")
        ):
            await ws.send_json({"type": "error", "text": "連線碼不正確。", "permanent": True})
            await ws.close(code=1008, message=b"Invalid access code")
            return ws
    finally:
        state["connecting"] -= 1
    if state["active"]:
        await ws.send_json({"type": "error", "text": "另一個裝置正在通話，請先結束該通話。"})
        await ws.close(code=1013)
        return ws
    state["active"] = True
    session = None
    try:
        if not await state["brain"].ready():
            await ws.send_json({"type": "error", "text": "Jetson 的本機模型尚未就緒。"})
            await ws.close(code=1013)
            return ws
        voice = "male" if login.get("voice") == "male" else "female"
        memory = Memory(RUNTIME_DIR / "memory", login.get("memory"))
        session = Conversation(ws, state["speech"], state["brain"], voice, prefs=login, memory=memory)
        await session.emit("started", rate=state["speech"].rate, language=session.language, paused=session.sleeping)
        await session.idle()
        await session.attention("paused" if session.sleeping else session.mode)
        budget = 100.
        last_frame = time.monotonic()
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                if len(message.data) != FRAME * 2:
                    await ws.close(code=1003, message=b"Expected 512 PCM16 samples")
                    break
                now = time.monotonic()
                budget = min(100., budget + (now - last_frame) * (INPUT_RATE / FRAME) * 1.06) - 1
                last_frame = now
                if budget < 0:
                    await ws.close(code=1008, message=b"Audio arriving too fast")
                    break
                await session.frame(message.data)
            elif message.type == aiohttp.WSMsgType.TEXT:
                await session.control(decode(message))
    except TimeoutError:
        await ws.close(code=1011, message=b"No microphone or heartbeat frames")
    finally:
        try:
            if session:
                await session.close()
        finally:
            state["active"] = False
    return ws


async def setup(app):
    speech = Speech()
    try:
        await asyncio.to_thread(speech.warm)
        async with aiohttp.ClientSession() as http:
            app[RUNTIME] = {"speech": speech, "brain": Brain(http), "active": False, "connecting": 0}
            yield
    finally:
        speech.close()


def create_app(code):
    if len(code) < 8:
        raise ValueError("HUMANLIKE_CODE must have at least 8 characters")
    app = web.Application(middlewares=[headers], client_max_size=16 * 1024)
    app[CONFIG] = code
    app.cleanup_ctx.append(setup)
    app.router.add_get("/api/health", status)
    app.router.add_get("/offline-pack.json", offline_audio)
    app.router.add_get("/voice", socket)
    for route, file in [
        ("/", "index.html"), ("/style.css", "style.css"), ("/ui.js", "ui.js"), ("/audio.js", "audio.js"),
        ("/offline.js", "offline.js"),
    ]:
        async def asset(request, path=STATIC / file):
            return web.FileResponse(path)
        app.router.add_get(route, asset)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(os.environ["HUMANLIKE_CODE"]), host="127.0.0.1",
                port=int(os.environ.get("PORT", "8080")), access_log=None, handler_cancellation=True)
