import asyncio
import collections
import contextlib
import json
import logging
import os
import ssl
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from conversation import Conversation
from engines import Brain, FRAME, INPUT_RATE, RUNTIME_DIR, Speech
from memory import Memory

STATIC = Path(__file__).parent / "web"
CERT_DIR = RUNTIME_DIR / "certs"
CONFIG = web.AppKey("config", str)
RUNTIME = web.AppKey("runtime", dict)


@web.middleware
async def headers(request, handler):
    response = await handler(request)
    if not isinstance(response, web.WebSocketResponse):
        response.headers.update({
            "Cache-Control": "no-store",
            "Content-Security-Policy":
                "default-src 'self'; connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            "Permissions-Policy": "microphone=(self), camera=()",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        })
    return response


def load_tls_context():
    """Optional local HTTPS so LAN browsers (not just Pinggy) get a secure mic context."""
    cert = CERT_DIR / "cert.pem"
    key = CERT_DIR / "key.pem"
    if not (cert.is_file() and key.is_file()):
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert), str(key))
    return ctx


def decode(message):
    if message.type != aiohttp.WSMsgType.TEXT:
        return {}
    try:
        data = json.loads(message.data)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


async def status(request):
    runtime = request.app[RUNTIME]
    ready = await runtime["brain"].ready()
    body = {"ready": ready, "busy": bool(runtime.get("active"))}
    session = runtime.get("session")
    stats = getattr(session, "audio_stats", None) if session is not None else None
    if stats:
        body["audio"] = {
            "queued": stats["depth"],
            "dropped": stats["dropped"],
            "last_ms": round(stats["vad_ms"], 2),
            "slow": stats["slow"],
        }
    return web.json_response(body, status=200 if ready else 503)


async def llm_status(request):
    from llm_switch import snapshot
    return web.json_response(snapshot())


async def llm_select(request):
    from llm_switch import switch_model
    try:
        body = await request.json()
    except Exception:
        body = {}
    model_id = body.get("id") if isinstance(body, dict) else ""
    asyncio.create_task(switch_model(str(model_id or "")))
    return web.json_response({"ok": True})


async def offline_audio(request):
    pack = RUNTIME_DIR / "offline-pack.json"
    if not pack.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(pack)


async def serve_watcher(ws, state):
    """Read-only follower. Audio and commands from this socket never reach the call."""
    if not state.get("active"):
        await ws.send_json({"type": "watch_ended"})
        await ws.close()
        return
    session = None
    for _ in range(40):
        session = state.get("session")
        if session is not None and not session.closed:
            break
        if not state.get("active"):
            await ws.send_json({"type": "watch_ended"})
            await ws.close()
            return
        await asyncio.sleep(0.05)
    session = state.get("session")
    if session is None or session.closed:
        await ws.send_json({"type": "watch_ended"})
        await ws.close()
        return
    await session.add_watcher(ws)
    try:
        async for message in ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                data = decode(message)
                if data.get("type") == "ping" and type(data.get("id")) is int:
                    await ws.send_json({"type": "pong", "id": data["id"]})
            elif message.type in (
                aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR,
            ):
                break
    finally:
        session.watchers.discard(ws)


async def socket(request):
    state = request.app[RUNTIME]
    if state["connecting"] >= 6:
        raise web.HTTPServiceUnavailable()
    ws = web.WebSocketResponse(heartbeat=20, receive_timeout=90, max_msg_size=4096, compress=False)
    state["connecting"] += 1
    try:
        await ws.prepare(request)
        try:
            login = decode(await ws.receive(timeout=5))
        except TimeoutError:
            await ws.close(code=1008, message=b"Login timed out")
            return ws
        # Access code is disabled: any start message may open the single call slot.
        if login.get("type") != "start":
            await ws.send_json({"type": "error", "text": "請重新整理後再開始通話。", "permanent": True})
            await ws.close(code=1008, message=b"Invalid start")
            return ws
    finally:
        state["connecting"] -= 1
    if login.get("watch") or state["active"]:
        await serve_watcher(ws, state)
        return ws
    state["active"] = True
    state["session"] = None
    session = None
    pump_task = None
    wakeup = None
    stopped = False
    try:
        if not await state["brain"].ready():
            await ws.send_json({"type": "error", "text": "Jetson 的本機模型尚未就緒。"})
            await ws.close(code=1013)
            return ws
        voice = "male" if login.get("voice") == "male" else "female"
        memory = Memory(RUNTIME_DIR / "memory", login.get("memory"))
        session = Conversation(ws, state["speech"], state["brain"], voice, prefs=login, memory=memory)
        state["session"] = session
        await session.emit(
            "started",
            rate=session.output_rate,
            language=session.language,
            voice=session.voice,
            paused=session.sleeping,
        )
        await session.idle()
        await session.attention("paused" if session.sleeping else session.mode)
        # 512 samples at 16 kHz is 32 ms. Keep up to 16 s so a slow reply
        # cancellation cannot stall the socket or drop the wake word.
        audio = collections.deque(maxlen=500)
        controls = collections.deque()
        wakeup = asyncio.Event()
        stats = {"depth": 0, "dropped": 0, "vad_ms": 0.0, "slow": 0}
        session.audio_stats = stats

        async def pump():
            while not stopped:
                if controls:
                    await session.control(controls.popleft())
                    continue
                if audio:
                    pcm = audio.popleft()
                    stats["depth"] = len(audio)
                    started = time.perf_counter()
                    await session.frame(pcm)
                    elapsed = (time.perf_counter() - started) * 1000
                    stats["vad_ms"] = elapsed
                    if elapsed > 50:
                        stats["slow"] += 1
                    continue
                wakeup.clear()
                if stopped or audio or controls:
                    continue
                await wakeup.wait()

        pump_task = asyncio.create_task(pump())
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
                if len(audio) == audio.maxlen:
                    stats["dropped"] += 1
                    if stats["dropped"] == 1 or stats["dropped"] % 100 == 0:
                        logging.info("Audio queue dropped %s frames", stats["dropped"])
                audio.append(message.data)
                stats["depth"] = len(audio)
                wakeup.set()
            elif message.type == aiohttp.WSMsgType.TEXT:
                controls.append(decode(message))
                wakeup.set()
    except TimeoutError:
        await ws.close(code=1011, message=b"No microphone or heartbeat frames")
    finally:
        if pump_task is not None:
            stopped = True
            wakeup.set()
            try:
                await asyncio.wait_for(pump_task, timeout=3)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pump_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pump_task
            except Exception:
                logging.exception("Audio pump stopped")
        try:
            if session:
                await session.close()
        finally:
            state["session"] = None
            state["active"] = False
    return ws


async def setup(app):
    speech = Speech()
    try:
        await asyncio.to_thread(speech.warm)
        async with aiohttp.ClientSession() as http:
            brain = Brain(http)
            app[RUNTIME] = {"speech": speech, "brain": brain, "active": False, "connecting": 0}

            async def warm_network():
                # First live lookup after boot often times out while DNS and SearXNG wake up.
                try:
                    await brain.lookup("news", "今天新聞", "zh")
                except Exception as exc:
                    logging.info("Network warm-up did not finish (%s)", type(exc).__name__)

            app[RUNTIME]["warm"] = asyncio.create_task(warm_network())
            yield
    finally:
        speech.close()


def create_app(code=""):
    app = web.Application(middlewares=[headers], client_max_size=16 * 1024)
    app[CONFIG] = code or ""
    app.cleanup_ctx.append(setup)
    app.router.add_get("/api/health", status)
    app.router.add_get("/api/llm", llm_status)
    app.router.add_post("/api/llm", llm_select)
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


async def serve():
    host = os.environ.get("HOST", "0.0.0.0")
    http_port = int(os.environ.get("PORT", "8080"))
    https_port = int(os.environ.get("HTTPS_PORT", "8443"))
    app = create_app(os.environ.get("HUMANLIKE_CODE", ""))
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, http_port).start()
        logging.info("HTTP  http://%s:%s (Pinggy / local plain)", host, http_port)
        tls = load_tls_context()
        if tls is not None:
            await web.TCPSite(runner, host, https_port, ssl_context=tls).start()
            logging.info("HTTPS https://192.168.55.1:%s (LAN mic; accept self-signed once)", https_port)
        else:
            logging.warning("No .runtime/certs/*.pem — LAN mic needs HTTPS; run bash ensure-tls.sh")
        while True:
            await asyncio.sleep(3600)
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
