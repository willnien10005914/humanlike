"""Swap the local llama.cpp model. Cloud Gemini is not used; Gemma 3n E4B is the on-device option."""
import asyncio
import logging
import os
from pathlib import Path

import aiohttp

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
SETTINGS = ROOT / ".runtime" / "settings.env"
STATUS = ROOT / ".runtime" / "llm-switch.json"

# File sizes are the Hugging Face Content-Length values used for the progress bar.
CATALOG = {
    "qwen2.5-1.5b": {
        "label": "Qwen 2.5 1.5B（較快）",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "ctx": "2048",
        "size": 1_000_000_000,
    },
    "qwen2.5-3b": {
        "label": "Qwen 2.5 3B（較大）",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        "ctx": "2048",
        "size": 2_104_932_768,
    },
    "gemma-3n-e4b": {
        "label": "Gemma 3n E4B（本機，不是雲端 Gemini）",
        "file": "gemma-3n-E4B-it-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/resolve/main/gemma-3n-E4B-it-Q4_K_M.gguf",
        "ctx": "1024",
        "size": 4_539_054_208,
    },
    "gemma-4-e2b": {
        "label": "Gemma 4 E2B（Q4）",
        "file": "gemma-4-E2B-it-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
        "ctx": "1024",
        "size": 3_106_738_272,
    },
    "llama-3.2-3b": {
        "label": "Llama 3.2 3B（Q4）",
        "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "ctx": "2048",
        "size": 2_019_377_600,
    },
    "ministral-3-3b": {
        "label": "Ministral 3 3B（Q4）",
        "file": "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "ctx": "2048",
        "size": 2_146_497_824,
    },
}

_lock = asyncio.Lock()
_state = {"id": "", "phase": "idle", "percent": 0, "error": ""}


def current_id():
    path = _configured_path()
    for model_id, spec in CATALOG.items():
        if path.endswith(spec["file"]):
            return model_id
    return "qwen2.5-1.5b"


def snapshot():
    selected = current_id()
    models = []
    for model_id, spec in CATALOG.items():
        path = MODELS_DIR / spec["file"]
        models.append({
            "id": model_id,
            "label": spec["label"],
            "ready": path.is_file() and path.stat().st_size > spec["size"] * 0.98,
            "current": model_id == selected,
        })
    return {"current": selected, "phase": _state["phase"], "percent": _state["percent"],
            "error": _state["error"], "models": models}


def _configured_path():
    if not SETTINGS.is_file():
        return ""
    for line in SETTINGS.read_text().splitlines():
        if line.startswith("LLAMA_MODEL="):
            return line.split("=", 1)[1].strip()
    return ""


def _write_settings(model_id):
    spec = CATALOG[model_id]
    lines = []
    if SETTINGS.is_file():
        lines = [line for line in SETTINGS.read_text().splitlines()
                 if not line.startswith(("LLAMA_MODEL=", "LLAMA_CTX="))]
    lines.append(f"LLAMA_MODEL=models/{spec['file']}")
    lines.append(f"LLAMA_CTX={spec['ctx']}")
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text("\n".join(lines) + "\n")


async def _emit(emit, **payload):
    _state.update({key: payload[key] for key in ("phase", "percent", "error", "id") if key in payload})
    if emit:
        await emit(**payload)


async def _download(spec, emit, model_id):
    dest = MODELS_DIR / spec["file"]
    if dest.is_file() and dest.stat().st_size > spec["size"] * 0.98:
        await _emit(emit, id=model_id, phase="download", percent=100)
        return
    tmp = dest.with_suffix(".part")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=60)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        async with http.get(spec["url"]) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length") or spec["size"])
            got = 0
            last = -1
            with tmp.open("wb") as handle:
                async for chunk in response.content.iter_chunked(1 << 20):
                    handle.write(chunk)
                    got += len(chunk)
                    percent = min(99, round(got * 100 / max(total, 1)))
                    if percent != last:
                        last = percent
                        await _emit(emit, id=model_id, phase="download", percent=percent)
    tmp.replace(dest)


def _llm_headers():
    key = ROOT / ".runtime" / "llama.key"
    if not key.is_file():
        return {}
    return {"Authorization": f"Bearer {key.read_text().strip()}"}


async def _run(args):
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    return await proc.wait()


async def _release_previous_model():
    """Stop llama and return its RAM before the next model is mapped."""
    await _run(["systemctl", "--user", "stop", "humanlike-llama"])
    for _ in range(50):
        if await _run(["pgrep", "-x", "llama-server"]) != 0:
            break
        await asyncio.sleep(0.2)
    else:
        await _run(["systemctl", "--user", "kill", "-s", "SIGKILL", "humanlike-llama"])
        await asyncio.sleep(0.5)
    script = ROOT / "release-memory.sh"
    if script.is_file():
        await _run(["sudo", "-n", str(script)])


async def _restart_and_wait(emit, model_id):
    if emit:
        await _emit(emit, id=model_id, phase="load", percent=0)
    await _release_previous_model()
    env = os.environ.copy()
    proc = await asyncio.create_subprocess_exec(
        "systemctl", "--user", "start", "humanlike-llama",
        env=env,
    )
    await proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("llama service did not restart")
    headers = _llm_headers()
    for step in range(1, 91):
        await asyncio.sleep(2)
        if emit:
            await _emit(emit, id=model_id, phase="load", percent=min(99, step))
        try:
            async with aiohttp.ClientSession() as http:
                async with http.get(
                    "http://127.0.0.1:8081/health", headers=headers, timeout=aiohttp.ClientTimeout(total=2),
                ) as response:
                    if response.status == 200 and (await response.json()).get("status") == "ok":
                        if emit:
                            await _emit(emit, id=model_id, phase="ready", percent=100, error="")
                        return
        except (aiohttp.ClientError, TimeoutError, ValueError):
            continue
    raise RuntimeError("model did not become ready")


async def switch_model(model_id, emit=None):
    if model_id not in CATALOG:
        await _emit(emit, id=model_id, phase="error", percent=0, error="沒有這個模型")
        return snapshot()
    if _lock.locked():
        await _emit(emit, id=model_id, phase="error", percent=_state["percent"], error="正在更換另一個模型")
        return snapshot()
    previous = current_id()
    async with _lock:
        try:
            await _emit(emit, id=model_id, phase="download", percent=0, error="")
            await _download(CATALOG[model_id], emit, model_id)
            _write_settings(model_id)
            await _restart_and_wait(emit, model_id)
        except Exception as exc:
            LOG.warning("Model switch failed (%s)", type(exc).__name__)
            _write_settings(previous)
            try:
                await _restart_and_wait(None, previous)
            except Exception:
                LOG.warning("Rollback of %s failed", previous)
            await _emit(emit, id=previous, phase="error", percent=0, error="更換失敗，已改回原本的模型。這台記憶體可能不夠。")
    return snapshot()
