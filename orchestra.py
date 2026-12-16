"""Main-LLM orchestrator over specialist research skills.

Voice turns stay on the conversation task. Research runs here in the background
and only notifies the UI (and speaks if the user is not already being answered).
External actions are never performed; approval only records an audit entry.
"""
import asyncio
import logging
import re
import time

from engines import Offline, RUNTIME_DIR
from plans import PlanStore

LOG = logging.getLogger(__name__)

PLAN_ASK = re.compile(
    r"(?:幫我|請|可以).{0,8}(?:規劃|計畫|計劃)|"
    r"(?:做|列|排)一個.{0,10}(?:計畫|計劃|行程)|"
    r"(?:旅遊|旅行|行程).{0,6}(?:規劃|計畫|計劃)|"
    r"五天|travel plan|itinerary",
    re.I,
)
RECALL_PLAN = re.compile(
    r"(?:上次|昨天|之前|剛才).{0,10}(?:計畫|計劃|行程)|"
    r"(?:看|打開|繼續).{0,6}(?:計畫|計劃|行程)|"
    r"show (?:me )?(?:the |my )?plan",
    re.I,
)

AGENTS = (
    {
        "id": "news",
        "name": "新聞研究",
        "brief": "近期新聞與時間背景",
        "query": lambda text: f"{text} 最新新聞",
        "offline_kind": "news",
    },
    {
        "id": "travel",
        "name": "旅遊研究",
        "brief": "行程、交通、餐飲與花費量級",
        "query": lambda text: f"{text} 行程 交通 餐廳",
        "offline_kind": "travel",
    },
    {
        "id": "tech",
        "name": "科技研究",
        "brief": "科技景點、硬體與產業背景",
        "query": lambda text: f"{text} 科技",
        "offline_kind": "tech",
    },
)


class Orchestra:
    def __init__(self, session, store=None):
        self.session = session
        self.store = store or PlanStore(RUNTIME_DIR / "plans.sqlite")
        self.running = 0
        self._inflight = set()
        self._jobs = set()

    def cancel(self):
        """Drop every background research task so a reset can listen immediately."""
        jobs = list(self._jobs)
        for task in jobs:
            task.cancel()
        self._jobs.clear()
        self._inflight.clear()
        self.running = 0
        return jobs

    def wants_plan(self, text):
        return bool(PLAN_ASK.search(text or "")) and not bool(re.search(r"天氣|播|音樂|笑話", text or ""))

    def wants_recall(self, text):
        return bool(RECALL_PLAN.search(text or ""))

    async def start(self, text):
        """Return a spoken acknowledgement, or None if this turn is not a plan."""
        if self.wants_recall(text):
            plan = self.store.latest()
            if not plan:
                return "目前還沒有存過的計畫。"
            when = time.strftime("%m月%d日", time.localtime(plan["updated"]))
            return f"上次的計畫是{when}的「{plan['title']}」，狀態是{plan['status']}。{plan['body'][:80]}"
        if not self.wants_plan(text):
            return None
        key = re.sub(r"\s+", "", text)[:80]
        if key in self._inflight:
            return "這份計畫已經在查了，好了我會通知你。"
        title = text.strip()[:36] or "新計畫"
        plan = self.store.create(title, text)
        self._inflight.add(key)
        self.running += 1
        task = asyncio.create_task(self._research(plan["id"], text, key))
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)
        return "我先請新聞、旅遊和科技三邊一起查，計畫好了再通知你。這段期間可以繼續聊別的。查完也不會自己訂票。"

    async def handle(self, data):
        action = data.get("action")
        plan_id = data.get("id") or (self.store.latest() or {}).get("id")
        plan = self.store.get(plan_id) if plan_id else None
        if action == "list":
            await self.session.emit("plans", items=self._public_list())
            return
        if not plan:
            await self.session.emit("notice", text="找不到這份計畫。", kind="info")
            return
        if action == "dismiss":
            if plan["status"] == "READY_FOR_REVIEW":
                plan = self.store.update(plan["id"], status="CANCELLED", approval="declined")
            await self.session.emit("plan", plan=self._public(plan))
            return
        if action == "review":
            await self.session.emit("plan", plan=self._public(plan))
            return
        if action == "execute":
            if plan["status"] not in {"READY_FOR_REVIEW", "APPROVED"}:
                await self.session.emit("notice", text="這份計畫還不能執行。", kind="info")
                return
            audit = list(plan["execution"])
            audit.append({
                "at": time.time(),
                "step": "approve",
                "detail": "使用者同意執行。沒有外連訂位／付款介面，因此只留下稽核，不會下單。",
            })
            plan = self.store.update(
                plan["id"], status="COMPLETED", approval="approved", execution=audit,
            )
            await self.session.emit("plan", plan=self._public(plan))
            await self.session.emit(
                "notice",
                text="已記錄你同意執行。訂票與訂房尚未接上，不會真的下單。",
                kind="info",
            )

    async def _research(self, plan_id, text, key):
        try:
            tasks = [self._one(spec, text) for spec in AGENTS]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            findings, sources = [], []
            for spec, result in zip(AGENTS, results):
                if isinstance(result, Exception):
                    findings.append({
                        "agent": spec["id"], "ok": False, "summary": "這一路查詢失敗。",
                        "fresh": False, "at": time.time(),
                    })
                    continue
                findings.append(result)
                sources.extend(result.get("sources") or [])
            ok = [item for item in findings if item.get("ok")]
            lines = [f"{item['name']}：{item['summary']}" for item in ok] or ["這次沒有查到足夠資料。"]
            stale = any(not item.get("fresh") for item in findings)
            note = "部分資料來自本機快取，不一定是最新的。" if stale else "資料來自這次查詢。"
            body = note + "".join(lines)
            status = "READY_FOR_REVIEW" if ok else "FAILED"
            plan = self.store.update(
                plan_id,
                status=status,
                agents=[spec["id"] for spec in AGENTS],
                findings=findings,
                body=body[:900],
                sources=sources[:8],
            )
            await self.session.emit("plan", plan=self._public(plan))
            if not self.session._busy():
                spoken = "計畫好了。要我念重點，或是先不要執行，都可以直接說。"
                await self.session.emit("assistant", turn=self.session.epoch, text=spoken)
                raw = await asyncio.get_running_loop().run_in_executor(
                    self.session.speech.tts_pool, self.session.speech.synth,
                    spoken, self.session.voice, 1.0, self.session.language,
                )
                if raw and not self.session._busy():
                    await self.session.play(raw, answer=True)
        except Exception:
            LOG.exception("Plan research failed")
            self.store.update(plan_id, status="FAILED", body="研究中斷。")
        finally:
            self.running = max(0, self.running - 1)
            self._inflight.discard(key)

    async def _one(self, spec, text):
        query = spec["query"](text)
        started = time.time()
        live = []
        try:
            live = await asyncio.wait_for(self.session.brain.lookup("search", query, "zh"), timeout=12)
        except (Offline, asyncio.TimeoutError, Exception) as exc:
            LOG.info("Agent %s live lookup skipped (%s)", spec["id"], type(exc).__name__)
            live = []
        if live:
            summary = "；".join(item.get("title") or "" for item in live[:2] if item.get("title"))
            return {
                "agent": spec["id"], "name": spec["name"], "ok": True, "fresh": True,
                "summary": summary or spec["brief"], "at": started,
                "sources": [{"title": item.get("title"), "url": item.get("url")} for item in live[:2]],
            }
        cached = self.session.knowledge.offline_answer(query, "zh", kind=spec["offline_kind"])
        if cached and cached.get("quick"):
            return {
                "agent": spec["id"], "name": spec["name"], "ok": True, "fresh": False,
                "summary": cached["quick"][:160], "at": started,
                "sources": cached.get("results") or [],
            }
        return {
            "agent": spec["id"], "name": spec["name"], "ok": False, "fresh": False,
            "summary": "線上與本機都沒有可用資料。", "at": started, "sources": [],
        }

    def _public(self, plan):
        if not plan:
            return None
        return {
            "id": plan["id"],
            "title": plan["title"],
            "status": plan["status"],
            "body": plan["body"],
            "approval": plan["approval"],
            "agents": plan["agents"],
            "sources": plan["sources"][:4],
            "updated": plan["updated"],
        }

    def _public_list(self):
        return [self._public(plan) for plan in self.store.list_recent()]
