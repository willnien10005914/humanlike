"""Persistent plans. Research may run unattended; execution stays behind an explicit approval."""
import json
import sqlite3
import time
import uuid
from pathlib import Path

STATUSES = (
    "DRAFT", "RESEARCHING", "READY_FOR_REVIEW", "APPROVED",
    "EXECUTING", "COMPLETED", "FAILED", "CANCELLED", "REQUIRES_UPDATE",
)


class PlanStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS plans (
                id TEXT PRIMARY KEY,
                title TEXT,
                request TEXT,
                status TEXT,
                created REAL,
                updated REAL,
                agents TEXT,
                findings TEXT,
                body TEXT,
                sources TEXT,
                approval TEXT,
                execution TEXT
            )"""
        )
        self.db.commit()

    def create(self, title, request):
        now = time.time()
        plan_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO plans VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (plan_id, title, request, "RESEARCHING", now, now, "[]", "[]", "", "[]", "pending", "[]"),
        )
        self.db.commit()
        return self.get(plan_id)

    def get(self, plan_id):
        row = self.db.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
        return self._row(row) if row else None

    def latest(self):
        row = self.db.execute("SELECT * FROM plans ORDER BY updated DESC LIMIT 1").fetchone()
        return self._row(row) if row else None

    def list_recent(self, limit=8):
        rows = self.db.execute("SELECT * FROM plans ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(row) for row in rows]

    def update(self, plan_id, **fields):
        current = self.get(plan_id)
        if not current:
            return None
        allowed = {"title", "status", "agents", "findings", "body", "sources", "approval", "execution"}
        for key, value in fields.items():
            if key in allowed:
                current[key] = value
        current["updated"] = time.time()
        self.db.execute(
            """UPDATE plans SET title=?, status=?, updated=?, agents=?, findings=?, body=?,
               sources=?, approval=?, execution=? WHERE id=?""",
            (
                current["title"], current["status"], current["updated"],
                json.dumps(current["agents"], ensure_ascii=False),
                json.dumps(current["findings"], ensure_ascii=False),
                current["body"],
                json.dumps(current["sources"], ensure_ascii=False),
                current["approval"],
                json.dumps(current["execution"], ensure_ascii=False),
                plan_id,
            ),
        )
        self.db.commit()
        return self.get(plan_id)

    def close(self):
        self.db.close()

    @staticmethod
    def _row(row):
        data = dict(row)
        for key in ("agents", "findings", "sources", "execution"):
            try:
                data[key] = json.loads(data[key] or "[]")
            except json.JSONDecodeError:
                data[key] = []
        return data
