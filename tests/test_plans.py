import tempfile
import unittest
from pathlib import Path

from plans import PlanStore


class PlanStoreTests(unittest.TestCase):
    def test_lifecycle_keeps_approval_separate_from_research(self):
        with tempfile.TemporaryDirectory() as folder:
            store = PlanStore(Path(folder) / "plans.sqlite")
            plan = store.create("日本五天", "幫我規劃日本五天")
            self.assertEqual(plan["status"], "RESEARCHING")
            ready = store.update(
                plan["id"], status="READY_FOR_REVIEW", body="東京兩天，京都三天。", approval="pending",
            )
            self.assertEqual(ready["approval"], "pending")
            done = store.update(
                plan["id"], status="COMPLETED", approval="approved",
                execution=[{"step": "approve", "detail": "no booking"}],
            )
            self.assertEqual(done["status"], "COMPLETED")
            self.assertEqual(done["execution"][0]["step"], "approve")
            self.assertEqual(store.latest()["id"], plan["id"])
            store.close()


if __name__ == "__main__":
    unittest.main()
