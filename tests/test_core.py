from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.config import AppConfig, RuntimeConfig
from app.db import AgentDB
from app.memory import PersonaMemoryEngine
from app.providers import MockProvider, extract_json_object
from app.runtime import AlwaysOnRuntime


class PersonaAgentCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "soul").mkdir(parents=True, exist_ok=True)
        (self.root / "soul" / "SOUL.md").write_text("# SOUL\n测试军师锚点", encoding="utf-8")
        (self.root / "soul" / "PROFILE_SEED.md").write_text(
            "## habit\n- [long_term] 早起深度工作\n## honor\n- [long_term] 获得年度创新奖\n",
            encoding="utf-8",
        )
        self.cfg = AppConfig(
            provider="mock",
            runtime=RuntimeConfig(db_path=str(self.root / "test.db")),
            root_dir=self.root,
        )
        self.db = AgentDB(self.cfg.db_file)
        self.memory = PersonaMemoryEngine(self.db, self.cfg.soul_file, self.cfg.profile_seed_file)
        self.runtime = AlwaysOnRuntime(self.cfg, db=self.db, memory=self.memory, provider=MockProvider())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_inbox_idempotency_and_scope_lock(self) -> None:
        id1, created1 = self.db.enqueue_event("cli", "user_message", {"text": "hello"}, dedup_key="k1")
        id2, created2 = self.db.enqueue_event("cli", "user_message", {"text": "hello"}, dedup_key="k1")
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(id1, id2)

        # Second event in same scope cannot be leased while first is leased
        self.db.enqueue_event("cli", "user_message", {"text": "second"}, scope="default")
        leased1 = self.db.lease_next_event("w1")
        self.assertIsNotNone(leased1)
        leased2 = self.db.lease_next_event("w2")
        self.assertIsNone(leased2)

        self.db.complete_event(leased1["id"])
        leased3 = self.db.lease_next_event("w2")
        self.assertIsNotNone(leased3)

    def test_pgmem_trait_shift_and_rollback(self) -> None:
        ev1 = self.db.add_memory_event("cli", "user", "我习惯晚上工作")
        r1 = self.db.upsert_trait("habit", "作息习惯", "习惯晚上工作", evidence_event_id=ev1)
        self.assertEqual(r1["action"], "created")
        self.assertEqual(r1["version"], 1)

        ev2 = self.db.add_memory_event("cli", "user", "现在改成早起工作")
        r2 = self.db.upsert_trait("habit", "作息习惯", "现在改成早起工作", evidence_event_id=ev2)
        self.assertEqual(r2["action"], "shifted")
        self.assertEqual(r2["version"], 2)

        active = self.db.list_traits(category="habit")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["content"], "现在改成早起工作")
        edge_types = {e["edge_type"] for e in active[0]["edges"]}
        self.assertIn("SHIFT_TO", edge_types)
        self.assertIn("SUPPORT", edge_types)

        # Rollback restores v1
        ok = self.db.rollback_trait(r2["id"])
        self.assertTrue(ok)
        restored = self.db.list_traits(category="habit")
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["content"], "习惯晚上工作")

    def test_seed_ingest(self) -> None:
        res = self.memory.ingest_profile_seed()
        self.assertEqual(res["imported"], 2)
        traits = self.db.list_traits()
        cats = {t["category"] for t in traits}
        self.assertEqual(cats, {"habit", "honor"})

    def test_timer_wakeup_and_quiet_hours_digest(self) -> None:
        past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat(timespec="seconds")
        self.db.schedule_timer(due_at=past, reason="检查今日复盘")
        # Process at 2:00 AM local -> non-high proactive timer should downgrade to digest
        res = self.runtime.process_one(now_local=datetime(2026, 11, 29, 2, 0, 0))
        self.assertIsNotNone(res)
        self.assertEqual(res["delivery_mode"], "digest")

    def test_deferred_approval_flow(self) -> None:
        self.db.enqueue_event("local_ui", "user_message", {"text": "帮我发邮件给合作方"})
        res = self.runtime.process_one()
        self.assertIsNotNone(res)
        approvals = self.db.list_approvals(status="pending")
        self.assertEqual(len(approvals), 1)

        decided = self.db.decide_approval(approvals[0]["id"], approved=True, note="同意")
        self.assertEqual(decided["status"], "approved")

    def test_extract_json_object(self) -> None:
        raw = '前置说明\n```json\n{"delivery_mode":"silent","reply":"","actions":[]}\n```'
        parsed = extract_json_object(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["delivery_mode"], "silent")

    def test_vault_export_and_restore(self) -> None:
        from app.vault import VaultSyncManager

        vault_dir = self.root / "vault"
        vault_dir.mkdir(parents=True, exist_ok=True)
        self.memory.ingest_profile_seed()
        self.db.add_task("推进 ThreeBS 实验", priority="high")

        vm = VaultSyncManager(self.db, vault_dir, auto_sync=False)
        exp = vm.export_snapshot()
        self.assertTrue(exp["ok"])
        self.assertGreaterEqual(exp["counts"]["persona_traits"], 2)

        # Restore into a brand-new empty DB (simulating another computer)
        db2 = AgentDB(self.root / "restored.db")
        vm2 = VaultSyncManager(db2, vault_dir, auto_sync=False)
        res = vm2.restore_from_vault(git_pull=False)
        self.assertTrue(res["ok"])
        self.assertEqual(len(db2.list_traits()), len(self.db.list_traits()))
        self.assertEqual(len(db2.list_tasks()), 1)

    def test_switch_model_sources(self) -> None:
        r1 = self.runtime.switch_model("qoder", "Qwen4-Max")
        self.assertEqual(r1["provider"], "qoder")
        self.assertEqual(r1["active_model"], "Qwen4-Max")

        r2 = self.runtime.switch_model("gemini", "gemini-2.5-pro")
        self.assertEqual(r2["provider"], "gemini")
        self.assertEqual(r2["active_model"], "gemini-2.5-pro")

        r3 = self.runtime.switch_model("gpt", "gpt-5.2")
        self.assertEqual(r3["provider"], "gpt")
        self.assertEqual(r3["active_model"], "gpt-5.2")


if __name__ == "__main__":
    unittest.main()
