from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

from .db import AgentDB, utc_now


class VaultSyncManager:
    """Exports/restores full SQLite state to a private GitHub vault repository."""

    def __init__(self, db: AgentDB, vault_dir: Path | None, auto_sync: bool = False) -> None:
        self.db = db
        self.vault_dir = vault_dir
        self.auto_sync = auto_sync
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.vault_dir is not None and self.vault_dir.exists()

    @property
    def snapshot_file(self) -> Path:
        assert self.vault_dir is not None
        return self.vault_dir / "snapshots" / "persona_snapshot.json"

    def export_snapshot(self) -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "vault_dir is not configured or does not exist"}

        with self.db.transaction() as conn:
            payload = {
                "schema_version": 1,
                "exported_at": utc_now(),
                "persona_traits": [dict(r) for r in conn.execute("SELECT * FROM persona_traits ORDER BY created_at ASC").fetchall()],
                "trait_edges": [dict(r) for r in conn.execute("SELECT * FROM trait_edges ORDER BY created_at ASC").fetchall()],
                "task_ledger": [dict(r) for r in conn.execute("SELECT * FROM task_ledger ORDER BY created_at ASC").fetchall()],
                "memory_events": [dict(r) for r in conn.execute("SELECT * FROM memory_events ORDER BY created_at ASC").fetchall()],
                "timers": [dict(r) for r in conn.execute("SELECT * FROM timers ORDER BY created_at ASC").fetchall()],
                "pending_approvals": [dict(r) for r in conn.execute("SELECT * FROM pending_approvals ORDER BY created_at ASC").fetchall()],
                "outbox": [dict(r) for r in conn.execute("SELECT * FROM outbox ORDER BY created_at ASC").fetchall()],
            }

        self.snapshot_file.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "ok": True,
            "snapshot_file": str(self.snapshot_file),
            "counts": {k: len(v) for k, v in payload.items() if isinstance(v, list)},
        }

    def backup_to_github(self, reason: str = "chore: auto-sync persona snapshot") -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "vault_dir is not configured"}

        with self._lock:
            exp = self.export_snapshot()
            if not exp.get("ok"):
                return exp

            assert self.vault_dir is not None
            cwd = str(self.vault_dir)
            if not (self.vault_dir / ".git").exists():
                return {**exp, "pushed": False, "note": "vault_dir is not a git repo; snapshot written locally only"}

            subprocess.run(["git", "add", "snapshots/persona_snapshot.json"], cwd=cwd, capture_output=True, text=True)
            st = subprocess.run(["git", "status", "--porcelain", "snapshots/persona_snapshot.json"], cwd=cwd, capture_output=True, text=True)
            if not (st.stdout or "").strip():
                return {**exp, "pushed": False, "note": "no snapshot diff to push"}

            commit = subprocess.run(["git", "commit", "-m", reason], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if commit.returncode != 0:
                return {**exp, "pushed": False, "error": (commit.stderr or commit.stdout).strip()}

            push = subprocess.run(["git", "push", "origin", "main"], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if push.returncode != 0:
                return {**exp, "pushed": False, "error": (push.stderr or push.stdout).strip()}

            return {**exp, "pushed": True, "reason": reason}

    def trigger_async_backup(self, reason: str = "chore: auto-sync persona snapshot") -> None:
        if not (self.enabled and self.auto_sync):
            return
        t = threading.Thread(target=self.backup_to_github, args=(reason,), name="vault-git-sync", daemon=True)
        t.start()

    def restore_from_vault(self, git_pull: bool = True) -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "vault_dir is not configured"}
        assert self.vault_dir is not None

        if git_pull and (self.vault_dir / ".git").exists():
            subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=str(self.vault_dir), capture_output=True, text=True, timeout=60)

        if not self.snapshot_file.exists():
            return {"ok": False, "error": f"snapshot not found: {self.snapshot_file}"}

        data = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
        restored: dict[str, int] = {}

        table_columns = {
            "memory_events": ["id", "source", "role", "content", "summary", "tags_json", "created_at"],
            "persona_traits": ["id", "category", "horizon", "title", "content", "confidence", "status", "version", "superseded_by", "created_at", "updated_at"],
            "trait_edges": ["id", "edge_type", "from_node_type", "from_node_id", "to_trait_id", "note", "created_at"],
            "task_ledger": ["id", "title", "details", "priority", "status", "due_at", "source_event_id", "created_at", "updated_at"],
            "timers": ["id", "due_at", "reason", "payload_json", "scope", "status", "fired_event_id", "created_at"],
            "pending_approvals": ["id", "inbox_id", "action_name", "action_args_json", "reason", "risk_level", "status", "decision_note", "created_at", "decided_at"],
            "outbox": ["id", "inbox_id", "channel", "delivery_mode", "priority", "content", "status", "created_at", "delivered_at"],
        }

        with self.db.transaction() as conn:
            for table, cols in table_columns.items():
                rows = data.get(table, [])
                placeholders = ",".join("?" for _ in cols)
                col_sql = ",".join(cols)
                sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
                count = 0
                for row in rows:
                    vals = [row.get(c) for c in cols]
                    conn.execute(sql, vals)
                    count += 1
                restored[table] = count

        return {"ok": True, "restored": restored, "exported_at": data.get("exported_at")}
