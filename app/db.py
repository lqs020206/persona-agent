from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- 1. Event Inbox: idempotent durable queue (pending -> leased -> done / failed)
CREATE TABLE IF NOT EXISTS inbox (
    id TEXT PRIMARY KEY,
    dedup_key TEXT UNIQUE,
    source TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'default',
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    lease_owner TEXT,
    leased_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inbox_status_created ON inbox(status, created_at);

-- 2. Timers: self-wakeup alarms that feed back into inbox
CREATE TABLE IF NOT EXISTS timers (
    id TEXT PRIMARY KEY,
    due_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'default',
    status TEXT NOT NULL DEFAULT 'scheduled',
    fired_event_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_timers_status_due ON timers(status, due_at);

-- 3. Outbox: restrained communication channel (silent / digest / immediate / approval)
CREATE TABLE IF NOT EXISTS outbox (
    id TEXT PRIMARY KEY,
    inbox_id TEXT,
    channel TEXT NOT NULL DEFAULT 'local_ui',
    delivery_mode TEXT NOT NULL DEFAULT 'immediate',
    priority TEXT NOT NULL DEFAULT 'normal',
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    delivered_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_outbox_created ON outbox(created_at DESC);

-- 4. Episodic Memory Events (immutable ground-truth log)
CREATE TABLE IF NOT EXISTS memory_events (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_events_created ON memory_events(created_at DESC);

-- 5. Persona Traits (PGMem Persona Layer: habit / knowledge / honor / goal)
CREATE TABLE IF NOT EXISTS persona_traits (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    horizon TEXT NOT NULL DEFAULT 'long_term',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.8,
    status TEXT NOT NULL DEFAULT 'active',
    version INTEGER NOT NULL DEFAULT 1,
    superseded_by TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traits_active ON persona_traits(status, category);

-- 6. Provenance & Evolution Edges (SUPPORT / CONTRADICT / SHIFT_TO)
CREATE TABLE IF NOT EXISTS trait_edges (
    id TEXT PRIMARY KEY,
    edge_type TEXT NOT NULL,
    from_node_type TEXT NOT NULL,
    from_node_id TEXT NOT NULL,
    to_trait_id TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trait_edges_to ON trait_edges(to_trait_id);

-- 7. Task Ledger (cross-day commitments & action items)
CREATE TABLE IF NOT EXISTS task_ledger (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'open',
    due_at TEXT,
    source_event_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON task_ledger(status, priority);

-- 8. Deferred Tool Call Approvals (L3 high-risk actions paused for human sign-off)
CREATE TABLE IF NOT EXISTS pending_approvals (
    id TEXT PRIMARY KEY,
    inbox_id TEXT,
    action_name TEXT NOT NULL,
    action_args_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    risk_level TEXT NOT NULL DEFAULT 'L3',
    status TEXT NOT NULL DEFAULT 'pending',
    decision_note TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON pending_approvals(status, created_at);

-- 9. Audit Log (state transitions for AOEP-style governance & rollback)
CREATE TABLE IF NOT EXISTS audit_log (
    id TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


class AgentDB:
    """Thread-safe SQLite store for all Always-On Agent primitives."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)

    def _audit(
        self,
        conn: sqlite3.Connection,
        actor: str,
        action: str,
        target_type: str,
        target_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_log (id, actor, action, target_type, target_id, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                actor,
                action,
                target_type,
                target_id,
                json.dumps(details or {}, ensure_ascii=False),
                utc_now(),
            ),
        )

    # ---------- 1. Inbox ----------
    def enqueue_event(
        self,
        source: str,
        event_type: str,
        payload: dict[str, Any],
        scope: str = "default",
        dedup_key: str | None = None,
    ) -> tuple[str, bool]:
        """Insert event into inbox. Returns (event_id, created)."""
        now = utc_now()
        event_id = str(uuid.uuid4())
        with self.transaction() as conn:
            if dedup_key:
                existing = conn.execute(
                    "SELECT id FROM inbox WHERE dedup_key = ?", (dedup_key,)
                ).fetchone()
                if existing:
                    return str(existing["id"]), False
            conn.execute(
                """
                INSERT INTO inbox (
                    id, dedup_key, source, scope, event_type, payload_json,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    event_id,
                    dedup_key,
                    source,
                    scope,
                    event_type,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            return event_id, True

    def lease_next_event(self, worker_id: str) -> dict[str, Any] | None:
        """Atomically lease the oldest pending event whose scope is not currently leased."""
        now = utc_now()
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM inbox
                WHERE status = 'pending'
                  AND scope NOT IN (SELECT scope FROM inbox WHERE status = 'leased')
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            conn.execute(
                """
                UPDATE inbox
                SET status = 'leased', lease_owner = ?, leased_at = ?,
                    attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (worker_id, now, now, row["id"]),
            )
            item = dict(row)
            item["payload"] = json.loads(item["payload_json"])
            return item

    def complete_event(self, event_id: str, error: str | None = None) -> None:
        status = "failed" if error else "done"
        with self.transaction() as conn:
            conn.execute(
                "UPDATE inbox SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, utc_now(), event_id),
            )

    def list_inbox(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM inbox ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d["payload_json"])
                out.append(d)
            return out

    # ---------- 2. Timers ----------
    def schedule_timer(
        self,
        due_at: str,
        reason: str,
        payload: dict[str, Any] | None = None,
        scope: str = "default",
    ) -> str:
        timer_id = str(uuid.uuid4())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO timers (id, due_at, reason, payload_json, scope, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'scheduled', ?)
                """,
                (
                    timer_id,
                    due_at,
                    reason,
                    json.dumps(payload or {}, ensure_ascii=False),
                    scope,
                    utc_now(),
                ),
            )
            self._audit(conn, "agent", "schedule_timer", "timer", timer_id, {"due_at": due_at, "reason": reason})
        return timer_id

    def fire_due_timers(self, now_iso: str | None = None) -> list[str]:
        """Move due timers into inbox as timer_wakeup events."""
        now = now_iso or utc_now()
        fired_event_ids: list[str] = []
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM timers
                WHERE status = 'scheduled' AND due_at <= ?
                ORDER BY due_at ASC
                """,
                (now,),
            ).fetchall()
            for r in rows:
                ev_id = str(uuid.uuid4())
                payload = {
                    "timer_id": r["id"],
                    "reason": r["reason"],
                    "data": json.loads(r["payload_json"]),
                }
                conn.execute(
                    """
                    INSERT INTO inbox (
                        id, dedup_key, source, scope, event_type, payload_json,
                        status, created_at, updated_at
                    ) VALUES (?, ?, 'timer', ?, 'timer_wakeup', ?, 'pending', ?, ?)
                    """,
                    (
                        ev_id,
                        f"timer:{r['id']}",
                        r["scope"],
                        json.dumps(payload, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE timers SET status = 'fired', fired_event_id = ? WHERE id = ?",
                    (ev_id, r["id"]),
                )
                fired_event_ids.append(ev_id)
        return fired_event_ids

    def list_timers(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM timers ORDER BY due_at ASC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------- 3. Outbox ----------
    def enqueue_outbox(
        self,
        content: str,
        inbox_id: str | None = None,
        channel: str = "local_ui",
        delivery_mode: str = "immediate",
        priority: str = "normal",
    ) -> str:
        out_id = str(uuid.uuid4())
        now = utc_now()
        status = "delivered" if delivery_mode == "immediate" else "queued_digest"
        delivered_at = now if delivery_mode == "immediate" else None
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO outbox (
                    id, inbox_id, channel, delivery_mode, priority,
                    content, status, created_at, delivered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (out_id, inbox_id, channel, delivery_mode, priority, content, status, now, delivered_at),
            )
        return out_id

    def list_outbox(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM outbox ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------- 4. Memory Events ----------
    def add_memory_event(
        self,
        source: str,
        role: str,
        content: str,
        summary: str | None = None,
        tags: list[str] | None = None,
    ) -> str:
        ev_id = str(uuid.uuid4())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_events (id, source, role, content, summary, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev_id,
                    source,
                    role,
                    content,
                    summary,
                    json.dumps(tags or [], ensure_ascii=False),
                    utc_now(),
                ),
            )
        return ev_id

    def list_memory_events(self, limit: int = 40) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["tags"] = json.loads(d["tags_json"])
                out.append(d)
            return out

    # ---------- 5 & 6. Persona Traits & Provenance Edges ----------
    def upsert_trait(
        self,
        category: str,
        title: str,
        content: str,
        horizon: str = "long_term",
        confidence: float = 0.85,
        evidence_event_id: str | None = None,
        relation_note: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        """PGMem-style trait write:
        - If an active trait with same (category, title) exists with identical content -> SUPPORT edge.
        - If content changed -> supersede old trait with SHIFT_TO edge (preserving full rollback history).
        - Otherwise create new trait + SUPPORT edge to evidence event.
        """
        now = utc_now()
        with self.transaction() as conn:
            existing = conn.execute(
                """
                SELECT * FROM persona_traits
                WHERE status = 'active' AND category = ? AND lower(title) = lower(?)
                ORDER BY version DESC LIMIT 1
                """,
                (category, title.strip()),
            ).fetchone()

            if existing and existing["content"].strip() == content.strip():
                new_conf = min(1.0, float(existing["confidence"]) + 0.03)
                conn.execute(
                    "UPDATE persona_traits SET confidence = ?, updated_at = ? WHERE id = ?",
                    (new_conf, now, existing["id"]),
                )
                if evidence_event_id:
                    conn.execute(
                        """
                        INSERT INTO trait_edges (id, edge_type, from_node_type, from_node_id, to_trait_id, note, created_at)
                        VALUES (?, 'SUPPORT', 'event', ?, ?, ?, ?)
                        """,
                        (str(uuid.uuid4()), evidence_event_id, existing["id"], relation_note or "reinforced", now),
                    )
                return {"id": existing["id"], "action": "reinforced", "version": existing["version"]}

            new_id = str(uuid.uuid4())
            version = (int(existing["version"]) + 1) if existing else 1
            conn.execute(
                """
                INSERT INTO persona_traits (
                    id, category, horizon, title, content, confidence,
                    status, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (new_id, category, horizon, title.strip(), content.strip(), confidence, version, now, now),
            )

            if existing:
                conn.execute(
                    """
                    UPDATE persona_traits
                    SET status = 'superseded', superseded_by = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_id, now, existing["id"]),
                )
                conn.execute(
                    """
                    INSERT INTO trait_edges (id, edge_type, from_node_type, from_node_id, to_trait_id, note, created_at)
                    VALUES (?, 'SHIFT_TO', 'trait', ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), existing["id"], new_id, relation_note or "preference evolved", now),
                )

            if evidence_event_id:
                conn.execute(
                    """
                    INSERT INTO trait_edges (id, edge_type, from_node_type, from_node_id, to_trait_id, note, created_at)
                    VALUES (?, 'SUPPORT', 'event', ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), evidence_event_id, new_id, relation_note or "grounded in event", now),
                )

            self._audit(
                conn,
                actor,
                "shift_trait" if existing else "create_trait",
                "persona_trait",
                new_id,
                {"category": category, "title": title, "previous_id": existing["id"] if existing else None},
            )
            return {
                "id": new_id,
                "action": "shifted" if existing else "created",
                "version": version,
                "previous_id": existing["id"] if existing else None,
            }

    def rollback_trait(self, trait_id: str, actor: str = "user") -> bool:
        """Roll back a trait to its previous superseded version (or archive it if v1)."""
        now = utc_now()
        with self.transaction() as conn:
            curr = conn.execute("SELECT * FROM persona_traits WHERE id = ?", (trait_id,)).fetchone()
            if not curr or curr["status"] != "active":
                return False
            conn.execute(
                "UPDATE persona_traits SET status = 'rolled_back', updated_at = ? WHERE id = ?",
                (now, trait_id),
            )
            prev = conn.execute(
                "SELECT * FROM persona_traits WHERE superseded_by = ? ORDER BY version DESC LIMIT 1",
                (trait_id,),
            ).fetchone()
            if prev:
                conn.execute(
                    "UPDATE persona_traits SET status = 'active', superseded_by = NULL, updated_at = ? WHERE id = ?",
                    (now, prev["id"]),
                )
            self._audit(
                conn,
                actor,
                "rollback_trait",
                "persona_trait",
                trait_id,
                {"restored_id": prev["id"] if prev else None},
            )
            return True

    def list_traits(self, category: str | None = None, include_inactive: bool = False) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            clauses = []
            params: list[Any] = []
            if not include_inactive:
                clauses.append("status = 'active'")
            if category:
                clauses.append("category = ?")
                params.append(category)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM persona_traits {where} ORDER BY category ASC, updated_at DESC",
                params,
            ).fetchall()
            traits = []
            for r in rows:
                d = dict(r)
                edges = conn.execute(
                    "SELECT edge_type, from_node_type, from_node_id, note, created_at FROM trait_edges WHERE to_trait_id = ?",
                    (d["id"],),
                ).fetchall()
                d["edges"] = [dict(e) for e in edges]
                traits.append(d)
            return traits

    # ---------- 7. Task Ledger ----------
    def add_task(
        self,
        title: str,
        details: str = "",
        priority: str = "medium",
        due_at: str | None = None,
        source_event_id: str | None = None,
    ) -> str:
        task_id = str(uuid.uuid4())
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO task_ledger (
                    id, title, details, priority, status, due_at, source_event_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?)
                """,
                (task_id, title.strip(), details.strip(), priority, due_at, source_event_id, now, now),
            )
            self._audit(conn, "agent", "add_task", "task", task_id, {"title": title})
        return task_id

    def update_task_status(self, task_id: str, status: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE task_ledger SET status = ?, updated_at = ? WHERE id = ?",
                (status, utc_now(), task_id),
            )
            if cur.rowcount > 0:
                self._audit(conn, "user_or_agent", "update_task", "task", task_id, {"status": status})
                return True
            return False

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM task_ledger WHERE status = ? ORDER BY updated_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM task_ledger ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END, updated_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    # ---------- 8. Deferred Tool Approvals ----------
    def create_approval(
        self,
        action_name: str,
        action_args: dict[str, Any],
        reason: str,
        inbox_id: str | None = None,
        risk_level: str = "L3",
    ) -> str:
        approval_id = str(uuid.uuid4())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO pending_approvals (
                    id, inbox_id, action_name, action_args_json, reason, risk_level, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    approval_id,
                    inbox_id,
                    action_name,
                    json.dumps(action_args, ensure_ascii=False),
                    reason,
                    risk_level,
                    utc_now(),
                ),
            )
            self._audit(conn, "agent", "request_approval", "approval", approval_id, {"action": action_name})
        return approval_id

    def decide_approval(self, approval_id: str, approved: bool, note: str = "") -> dict[str, Any] | None:
        decision = "approved" if approved else "rejected"
        now = utc_now()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM pending_approvals WHERE id = ?", (approval_id,)).fetchone()
            if not row or row["status"] != "pending":
                return None
            conn.execute(
                "UPDATE pending_approvals SET status = ?, decision_note = ?, decided_at = ? WHERE id = ?",
                (decision, note, now, approval_id),
            )
            self._audit(conn, "user", f"approval_{decision}", "approval", approval_id, {"note": note})
            item = dict(row)
            item["status"] = decision
            item["action_args"] = json.loads(item["action_args_json"])
            return item

    def list_approvals(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM pending_approvals WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pending_approvals ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, created_at DESC"
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["action_args"] = json.loads(d["action_args_json"])
                out.append(d)
            return out

    # ---------- Stats ----------
    def get_stats(self) -> dict[str, Any]:
        with self.transaction() as conn:
            return {
                "inbox_pending": conn.execute("SELECT COUNT(*) FROM inbox WHERE status='pending'").fetchone()[0],
                "timers_scheduled": conn.execute("SELECT COUNT(*) FROM timers WHERE status='scheduled'").fetchone()[0],
                "traits_active": conn.execute("SELECT COUNT(*) FROM persona_traits WHERE status='active'").fetchone()[0],
                "memory_events": conn.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],
                "tasks_open": conn.execute("SELECT COUNT(*) FROM task_ledger WHERE status='open'").fetchone()[0],
                "approvals_pending": conn.execute("SELECT COUNT(*) FROM pending_approvals WHERE status='pending'").fetchone()[0],
                "outbox_total": conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0],
            }
