from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .providers import MODEL_CATALOG
from .runtime import AlwaysOnRuntime


def make_handler(runtime: AlwaysOnRuntime, web_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep local terminal clean
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def _check_auth(self, qs: dict[str, list[str]]) -> bool:
            token = (runtime.cfg.runtime.auth_token or "").strip()
            if not token:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr == f"Bearer {token}":
                return True
            if qs.get("token", [""])[0] == token:
                return True
            cookie = self.headers.get("Cookie", "")
            if f"persona_token={token}" in cookie:
                return True
            return False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if not self._check_auth(qs):
                self._send_json({"error": "Unauthorized (missing auth_token)"}, status=401)
                return

            if path == "/" or path == "/index.html":
                html_file = web_dir / "index.html"
                content = html_file.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                if runtime.cfg.runtime.auth_token and qs.get("token", [""])[0] == runtime.cfg.runtime.auth_token:
                    self.send_header("Set-Cookie", f"persona_token={runtime.cfg.runtime.auth_token}; HttpOnly; SameSite=Lax; Path=/")
                self.end_headers()
                self.wfile.write(content)
                return

            if path == "/api/state":
                self._send_json(
                    {
                        "provider": runtime.cfg.normalized_provider,
                        "active_model": runtime.cfg.active_model,
                        "model_catalog": MODEL_CATALOG,
                        "stats": runtime.db.get_stats(),
                        "outbox": runtime.db.list_outbox(limit=40),
                        "traits": runtime.db.list_traits(include_inactive=False),
                        "tasks": runtime.db.list_tasks(),
                        "approvals": runtime.db.list_approvals(),
                        "timers": runtime.db.list_timers(limit=25),
                        "inbox": runtime.db.list_inbox(limit=20),
                        "memories": runtime.db.list_memory_events(limit=25),
                    }
                )
                return

            if path == "/api/traits":
                cat = qs.get("category", [None])[0]
                self._send_json({"traits": runtime.db.list_traits(category=cat)})
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if not self._check_auth(qs):
                self._send_json({"error": "Unauthorized (missing auth_token)"}, status=401)
                return
            try:
                body = self._read_json()
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON"}, status=400)
                return

            if path == "/api/model":
                provider = str(body.get("provider") or "").strip()
                model = str(body.get("model") or "").strip()
                try:
                    res = runtime.switch_model(provider, model)
                    self._send_json(res)
                except ValueError as e:
                    self._send_json({"error": str(e)}, status=400)
                return

            if path == "/api/message":
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json({"error": "text is required"}, status=400)
                    return
                ev_id, created = runtime.db.enqueue_event(
                    source="local_ui",
                    event_type="user_message",
                    payload={"text": text},
                    dedup_key=body.get("dedup_key"),
                )
                self._send_json({"inbox_id": ev_id, "created": created})
                return

            if path == "/api/traits":
                cat = str(body.get("category") or "knowledge")
                title = str(body.get("title") or "").strip()
                content = str(body.get("content") or "").strip()
                horizon = "short_term" if body.get("horizon") == "short_term" else "long_term"
                if not content:
                    self._send_json({"error": "content is required"}, status=400)
                    return
                if not title:
                    title = content[:24]
                ev_id = runtime.db.add_memory_event(
                    source="local_ui_manual",
                    role="user",
                    content=f"[{cat}] {title}: {content}",
                    summary="Manual persona trait entry",
                    tags=["manual", cat],
                )
                res = runtime.db.upsert_trait(
                    category=cat,
                    title=title,
                    content=content,
                    horizon=horizon,
                    confidence=0.95,
                    evidence_event_id=ev_id,
                    relation_note="manually entered by user",
                    actor="user",
                )
                self._send_json(res)
                return

            if path == "/api/traits/rollback":
                trait_id = str(body.get("trait_id") or "")
                ok = runtime.db.rollback_trait(trait_id, actor="user")
                self._send_json({"ok": ok})
                return

            if path == "/api/ingest-seed":
                res = runtime.memory.ingest_profile_seed()
                runtime.vault.trigger_async_backup("chore: sync after seed ingest")
                self._send_json(res)
                return

            if path == "/api/vault/backup":
                res = runtime.vault.backup_to_github("chore: manual backup from local UI")
                self._send_json(res)
                return

            if path == "/api/vault/restore":
                res = runtime.vault.restore_from_vault(git_pull=True)
                self._send_json(res)
                return

            if path == "/api/tasks":
                title = str(body.get("title") or "").strip()
                if not title:
                    self._send_json({"error": "title is required"}, status=400)
                    return
                tid = runtime.db.add_task(
                    title=title,
                    details=str(body.get("details") or ""),
                    priority=str(body.get("priority") or "medium"),
                    due_at=body.get("due_at"),
                )
                self._send_json({"task_id": tid})
                return

            if path == "/api/tasks/status":
                tid = str(body.get("task_id") or "")
                status = str(body.get("status") or "done")
                ok = runtime.db.update_task_status(tid, status)
                self._send_json({"ok": ok})
                return

            if path == "/api/timers":
                due_at = str(body.get("due_at") or "").strip()
                reason = str(body.get("reason") or "").strip()
                if not due_at or not reason:
                    self._send_json({"error": "due_at and reason are required"}, status=400)
                    return
                tmr_id = runtime.db.schedule_timer(due_at=due_at, reason=reason)
                self._send_json({"timer_id": tmr_id})
                return

            if path == "/api/approvals/decide":
                app_id = str(body.get("approval_id") or "")
                approved = bool(body.get("approved"))
                note = str(body.get("note") or "")
                decided = runtime.db.decide_approval(app_id, approved=approved, note=note)
                if not decided:
                    self._send_json({"error": "approval not found or already decided"}, status=404)
                    return
                # Resume paused flow by injecting approval_decision back into Inbox
                runtime.db.enqueue_event(
                    source="approval_ui",
                    event_type="approval_decision",
                    payload={
                        "approval_id": app_id,
                        "action_name": decided["action_name"],
                        "approved": approved,
                        "note": note,
                    },
                    dedup_key=f"approval:{app_id}",
                )
                self._send_json({"ok": True, "decision": decided["status"]})
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def start_server(runtime: AlwaysOnRuntime) -> ThreadingHTTPServer:
    web_dir = runtime.cfg.root_dir / "web"
    server = ThreadingHTTPServer(
        (runtime.cfg.runtime.host, runtime.cfg.runtime.port),
        make_handler(runtime, web_dir),
    )
    return server
