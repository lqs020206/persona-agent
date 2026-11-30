from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Any

from .config import AppConfig, persist_model_selection
from .db import AgentDB
from .memory import PersonaMemoryEngine, VALID_CATEGORIES
from .providers import BaseProvider, MODEL_CATALOG, build_provider
from .vault import VaultSyncManager


ACTION_PROTOCOL_PROMPT = """
你是一个本地常驻的 Always-On Persona Agent（用户的私人首席军师）。
每次你被一个离散事件唤醒，执行完本次 Run 后就会回到休眠状态。

你必须严格输出一个 JSON 对象，格式如下：
{
  "delivery_mode": "immediate" | "digest" | "silent",
  "priority": "low" | "normal" | "high",
  "reply": "给用户的回复（如果 delivery_mode 为 silent 可为空字符串）",
  "actions": [
    {
      "type": "upsert_trait",
      "category": "habit" | "knowledge" | "honor" | "goal",
      "horizon": "long_term" | "short_term",
      "title": "简短标题（不超过24字）",
      "content": "完整描述",
      "relation_note": "为何新增或演化"
    },
    {
      "type": "add_task",
      "title": "任务标题",
      "details": "任务详情",
      "priority": "low" | "medium" | "high",
      "due_at": "可选 ISO8601 时间"
    },
    {
      "type": "complete_task",
      "task_id": "已有任务 ID"
    },
    {
      "type": "schedule_timer",
      "due_at": "ISO8601 UTC 时间，例如 2026-11-30T01:00:00+00:00",
      "reason": "届时唤醒的原因"
    },
    {
      "type": "request_approval",
      "action_name": "高风险动作名",
      "action_args": {},
      "reason": "为何需要用户批准（L3 延迟审批）"
    }
  ]
}

规则：
1. actions 可以为空数组 []，只输出真正需要的动作。
2. 涉及对外发送、删除或不可逆操作，禁止直接执行，必须输出 request_approval。
3. 尊重用户注意力：非紧急背景整理可用 digest 或 silent；用户主动发消息时用 immediate。
4. 回答务必结合用户的个人数字化档案（习惯、知识、荣誉、目标），简洁、直击本质、有行动建议。
""".strip()


class AlwaysOnRuntime:
    """Background worker loop: Timers -> Inbox -> Persona Run -> Actions/Approvals -> Outbox."""

    def __init__(
        self,
        cfg: AppConfig,
        db: AgentDB | None = None,
        memory: PersonaMemoryEngine | None = None,
        provider: BaseProvider | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db or AgentDB(cfg.db_file)
        self.memory = memory or PersonaMemoryEngine(self.db, cfg.soul_file, cfg.profile_seed_file)
        self.provider = provider or build_provider(cfg)
        self.vault = VaultSyncManager(self.db, cfg.vault_path, auto_sync=cfg.runtime.auto_sync_vault)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.worker_id = "local-worker-1"

    def switch_model(self, provider: str, model: str) -> dict[str, Any]:
        p = provider.lower().strip()
        if p in ("qoder", "qodercli"):
            p = "qoder"
            self.cfg.qodercli.model = model or "Auto"
        elif p == "gemini":
            self.cfg.gemini.model = model or "gemini-2.5-pro"
        elif p in ("gpt", "openai", "openai_compat", "codex"):
            p = "gpt"
            self.cfg.openai_compat.model = model or "gpt-5.2"
        elif p == "mock":
            pass
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        self.cfg.provider = p
        self.provider = build_provider(self.cfg)
        try:
            persist_model_selection(self.cfg, p, self.cfg.active_model)
        except Exception:
            pass
        return {
            "ok": True,
            "provider": self.cfg.normalized_provider,
            "active_model": self.cfg.active_model,
        }

    def is_quiet_hours(self, now_local: datetime | None = None) -> bool:
        now = now_local or datetime.now()
        start = self.cfg.runtime.quiet_hours_start
        end = self.cfg.runtime.quiet_hours_end
        h = now.hour
        if start < end:
            return start <= h < end
        return h >= start or h < end

    def _build_prompts(self, event: dict[str, Any], ctx: dict[str, Any]) -> tuple[str, str]:
        system_prompt = f"{ctx['soul']}\n\n{ACTION_PROTOCOL_PROMPT}"
        payload_str = json.dumps(event["payload"], ensure_ascii=False, indent=2)
        traits_str = json.dumps(ctx["persona_traits"], ensure_ascii=False, indent=2)
        memories_str = json.dumps(ctx["recent_relevant_memories"], ensure_ascii=False, indent=2)
        tasks_str = json.dumps(ctx["open_tasks"], ensure_ascii=False, indent=2)

        user_prompt = (
            f"### 当前触发事件\n"
            f"type={event['event_type']} source={event['source']}\n"
            f"{payload_str}\n\n"
            f"### 用户数字化档案（PGMem 有效 Persona 节点）\n"
            f"{traits_str}\n\n"
            f"### 相关情景记忆\n"
            f"{memories_str}\n\n"
            f"### 当前未完成任务账本\n"
            f"{tasks_str}\n"
        )
        return system_prompt, user_prompt

    def _execute_actions(
        self,
        actions: list[dict[str, Any]],
        inbox_id: str,
        evidence_event_id: str,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for act in actions:
            if not isinstance(act, dict):
                continue
            kind = act.get("type")
            if kind == "upsert_trait":
                cat = act.get("category", "knowledge")
                if cat not in VALID_CATEGORIES:
                    cat = "knowledge"
                res = self.db.upsert_trait(
                    category=cat,
                    title=str(act.get("title") or act.get("content", "")[:24]),
                    content=str(act.get("content") or ""),
                    horizon="short_term" if act.get("horizon") == "short_term" else "long_term",
                    evidence_event_id=evidence_event_id,
                    relation_note=str(act.get("relation_note") or ""),
                    actor="agent",
                )
                results.append({"type": kind, **res})
            elif kind == "add_task":
                tid = self.db.add_task(
                    title=str(act.get("title") or "未命名任务"),
                    details=str(act.get("details") or ""),
                    priority=str(act.get("priority") or "medium"),
                    due_at=act.get("due_at"),
                    source_event_id=evidence_event_id,
                )
                results.append({"type": kind, "task_id": tid})
            elif kind == "complete_task" and act.get("task_id"):
                ok = self.db.update_task_status(str(act["task_id"]), "done")
                results.append({"type": kind, "ok": ok})
            elif kind == "schedule_timer" and act.get("due_at"):
                tmr_id = self.db.schedule_timer(
                    due_at=str(act["due_at"]),
                    reason=str(act.get("reason") or "Agent 自唤醒跟进"),
                )
                results.append({"type": kind, "timer_id": tmr_id})
            elif kind == "request_approval":
                app_id = self.db.create_approval(
                    action_name=str(act.get("action_name") or "high_risk_action"),
                    action_args=act.get("action_args") if isinstance(act.get("action_args"), dict) else {},
                    reason=str(act.get("reason") or "需要人工确认"),
                    inbox_id=inbox_id,
                )
                results.append({"type": kind, "approval_id": app_id})
        return results

    def process_one(self, now_local: datetime | None = None) -> dict[str, Any] | None:
        """Fire due timers and process at most one pending inbox event."""
        self.db.fire_due_timers()
        event = self.db.lease_next_event(self.worker_id)
        if not event:
            return None

        try:
            payload = event["payload"]
            query_text = payload.get("text") or payload.get("reason") or json.dumps(payload, ensure_ascii=False)

            # Record incoming episodic memory
            evidence_event_id = self.db.add_memory_event(
                source=event["source"],
                role="user" if event["event_type"] == "user_message" else "system",
                content=str(query_text),
                summary=f"{event['event_type']} from {event['source']}",
                tags=[event["event_type"], event["source"]],
            )

            ctx = self.memory.retrieve_context(str(query_text))
            sys_p, usr_p = self._build_prompts(event, ctx)
            decision = self.provider.generate(sys_p, usr_p)

            actions = decision.get("actions") if isinstance(decision.get("actions"), list) else []
            action_results = self._execute_actions(actions, event["id"], evidence_event_id)

            delivery_mode = str(decision.get("delivery_mode") or "immediate")
            priority = str(decision.get("priority") or "normal")
            reply = str(decision.get("reply") or "").strip()

            # Quiet hours discipline: non-user-initiated normal/low proactive alerts downgrade to digest
            if (
                event["event_type"] != "user_message"
                and delivery_mode == "immediate"
                and priority != "high"
                and self.is_quiet_hours(now_local)
            ):
                delivery_mode = "digest"

            outbox_id = None
            if delivery_mode != "silent" and reply:
                outbox_id = self.db.enqueue_outbox(
                    content=reply,
                    inbox_id=event["id"],
                    delivery_mode=delivery_mode,
                    priority=priority,
                )
                self.db.add_memory_event(
                    source="agent",
                    role="assistant",
                    content=reply,
                    summary="Agent reply",
                    tags=["reply", delivery_mode],
                )

            self.db.complete_event(event["id"])
            self.vault.trigger_async_backup(f"chore: auto-sync after {event['event_type']}")
            return {
                "inbox_id": event["id"],
                "outbox_id": outbox_id,
                "delivery_mode": delivery_mode,
                "reply": reply,
                "actions": action_results,
            }
        except Exception as exc:
            err_msg = str(exc)
            self.db.complete_event(event["id"], error=err_msg)
            self.db.enqueue_outbox(
                content=f"⚠️ 本次 Run 执行失败：{err_msg}",
                inbox_id=event["id"],
                delivery_mode="immediate",
                priority="high",
            )
            return {"inbox_id": event["id"], "error": err_msg}

    def start_background(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    res = self.process_one()
                    if res is None:
                        self._stop_event.wait(self.cfg.runtime.poll_interval_seconds)
                except Exception:
                    self._stop_event.wait(self.cfg.runtime.poll_interval_seconds)

        self._thread = threading.Thread(target=_loop, name="always-on-worker", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
