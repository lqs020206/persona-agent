from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import AppConfig


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from raw model text or fenced blocks."""
    cleaned = text.strip()
    if not cleaned:
        return None

    # Direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced ```json ... ```
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL):
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return structured action JSON dict."""


class QoderCliProvider(BaseProvider):
    """Calls locally authenticated `qodercli` in headless mode to reuse Qoder membership quota."""

    name = "qodercli"

    def __init__(self, executable: str = "qodercli", timeout_seconds: int = 120, extra_args: list[str] | None = None):
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self.extra_args = extra_args or []

    def _resolve_bin(self) -> str:
        found = shutil.which(self.executable) or shutil.which(f"{self.executable}.cmd")
        if not found:
            raise RuntimeError(
                f"未找到 `{self.executable}` 命令。请先安装并登录 Qoder CLI：\n"
                "  1) npm.cmd install -g @qoder-ai/qodercli\n"
                "  2) qodercli login\n"
                "完成后在 config.json 中设置 \"provider\": \"qodercli\" 即可复用 Qoder 会员额度。"
            )
        return found

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        bin_path = self._resolve_bin()
        combined_prompt = (
            f"{system_prompt}\n\n"
            f"---\n"
            f"{user_prompt}\n\n"
            f"请严格只输出一个合法 JSON 对象，不要调用任何外部工具，也不要输出多余解释。"
        )
        cmd = [
            bin_path,
            "--print",
            "--no-session-persistence",
            "--output-format",
            "json",
            *self.extra_args,
        ]
        proc = subprocess.run(
            cmd,
            input=combined_prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"qodercli 调用失败 (exit {proc.returncode}): {err[:500]}")

        raw_out = (proc.stdout or "").strip()
        # Qoder CLI --output-format json may wrap the text under result / content / message / text
        outer = extract_json_object(raw_out)
        if outer:
            if "reply" in outer or "actions" in outer or "delivery_mode" in outer:
                return outer
            for key in ("result", "content", "message", "text", "output"):
                val = outer.get(key)
                if isinstance(val, str):
                    inner = extract_json_object(val)
                    if inner:
                        return inner
                    return {"delivery_mode": "immediate", "reply": val, "actions": []}

        return {"delivery_mode": "immediate", "reply": raw_out or "（Qoder CLI 返回为空）", "actions": []}


class OpenAICompatProvider(BaseProvider):
    """Zero-dependency OpenAI-compatible HTTP provider (OpenAI / DeepSeek / DashScope / Ollama)."""

    name = "openai_compat"

    def __init__(self, base_url: str, api_key_env: str, model: str, timeout_seconds: int = 90):
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise RuntimeError(f"环境变量 {self.api_key_env} 未设置，无法调用 {self.base_url}")

        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"OpenAI 兼容接口报错 HTTP {e.code}: {detail}") from e

        content = data["choices"][0]["message"]["content"]
        parsed = extract_json_object(content)
        if parsed:
            return parsed
        return {"delivery_mode": "immediate", "reply": content, "actions": []}


class MockProvider(BaseProvider):
    """Offline heuristic strategist so the full Always-On loop works out of the box."""

    name = "mock"

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        # Extract the actual user/event payload from user_prompt
        event_text = user_prompt
        m = re.search(r"### 当前触发事件\s*\n(.*?)\n### ", user_prompt, flags=re.DOTALL)
        if m:
            event_text = m.group(1).strip()

        actions: list[dict[str, Any]] = []
        notes: list[str] = []

        # 1. High-risk L3 deferred approval detection
        if any(k in event_text for k in ("发邮件", "删除文件", "对外发送", "send email")):
            actions.append(
                {
                    "type": "request_approval",
                    "action_name": "external_high_risk_action",
                    "action_args": {"instruction": event_text[:200]},
                    "reason": "涉及外部发送或不可逆操作（L3），按安全红线挂起等待你的批准。",
                }
            )
            return {
                "delivery_mode": "immediate",
                "priority": "high",
                "reply": "已识别到 L3 高风险外部操作请求，我已将其挂起至「待审批」队列。请在本地面板点击批准后我再继续执行。",
                "actions": actions,
            }

        # 2. Habit / Knowledge / Honor / Goal capture
        category_hints = [
            ("honor", ("荣誉", "获奖", "奖项", "拿到", "里程碑", "成就", "专利", "论文录用")),
            ("habit", ("习惯", "作息", "早起", "熬夜", "精力", "运动", "健身", "偏好")),
            ("knowledge", ("学到", "方法论", "原则", "复盘", "知识", "读书", "笔记")),
            ("goal", ("目标", "今年想", "计划达成", "愿景", "冲刺")),
        ]
        for cat, kws in category_hints:
            if any(k in event_text for k in kws):
                clean_line = re.sub(r"\s+", " ", event_text)[:140]
                actions.append(
                    {
                        "type": "upsert_trait",
                        "category": cat,
                        "horizon": "long_term",
                        "title": clean_line[:22],
                        "content": clean_line,
                        "relation_note": "从日常对话自动沉淀",
                    }
                )
                notes.append(f"已将这条信息沉淀到你的个人数字化档案（`{cat}`）。")
                break

        # 3. Task creation
        if any(k in event_text for k in ("待办", "任务", "明天要", "记得做", "todo")):
            title = re.sub(r"\s+", " ", event_text)[:48]
            actions.append(
                {
                    "type": "add_task",
                    "title": title,
                    "details": event_text[:200],
                    "priority": "high" if any(k in event_text for k in ("紧急", "重要", "今天")) else "medium",
                }
            )
            notes.append("已登记到跨天任务账本（Task Ledger）。")

        # 4. Self-wakeup timer
        if any(k in event_text for k in ("提醒我", "分钟后", "小时后", "定时")):
            due = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(timespec="seconds")
            actions.append(
                {
                    "type": "schedule_timer",
                    "due_at": due,
                    "reason": f"跟进提醒：{event_text[:60]}",
                }
            )
            notes.append("已设定自唤醒定时器（Timer），到期后会自动回流 Inbox 提醒你。")

        if "timer_wakeup" in event_text:
            return {
                "delivery_mode": "immediate",
                "priority": "normal",
                "reply": f"⏰ 自唤醒提醒触发：{event_text[:180]}\n\n建议：立即确认当前进度，完成后可在任务账本打勾。",
                "actions": actions,
            }

        if "approval_decision" in event_text:
            return {
                "delivery_mode": "immediate",
                "priority": "normal",
                "reply": f"收到你的审批回执，已恢复对应上下文并记录审计日志。",
                "actions": [],
            }

        extra = ("\n" + "\n".join(f"- {n}" for n in notes)) if notes else ""
        reply = (
            f"【军师在线 · Mock 演示模式】已收到你的消息。\n"
            f"当前系统正以零依赖本地模式运行（Inbox → Memory → Outbox 全链路已打通）。{extra}\n\n"
            f"💡 接入真实大脑：安装并登录 `qodercli` 后，在 `config.json` 将 `provider` 改为 `\"qodercli\"` 即可直接调用你的 Qoder 会员算力。"
        )
        return {"delivery_mode": "immediate", "priority": "normal", "reply": reply, "actions": actions}


def build_provider(cfg: AppConfig) -> BaseProvider:
    p = cfg.provider.lower().strip()
    if p == "qodercli":
        return QoderCliProvider(
            executable=cfg.qodercli.executable,
            timeout_seconds=cfg.qodercli.timeout_seconds,
            extra_args=cfg.qodercli.extra_args,
        )
    if p == "openai_compat":
        return OpenAICompatProvider(
            base_url=cfg.openai_compat.base_url,
            api_key_env=cfg.openai_compat.api_key_env,
            model=cfg.openai_compat.model,
            timeout_seconds=cfg.openai_compat.timeout_seconds,
        )
    return MockProvider()
