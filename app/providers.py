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


MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "qoder": {
        "label": "Qoder (团队算力)",
        "models": [
            "Auto",
            "Fast",
            "Qwen4-Max",
            "DeepSeek-V4-Pro",
            "GLM-5.4",
            "Kimi-K3.1-Pro",
            "Qwen3.8-Max",
            "DeepSeek-Flash",
        ],
    },
    "gemini": {
        "label": "Gemini",
        "models": [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
        ],
    },
    "gpt": {
        "label": "GPT / Codex",
        "models": [
            "gpt-5.2",
            "gpt-5-mini",
            "gpt-4o",
            "o3-mini",
        ],
    },
}


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from raw model text or fenced blocks."""
    cleaned = text.strip()
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL):
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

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
    model_name: str = "default"

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return structured action JSON dict."""


class QoderCliProvider(BaseProvider):
    """Calls locally authenticated `qodercli` / `qoderclicn` in headless mode."""

    name = "qoder"

    def __init__(
        self,
        executable: str = "qodercli",
        model: str = "Auto",
        timeout_seconds: int = 120,
        extra_args: list[str] | None = None,
    ):
        self.executable = executable
        self.model_name = model or "Auto"
        self.timeout_seconds = timeout_seconds
        self.extra_args = extra_args or []

    def _resolve_bin(self) -> str:
        found = shutil.which(self.executable) or shutil.which(f"{self.executable}.cmd")
        if not found:
            raise RuntimeError(
                f"未找到 `{self.executable}` 命令。请先安装并登录 Qoder CLI（国内版用 `@qodercn-ai/qoderclicn`）。"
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
        ]
        if self.model_name and self.model_name.lower() != "auto":
            cmd.extend(["-m", self.model_name])
        cmd.extend(self.extra_args)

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
            raise RuntimeError(f"Qoder CLI 调用失败 (exit {proc.returncode}): {err[:500]}")

        raw_out = (proc.stdout or "").strip()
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


class GeminiProvider(BaseProvider):
    """Supports Google Gemini via GEMINI_API_KEY REST API or local `gemini` CLI."""

    name = "gemini"

    def __init__(
        self,
        executable: str = "gemini",
        model: str = "gemini-2.5-pro",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_seconds: int = 120,
    ):
        self.executable = executable
        self.model_name = model or "gemini-2.5-pro"
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

    def _call_rest(self, api_key: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={api_key}"
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt + "\n\n请严格只输出一个合法 JSON 对象。"}]}],
            "generationConfig": {"temperature": 0.3},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Gemini API 报错 HTTP {e.code}: {detail}") from e

        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        parsed = extract_json_object(text)
        return parsed if parsed else {"delivery_mode": "immediate", "reply": text, "actions": []}

    def _call_cli(self, bin_path: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        combined = f"{system_prompt}\n\n---\n{user_prompt}\n\n请严格只输出一个合法 JSON 对象，不要包含额外解释。"
        cmd = [bin_path, "-m", self.model_name, "-o", "json"]
        proc = subprocess.run(
            cmd,
            input=combined,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Gemini CLI 调用失败 (exit {proc.returncode})，请确认已登录 `gemini` 或配置环境变量 `{self.api_key_env}`：{err[:350]}"
            )
        raw = (proc.stdout or "").strip()
        outer = extract_json_object(raw)
        if outer:
            if "reply" in outer or "actions" in outer:
                return outer
            for k in ("response", "result", "text", "content"):
                if isinstance(outer.get(k), str):
                    inner = extract_json_object(outer[k])
                    return inner if inner else {"delivery_mode": "immediate", "reply": outer[k], "actions": []}
        return {"delivery_mode": "immediate", "reply": raw or "（Gemini 返回为空）", "actions": []}

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key:
            return self._call_rest(api_key, system_prompt, user_prompt)
        bin_path = shutil.which(self.executable) or shutil.which(f"{self.executable}.cmd")
        if bin_path:
            return self._call_cli(bin_path, system_prompt, user_prompt)
        raise RuntimeError(f"Gemini 未配置：请设置 `{self.api_key_env}` 环境变量，或在服务器安装并登录 `gemini` CLI。")


class GptProvider(BaseProvider):
    """Supports GPT via OpenAI-compatible HTTP API or local `codex exec` CLI."""

    name = "gpt"

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        model: str = "gpt-5.2",
        codex_executable: str = "codex",
        timeout_seconds: int = 90,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model_name = model or "gpt-5.2"
        self.codex_executable = codex_executable
        self.timeout_seconds = timeout_seconds

    def _call_http(self, api_key: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model_name,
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
            raise RuntimeError(f"GPT / OpenAI 接口报错 HTTP {e.code}: {detail}") from e

        content = data["choices"][0]["message"]["content"]
        parsed = extract_json_object(content)
        return parsed if parsed else {"delivery_mode": "immediate", "reply": content, "actions": []}

    def _call_codex(self, bin_path: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        combined = f"{system_prompt}\n\n---\n{user_prompt}\n\n请严格只输出一个合法 JSON 对象，不要包含额外解释。"
        cmd = [bin_path, "exec", "-m", self.model_name, "-"]
        proc = subprocess.run(
            cmd,
            input=combined,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Codex CLI 调用失败 (exit {proc.returncode}): {err[:350]}")
        raw = (proc.stdout or "").strip()
        parsed = extract_json_object(raw)
        return parsed if parsed else {"delivery_mode": "immediate", "reply": raw, "actions": []}

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key or "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return self._call_http(api_key, system_prompt, user_prompt)
        codex_bin = shutil.which(self.codex_executable) or shutil.which(f"{self.codex_executable}.cmd")
        if codex_bin:
            return self._call_codex(codex_bin, system_prompt, user_prompt)
        raise RuntimeError(
            f"GPT 未配置：请在运行环境中设置 `{self.api_key_env}`，或在服务器安装并登录 `codex` CLI。"
        )


# Backwards-compatible alias
OpenAICompatProvider = GptProvider


class MockProvider(BaseProvider):
    """Offline heuristic strategist so the full Always-On loop works out of the box."""

    name = "mock"
    model_name = "mock"

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        event_text = user_prompt
        m = re.search(r"### 当前触发事件\s*\n(.*?)\n### ", user_prompt, flags=re.DOTALL)
        if m:
            event_text = m.group(1).strip()

        actions: list[dict[str, Any]] = []
        notes: list[str] = []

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
                "reply": "已识别到 L3 高风险外部操作请求，已挂起至「审批中心」，请批准后再继续。",
                "actions": actions,
            }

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
                notes.append(f"已沉淀到个人数字化档案（`{cat}`）。")
                break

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
            notes.append("已登记到任务账本。")

        if any(k in event_text for k in ("提醒我", "分钟后", "小时后", "定时")):
            due = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(timespec="seconds")
            actions.append(
                {
                    "type": "schedule_timer",
                    "due_at": due,
                    "reason": f"跟进提醒：{event_text[:60]}",
                }
            )
            notes.append("已设定自唤醒定时器。")

        if "timer_wakeup" in event_text:
            return {
                "delivery_mode": "immediate",
                "priority": "normal",
                "reply": f"⏰ 自唤醒提醒触发：{event_text[:180]}",
                "actions": actions,
            }

        if "approval_decision" in event_text:
            return {
                "delivery_mode": "immediate",
                "priority": "normal",
                "reply": "收到你的审批回执，已恢复对应上下文并记录审计日志。",
                "actions": [],
            }

        extra = ("\n" + "\n".join(f"- {n}" for n in notes)) if notes else ""
        reply = f"【Mock 演示模式】已收到消息。{extra}"
        return {"delivery_mode": "immediate", "priority": "normal", "reply": reply, "actions": actions}


def build_provider(cfg: AppConfig) -> BaseProvider:
    p = cfg.normalized_provider
    if p == "qoder":
        return QoderCliProvider(
            executable=cfg.qodercli.executable,
            model=cfg.qodercli.model,
            timeout_seconds=cfg.qodercli.timeout_seconds,
            extra_args=cfg.qodercli.extra_args,
        )
    if p == "gemini":
        return GeminiProvider(
            executable=cfg.gemini.executable,
            model=cfg.gemini.model,
            api_key_env=cfg.gemini.api_key_env,
            timeout_seconds=cfg.gemini.timeout_seconds,
        )
    if p == "gpt":
        return GptProvider(
            base_url=cfg.openai_compat.base_url,
            api_key_env=cfg.openai_compat.api_key_env,
            model=cfg.openai_compat.model,
            codex_executable=cfg.openai_compat.codex_executable,
            timeout_seconds=cfg.openai_compat.timeout_seconds,
        )
    return MockProvider()
