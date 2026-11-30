from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class QoderCliConfig:
    executable: str = "qodercli"
    timeout_seconds: int = 120
    extra_args: list[str] = field(default_factory=list)


@dataclass
class OpenAICompatConfig:
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    model: str = "gpt-4o-mini"
    timeout_seconds: int = 90


@dataclass
class RuntimeConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    poll_interval_seconds: float = 2.0
    quiet_hours_start: int = 23
    quiet_hours_end: int = 8
    db_path: str = "data/persona_agent.db"
    soul_path: str = "soul/SOUL.md"
    profile_seed_path: str = "soul/PROFILE_SEED.md"
    vault_dir: str = ""
    auto_sync_vault: bool = False
    auth_token: str = ""


@dataclass
class AppConfig:
    provider: str = "mock"
    qodercli: QoderCliConfig = field(default_factory=QoderCliConfig)
    openai_compat: OpenAICompatConfig = field(default_factory=OpenAICompatConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    root_dir: Path = ROOT_DIR

    def _resolve(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (self.root_dir / p)

    @property
    def db_file(self) -> Path:
        return self._resolve(self.runtime.db_path)

    @property
    def soul_file(self) -> Path:
        return self._resolve(self.runtime.soul_path)

    @property
    def profile_seed_file(self) -> Path:
        return self._resolve(self.runtime.profile_seed_path)

    @property
    def vault_path(self) -> Path | None:
        raw = (self.runtime.vault_dir or "").strip()
        return self._resolve(raw) if raw else None


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    out = dict(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: Path | None = None, root_dir: Path = ROOT_DIR) -> AppConfig:
    example_path = root_dir / "config.example.json"
    user_path = config_path or (root_dir / "config.json")

    raw: dict[str, Any] = {}
    if example_path.exists():
        raw = json.loads(example_path.read_text(encoding="utf-8"))
    if user_path.exists():
        raw = _merge(raw, json.loads(user_path.read_text(encoding="utf-8")))

    provider = os.environ.get("PERSONA_AGENT_PROVIDER", raw.get("provider", "mock"))
    q_raw = raw.get("qodercli", {})
    o_raw = raw.get("openai_compat", {})
    r_raw = raw.get("runtime", {})

    return AppConfig(
        provider=provider,
        qodercli=QoderCliConfig(
            executable=os.environ.get("QODERCLI_BIN", q_raw.get("executable", "qodercli")),
            timeout_seconds=int(q_raw.get("timeout_seconds", 120)),
            extra_args=list(q_raw.get("extra_args", [])),
        ),
        openai_compat=OpenAICompatConfig(
            base_url=os.environ.get("OPENAI_BASE_URL", o_raw.get("base_url", "https://api.openai.com/v1")),
            api_key_env=o_raw.get("api_key_env", "OPENAI_API_KEY"),
            model=os.environ.get("OPENAI_MODEL", o_raw.get("model", "gpt-4o-mini")),
            timeout_seconds=int(o_raw.get("timeout_seconds", 90)),
        ),
        runtime=RuntimeConfig(
            host=r_raw.get("host", "127.0.0.1"),
            port=int(os.environ.get("PERSONA_AGENT_PORT", r_raw.get("port", 8787))),
            poll_interval_seconds=float(r_raw.get("poll_interval_seconds", 2.0)),
            quiet_hours_start=int(r_raw.get("quiet_hours_start", 23)),
            quiet_hours_end=int(r_raw.get("quiet_hours_end", 8)),
            db_path=r_raw.get("db_path", "data/persona_agent.db"),
            soul_path=r_raw.get("soul_path", "soul/SOUL.md"),
            profile_seed_path=r_raw.get("profile_seed_path", "soul/PROFILE_SEED.md"),
            vault_dir=os.environ.get("PERSONA_VAULT_DIR", r_raw.get("vault_dir", "")),
            auto_sync_vault=bool(r_raw.get("auto_sync_vault", False)),
            auth_token=os.environ.get("PERSONA_AGENT_AUTH_TOKEN", r_raw.get("auth_token", "")),
        ),
        root_dir=root_dir,
    )
