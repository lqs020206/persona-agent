from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import load_config
from app.runtime import AlwaysOnRuntime
from app.server import start_server


def cmd_serve(runtime: AlwaysOnRuntime) -> None:
    runtime.start_background()
    server = start_server(runtime)
    host = runtime.cfg.runtime.host
    port = runtime.cfg.runtime.port
    print(f"[Persona Agent] Provider : {runtime.provider.name}")
    print(f"[Persona Agent] Database : {runtime.cfg.db_file}")
    print(f"[Persona Agent] Local UI : http://{host}:{port}")
    print("[Persona Agent] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Persona Agent] Shutting down...")
    finally:
        server.shutdown()
        runtime.stop_background()


def cmd_ingest(runtime: AlwaysOnRuntime) -> None:
    res = runtime.memory.ingest_profile_seed()
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_chat(runtime: AlwaysOnRuntime, text: str) -> None:
    runtime.db.enqueue_event(source="cli", event_type="user_message", payload={"text": text})
    res = runtime.process_one()
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_status(runtime: AlwaysOnRuntime) -> None:
    print(json.dumps({"provider": runtime.provider.name, "vault_enabled": runtime.vault.enabled, "stats": runtime.db.get_stats()}, ensure_ascii=False, indent=2))


def cmd_backup(runtime: AlwaysOnRuntime, message: str) -> None:
    res = runtime.vault.backup_to_github(reason=message)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_restore(runtime: AlwaysOnRuntime, no_pull: bool) -> None:
    res = runtime.vault.restore_from_vault(git_pull=not no_pull)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Always-On Persona Agent (个人常驻军师)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.json")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="Start Always-On background worker + local Web UI (default)")
    sub.add_parser("ingest", help="Import PROFILE_SEED.md into PGMem persona traits")
    sub.add_parser("status", help="Show current runtime stats")

    p_backup = sub.add_parser("backup", help="Export full SQLite snapshot and push to private GitHub vault")
    p_backup.add_argument("-m", "--message", default="chore: backup persona snapshot", help="Git commit message")

    p_restore = sub.add_parser("restore", help="Pull and restore full history from private GitHub vault")
    p_restore.add_argument("--no-pull", action="store_true", help="Restore from local vault snapshot without git pull")

    p_chat = sub.add_parser("chat", help="Send a one-shot message through Inbox -> Worker -> Outbox")
    p_chat.add_argument("text", help="Message text")

    args = parser.parse_args()
    cfg = load_config(config_path=args.config)
    runtime = AlwaysOnRuntime(cfg)

    cmd = args.command or "serve"
    if cmd == "serve":
        cmd_serve(runtime)
    elif cmd == "ingest":
        cmd_ingest(runtime)
    elif cmd == "chat":
        cmd_chat(runtime, args.text)
    elif cmd == "status":
        cmd_status(runtime)
    elif cmd == "backup":
        cmd_backup(runtime, args.message)
    elif cmd == "restore":
        cmd_restore(runtime, args.no_pull)
    return 0


if __name__ == "__main__":
    sys.exit(main())
