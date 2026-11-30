from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .db import AgentDB


VALID_CATEGORIES = ("habit", "knowledge", "honor", "goal")


def _tokenize(text: str) -> set[str]:
    """Lightweight bilingual tokenizer (English words + Chinese bigrams/unigrams)."""
    text = text.lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", text))
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    for seg in cjk:
        for ch in seg:
            words.add(ch)
        for i in range(len(seg) - 1):
            words.add(seg[i : i + 2])
    return words


class PersonaMemoryEngine:
    """PGMem-inspired Persona-Memory Graph helper."""

    def __init__(self, db: AgentDB, soul_file: Path, profile_seed_file: Path) -> None:
        self.db = db
        self.soul_file = soul_file
        self.profile_seed_file = profile_seed_file

    def read_soul(self) -> str:
        if self.soul_file.exists():
            return self.soul_file.read_text(encoding="utf-8")
        return "你是用户的私人首席军师，注重个人效率、长期主义与克制沟通。"

    def ingest_profile_seed(self) -> dict[str, Any]:
        """Parse soul/PROFILE_SEED.md into provenance-linked persona traits."""
        if not self.profile_seed_file.exists():
            return {"imported": 0, "reason": "PROFILE_SEED.md not found"}

        raw = self.profile_seed_file.read_text(encoding="utf-8")
        event_id = self.db.add_memory_event(
            source="profile_seed",
            role="system",
            content=raw,
            summary="Imported PROFILE_SEED.md",
            tags=["seed", "profile"],
        )

        current_cat: str | None = None
        imported = 0
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                lower = stripped.lower()
                current_cat = None
                for cat in VALID_CATEGORIES:
                    if cat in lower:
                        current_cat = cat
                        break
            elif stripped.startswith("- ") and current_cat:
                body = stripped[2:].strip()
                if not body or body.startswith("（在这里补充"):
                    continue
                horizon = "long_term"
                m = re.match(r"^\[(long_term|short_term)\]\s*(.+)$", body)
                if m:
                    horizon, body = m.group(1), m.group(2).strip()
                title = body[:24] + ("…" if len(body) > 24 else "")
                self.db.upsert_trait(
                    category=current_cat,
                    title=title,
                    content=body,
                    horizon=horizon,
                    confidence=0.95,
                    evidence_event_id=event_id,
                    relation_note="seeded from PROFILE_SEED.md",
                    actor="seed_ingest",
                )
                imported += 1

        return {"imported": imported, "event_id": event_id}

    def retrieve_context(self, query: str, max_events: int = 8) -> dict[str, Any]:
        """Build a compact, persona-aligned context slice for a single Agent Run."""
        active_traits = self.db.list_traits(include_inactive=False)
        grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in VALID_CATEGORIES}
        for t in active_traits:
            cat = t["category"] if t["category"] in grouped else "knowledge"
            grouped[cat].append(
                {
                    "id": t["id"],
                    "title": t["title"],
                    "content": t["content"],
                    "horizon": t["horizon"],
                    "confidence": round(float(t["confidence"]), 2),
                    "version": t["version"],
                }
            )

        # Hybrid recency + lexical relevance scoring for episodic memory
        q_tokens = _tokenize(query)
        events = self.db.list_memory_events(limit=60)
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, ev in enumerate(events):
            ev_tokens = _tokenize(f"{ev.get('content', '')} {ev.get('summary') or ''}")
            overlap = len(q_tokens & ev_tokens) / max(1, len(q_tokens))
            recency_bonus = max(0.0, 1.0 - idx * 0.03) * 0.35
            score = overlap + recency_bonus
            scored.append((score, ev))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_events = [
            {
                "id": ev["id"],
                "role": ev["role"],
                "source": ev["source"],
                "content": ev["content"][:400],
                "created_at": ev["created_at"],
            }
            for _, ev in scored[:max_events]
        ]

        open_tasks = self.db.list_tasks(status="open")[:15]
        return {
            "soul": self.read_soul(),
            "persona_traits": grouped,
            "recent_relevant_memories": top_events,
            "open_tasks": open_tasks,
        }
