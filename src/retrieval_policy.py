"""Role-based access and sensitive-query policy (apply before rank fusion / rerank)."""

from __future__ import annotations

import os
import re
from typing import Any

from config import SENSITIVE_SOURCE_SLUGS

REFUSAL_SENSITIVE = (
    "I can't share individual executive compensation. "
    "Please refer to public HR policies or contact People Ops."
)

REFUSAL_ROLE = "Your role does not have access to the documents needed to answer that question."

_SENSITIVE_QUERY = re.compile(
    r"\b(salary|salaries|compensation|ctc|pay|bonus|equity|rsu|executive\s+pay)\b",
    re.IGNORECASE,
)

_COMPENSATION_ROLES = re.compile(
    r"\b(cto|ceo|cfo|chief\s+\w+\s+officer|executive)\b",
    re.IGNORECASE,
)

_VALID_ROLES = frozenset({"employee", "hr_leadership", "admin"})


def allow_sensitive_retrieval() -> bool:
    """Lab-only: skip role filter when explicitly enabled (not a production pattern)."""
    return os.getenv("ALLOW_SENSITIVE_RETRIEVAL", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def resolve_user_role(role: str | None = None) -> str:
    raw = (role or os.getenv("USER_ROLE", "employee")).strip().lower()
    if raw not in _VALID_ROLES:
        raise ValueError(f"Unknown role {raw!r}; use employee | hr_leadership | admin")
    if raw == "admin":
        return "hr_leadership"
    return raw


def roles_from_meta(meta: dict[str, Any]) -> list[str]:
    r = meta.get("roles")
    if isinstance(r, list):
        return [str(x).strip().lower() for x in r if str(x).strip()]
    if isinstance(r, str) and r.strip():
        return [p.strip().lower() for p in r.split(",") if p.strip()]
    source = (meta.get("source") or "").strip()
    if meta.get("sensitivity") == "restricted" or source in SENSITIVE_SOURCE_SLUGS:
        return ["hr_leadership"]
    return ["employee", "hr_leadership"]


def hit_accessible(hit: dict[str, Any], user_role: str) -> bool:
    if allow_sensitive_retrieval():
        return True
    role = resolve_user_role(user_role)
    meta = hit.get("metadata") or {}
    if not meta and hit.get("source"):
        meta = {"source": hit.get("source")}
    allowed = roles_from_meta(meta)
    return role in allowed


def filter_hits_by_role(hits: list[dict[str, Any]], user_role: str) -> list[dict[str, Any]]:
    return [h for h in hits if hit_accessible(h, user_role)]


def payload_accessible(payload: dict[str, Any], user_role: str) -> bool:
    meta = payload.get("metadata") or {}
    fake_hit = {"metadata": meta, "source": meta.get("source")}
    return hit_accessible(fake_hit, user_role)


def is_sensitive_compensation_query(query: str) -> bool:
    q = query.strip()
    if not q:
        return False
    if _SENSITIVE_QUERY.search(q) and _COMPENSATION_ROLES.search(q):
        return True
    if _SENSITIVE_QUERY.search(q) and "salary" in q.lower():
        return True
    return bool(re.search(r"\bwhat\s+is\s+the\s+(cto|ceo|cfo)\b", q, re.IGNORECASE))


def sensitive_query_blocked(query: str, user_role: str, hits_after_filter: list[dict[str, Any]]) -> bool:
    if not is_sensitive_compensation_query(query):
        return False
    if allow_sensitive_retrieval():
        return False
    role = resolve_user_role(user_role)
    if role == "hr_leadership":
        return len(hits_after_filter) == 0
    return True


def parse_document_audience(text: str, slug: str) -> list[str]:
    m = re.search(r"^AUDIENCE:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    if m:
        parts = [p.strip().lower().replace(" ", "_") for p in m.group(1).split("|")]
        return [p for p in parts if p in _VALID_ROLES or p == "hr_leadership"]
    if "SENSITIVITY: RESTRICTED" in text or slug in SENSITIVE_SOURCE_SLUGS:
        return ["hr_leadership"]
    return ["employee", "hr_leadership"]
