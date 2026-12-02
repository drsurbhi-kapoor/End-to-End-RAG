"""Parse version headers and build chunk metadata for ingest."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any


def _header_value(text: str, name: str) -> str | None:
    m = re.search(rf"^{name}:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip()


def parse_policy_headers(text: str, slug: str) -> dict[str, str]:
    policy_id = _header_value(text, "POLICY_ID") or slug
    policy_version = _header_value(text, "POLICY_VERSION") or "1.0"
    effective_date = _header_value(text, "EFFECTIVE_DATE") or ""
    status = (_header_value(text, "STATUS") or "active").strip().lower()
    return {
        "policy_id": policy_id,
        "policy_version": policy_version,
        "effective_date": effective_date,
        "status": status,
    }


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def indexed_at_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def version_key(version: str) -> tuple[int, ...]:
    """Compare policy versions like 2026.1 or 1.0."""
    parts = re.split(r"[.\-_]", version.strip())
    out: list[int] = []
    for p in parts:
        if not p:
            continue
        digits = re.sub(r"\D", "", p) or "0"
        out.append(int(digits))
    return tuple(out) if out else (0,)


def compare_versions(a: str, b: str) -> int:
    ka, kb = version_key(a), version_key(b)
    if ka == kb:
        return 0
    return 1 if ka > kb else -1