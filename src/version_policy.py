"""At retrieval, keep only active + latest policy version per POLICY_ID."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

from config import CHUNKS_PATH, VERSION_MANIFEST_PATH
from document_metadata import compare_versions


def retrieval_latest_only() -> bool:
    return os.getenv("RETRIEVAL_LATEST_VERSION_ONLY", "true").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def include_superseded() -> bool:
    return os.getenv("ALLOW_SUPERSEDED_POLICIES", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def clear_version_cache() -> None:
    _latest_per_policy.cache_clear()


@lru_cache(maxsize=1)
def _latest_per_policy() -> dict[str, str]:
    """Latest policy_version per policy_id from chunks or manifest file."""
    if VERSION_MANIFEST_PATH.is_file():
        data = json.loads(VERSION_MANIFEST_PATH.read_text(encoding="utf-8"))
        latest = data.get("latest_by_policy_id") or {}
        return {str(k): str(v) for k, v in latest.items()}
    if not CHUNKS_PATH.is_file():
        return {}
    latest: dict[str, str] = {}
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            if (meta.get("status") or "active").lower() == "superseded":
                continue
            pid = str(meta.get("policy_id") or meta.get("source") or "")
            pv = str(meta.get("policy_version") or "1.0")
            if not pid:
                continue
            if pid not in latest or compare_versions(pv, latest[pid]) > 0:
                latest[pid] = pv
    return latest


def build_version_manifest(chunks_metadata: list[dict[str, Any]]) -> dict[str, Any]:
    latest: dict[str, str] = {}
    policies: list[dict[str, Any]] = []
    for meta in chunks_metadata:
        pid = str(meta.get("policy_id") or meta.get("source") or "")
        pv = str(meta.get("policy_version") or "1.0")
        if not pid:
            continue
        policies.append(
            {
                "policy_id": pid,
                "policy_version": pv,
                "status": meta.get("status", "active"),
                "source": meta.get("source"),
                "content_hash": meta.get("content_hash"),
                "indexed_at": meta.get("indexed_at"),
            }
        )
        if (meta.get("status") or "active").lower() == "superseded":
            continue
        if pid not in latest or compare_versions(pv, latest[pid]) > 0:
            latest[pid] = pv
    return {
        "indexed_at": meta_indexed_at(chunks_metadata),
        "latest_by_policy_id": latest,
        "policies": policies,
    }


def meta_indexed_at(chunks_metadata: list[dict[str, Any]]) -> str:
    for meta in chunks_metadata:
        if meta.get("indexed_at"):
            return str(meta["indexed_at"])
    return ""


def payload_version_allowed(meta: dict[str, Any]) -> bool:
    if include_superseded() and not retrieval_latest_only():
        return True
    status = (meta.get("status") or "active").lower()
    if status == "superseded" and not include_superseded():
        return False
    if not retrieval_latest_only():
        return True
    pid = str(meta.get("policy_id") or meta.get("source") or "")
    pv = str(meta.get("policy_version") or "1.0")
    if not pid:
        return True
    latest_map = _latest_per_policy()
    if pid not in latest_map:
        return True
    return pv == latest_map[pid]