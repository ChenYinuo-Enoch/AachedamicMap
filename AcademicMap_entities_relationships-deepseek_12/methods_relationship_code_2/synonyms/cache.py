from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ALGORITHM_VERSION = "pairwise-synonym-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def decision_key(
    *,
    model: str,
    entity_type: str,
    term_a: str,
    term_b: str,
    prompt_hash: str,
    rules_hash: str,
) -> tuple[str, str, str]:
    left, right = sorted((str(term_a).strip(), str(term_b).strip()))
    material = "\0".join(
        (
            ALGORITHM_VERSION,
            str(model).strip(),
            str(entity_type).strip(),
            left,
            right,
            prompt_hash,
            rules_hash,
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest(), left, right


class SynonymDecisionCache:
    def __init__(self, path: str | Path | None, mode: str = "use") -> None:
        if mode not in {"use", "refresh", "off"}:
            raise ValueError(f"Unsupported synonym cache mode: {mode}")
        self.mode = mode
        self.path = Path(path).expanduser().resolve() if path else None
        self.connection: sqlite3.Connection | None = None
        if self.mode != "off":
            if self.path is None:
                raise ValueError("A synonym cache path is required unless cache mode is off")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, timeout=30)
            self.connection.row_factory = sqlite3.Row
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_decisions (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    term_a TEXT NOT NULL,
                    term_b TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    rules_hash TEXT NOT NULL,
                    label TEXT NOT NULL CHECK(label IN ('SAME', 'DIFFERENT')),
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self.connection.commit()

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def get_many(self, keys: Iterable[str]) -> dict[str, str]:
        key_list = list(dict.fromkeys(keys))
        if self.mode != "use" or self.connection is None or not key_list:
            return {}
        found: dict[str, str] = {}
        now = utc_now()
        for offset in range(0, len(key_list), 500):
            chunk = key_list[offset : offset + 500]
            marks = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT cache_key, label FROM pair_decisions WHERE cache_key IN ({marks})",
                chunk,
            ).fetchall()
            for row in rows:
                found[str(row["cache_key"])] = str(row["label"])
            if rows:
                self.connection.executemany(
                    "UPDATE pair_decisions SET last_used_at = ?, hit_count = hit_count + 1 WHERE cache_key = ?",
                    [(now, str(row["cache_key"])) for row in rows],
                )
        self.connection.commit()
        return found

    def put(
        self,
        *,
        cache_key: str,
        model: str,
        entity_type: str,
        term_a: str,
        term_b: str,
        prompt_hash: str,
        rules_hash: str,
        label: str,
    ) -> None:
        if self.mode == "off" or self.connection is None:
            return
        if label not in {"SAME", "DIFFERENT"}:
            raise ValueError(f"Invalid cached synonym label: {label}")
        now = utc_now()
        self.connection.execute(
            """
            INSERT INTO pair_decisions (
                cache_key, model, entity_type, term_a, term_b,
                prompt_hash, rules_hash, label, created_at, last_used_at, hit_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(cache_key) DO UPDATE SET
                label = excluded.label,
                last_used_at = excluded.last_used_at
            """,
            (
                cache_key,
                model,
                entity_type,
                term_a,
                term_b,
                prompt_hash,
                rules_hash,
                label,
                now,
                now,
            ),
        )
        self.connection.commit()
