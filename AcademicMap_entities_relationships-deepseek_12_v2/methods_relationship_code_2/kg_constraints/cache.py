from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VALID_DECISIONS = {
    "SAME",
    "BROADER",
    "NARROWER",
    "RELATED",
    "DIFFERENT",
    "AMBIGUOUS",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _SQLiteCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA busy_timeout=30000")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class EmbeddingCache(_SQLiteCache):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                profile_sha256 TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def key(model: str, profile_sha256: str) -> str:
        return hashlib.sha256(f"{model}\0{profile_sha256}".encode("utf-8")).hexdigest()

    def get(self, model: str, profile_sha256: str) -> list[float] | None:
        key = self.key(model, profile_sha256)
        row = self.connection.execute(
            "SELECT vector_json FROM embeddings WHERE cache_key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        now = utc_now()
        self.connection.execute(
            "UPDATE embeddings SET last_hit_at = ?, hit_count = hit_count + 1 WHERE cache_key = ?",
            (now, key),
        )
        self.connection.commit()
        vector = json.loads(row[0])
        return [float(value) for value in vector]

    def put(self, model: str, profile_sha256: str, vector: list[float]) -> None:
        values = [float(value) for value in vector]
        key = self.key(model, profile_sha256)
        now = utc_now()
        self.connection.execute(
            """
            INSERT INTO embeddings (
                cache_key, model, profile_sha256, vector_json, dimension,
                created_at, last_hit_at, hit_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(cache_key) DO UPDATE SET
                vector_json = excluded.vector_json,
                dimension = excluded.dimension,
                last_hit_at = excluded.last_hit_at
            """,
            (
                key,
                model,
                profile_sha256,
                json.dumps(values, separators=(",", ":")),
                len(values),
                now,
                now,
            ),
        )
        self.connection.commit()


class DecisionCache(_SQLiteCache):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                left_name TEXT NOT NULL,
                right_name TEXT NOT NULL,
                decision TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def key(
        *,
        model: str,
        entity_type: str,
        left_name: str,
        right_name: str,
        left_context_sha256: str,
        right_context_sha256: str,
        schema_version: str,
        prompt_sha256: str,
        algorithm_version: str,
    ) -> str:
        names = sorted(
            [
                (str(left_name), str(left_context_sha256)),
                (str(right_name), str(right_context_sha256)),
            ],
            key=lambda item: (item[0].casefold(), item[1]),
        )
        payload: dict[str, Any] = {
            "model": model,
            "entity_type": entity_type,
            "entities": names,
            "schema_version": schema_version,
            "prompt_sha256": prompt_sha256,
            "algorithm_version": algorithm_version,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def get(self, key: str) -> str | None:
        row = self.connection.execute(
            "SELECT decision FROM decisions WHERE cache_key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        decision = str(row[0]).upper()
        if decision not in VALID_DECISIONS:
            return None
        now = utc_now()
        self.connection.execute(
            "UPDATE decisions SET last_hit_at = ?, hit_count = hit_count + 1 WHERE cache_key = ?",
            (now, key),
        )
        self.connection.commit()
        return decision

    def put(
        self,
        key: str,
        *,
        model: str,
        entity_type: str,
        left_name: str,
        right_name: str,
        decision: str,
    ) -> None:
        label = str(decision).upper()
        if label not in VALID_DECISIONS:
            raise ValueError(f"Invalid EDC decision: {decision!r}")
        now = utc_now()
        self.connection.execute(
            """
            INSERT INTO decisions (
                cache_key, model, entity_type, left_name, right_name,
                decision, created_at, last_hit_at, hit_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(cache_key) DO UPDATE SET
                decision = excluded.decision,
                last_hit_at = excluded.last_hit_at
            """,
            (key, model, entity_type, left_name, right_name, label, now, now),
        )
        self.connection.commit()


class RelationDecisionCache(_SQLiteCache):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS relation_decisions (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                original_relation TEXT NOT NULL,
                source_type TEXT NOT NULL,
                target_type TEXT NOT NULL,
                mapped_relation TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def key(
        *,
        model: str,
        original_relation: str,
        source_name: str,
        target_name: str,
        source_type: str,
        target_type: str,
        evidence_sha256: str,
        candidates: list[str],
        schema_version: str,
        prompt_sha256: str,
        algorithm_version: str,
    ) -> str:
        payload = {
            "model": model,
            "original_relation": original_relation,
            "source_name": source_name,
            "target_name": target_name,
            "source_type": source_type,
            "target_type": target_type,
            "evidence_sha256": evidence_sha256,
            "candidates": candidates,
            "schema_version": schema_version,
            "prompt_sha256": prompt_sha256,
            "algorithm_version": algorithm_version,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def get(self, key: str, allowed: set[str]) -> str | None:
        row = self.connection.execute(
            "SELECT mapped_relation FROM relation_decisions WHERE cache_key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        value = str(row[0])
        if value not in allowed | {"REJECT", "AMBIGUOUS"}:
            return None
        now = utc_now()
        self.connection.execute(
            """
            UPDATE relation_decisions
            SET last_hit_at = ?, hit_count = hit_count + 1
            WHERE cache_key = ?
            """,
            (now, key),
        )
        self.connection.commit()
        return value

    def put(
        self,
        key: str,
        *,
        model: str,
        original_relation: str,
        source_type: str,
        target_type: str,
        mapped_relation: str,
    ) -> None:
        now = utc_now()
        self.connection.execute(
            """
            INSERT INTO relation_decisions (
                cache_key, model, original_relation, source_type, target_type,
                mapped_relation, created_at, last_hit_at, hit_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(cache_key) DO UPDATE SET
                mapped_relation = excluded.mapped_relation,
                last_hit_at = excluded.last_hit_at
            """,
            (
                key,
                model,
                original_relation,
                source_type,
                target_type,
                mapped_relation,
                now,
                now,
            ),
        )
        self.connection.commit()
