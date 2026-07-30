from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .canonicalization import CanonicalizationResult
from .profiles import EntityProfile
from .validation import surface_key


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RegisteredEntity:
    canonical_id: str
    canonical_name: str
    core_type: str
    subtype: str
    status: str
    aliases: tuple[str, ...]
    paper_ids: tuple[str, ...]
    mention_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.canonical_id,
            "canonical_id": self.canonical_id,
            "name": self.canonical_name,
            "type": self.core_type,
            "core_type": self.core_type,
            "subtype": self.subtype or None,
            "status": self.status,
            "aliases": list(self.aliases),
            "paper_ids": list(self.paper_ids),
            "mention_count": self.mention_count,
            "relation_count": 0,
        }


@dataclass
class RegistryResult:
    entities: list[RegisteredEntity]
    profile_to_id: dict[str, str]
    profile_to_name: dict[str, str]


class CanonicalRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=30000")
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS entities (
                canonical_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                core_type TEXT NOT NULL,
                subtype TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_entities_name_type
                ON entities(normalized_name, core_type);

            CREATE TABLE IF NOT EXISTS aliases (
                normalized_alias TEXT NOT NULL,
                core_type TEXT NOT NULL,
                alias TEXT NOT NULL,
                canonical_id TEXT NOT NULL REFERENCES entities(canonical_id),
                source TEXT NOT NULL,
                confidence_info TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(normalized_alias, core_type)
            );

            CREATE TABLE IF NOT EXISTS mentions (
                mention_id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_id TEXT NOT NULL REFERENCES entities(canonical_id),
                paper_id TEXT NOT NULL,
                raw_mention TEXT NOT NULL,
                context TEXT NOT NULL,
                context_sha256 TEXT NOT NULL,
                source_profile_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(canonical_id, paper_id, raw_mention, context_sha256)
            );

            CREATE TABLE IF NOT EXISTS decisions (
                cache_key TEXT PRIMARY KEY,
                canonical_id TEXT,
                canonical_name TEXT NOT NULL,
                member_name TEXT NOT NULL,
                core_type TEXT NOT NULL,
                label TEXT NOT NULL,
                rule TEXT NOT NULL,
                model TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                algorithm_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS merge_events (
                event_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                target_canonical_id TEXT NOT NULL REFERENCES entities(canonical_id),
                target_name TEXT NOT NULL,
                decision_cache_key TEXT NOT NULL,
                release_id TEXT NOT NULL,
                reversible INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS resolution_decisions_v2 (
                decision_key TEXT PRIMARY KEY,
                left_profile_key TEXT NOT NULL,
                right_profile_key TEXT NOT NULL,
                left_name TEXT NOT NULL,
                right_name TEXT NOT NULL,
                core_type TEXT NOT NULL,
                label TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                applied INTEGER NOT NULL DEFAULT 0,
                candidate_sources TEXT NOT NULL DEFAULT '[]',
                schema_version TEXT NOT NULL,
                algorithm_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self.connection.commit()
        self.connection.execute(
            """
            INSERT INTO meta(key, value, updated_at) VALUES ('registry_schema_version', '2', ?)
            ON CONFLICT(key) DO UPDATE SET value = '2', updated_at = excluded.updated_at
            """,
            (utc_now(),),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "CanonicalRegistry":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def existing_canonical_names(self) -> set[tuple[str, str]]:
        return {
            (str(row["normalized_name"]), str(row["core_type"]))
            for row in self.connection.execute(
                "SELECT normalized_name, core_type FROM entities WHERE status = 'active'"
            )
        }

    def profile_identity_info(
        self, profiles: list[EntityProfile]
    ) -> dict[str, dict[str, str]]:
        result: dict[str, dict[str, str]] = {}
        for profile in profiles:
            normalized = surface_key(profile.name)
            row = self.connection.execute(
                """
                SELECT canonical_id, 'canonical' AS source, canonical_name
                FROM entities
                WHERE normalized_name = ? AND core_type = ? AND status = 'active'
                UNION ALL
                SELECT aliases.canonical_id, aliases.source, entities.canonical_name
                FROM aliases
                JOIN entities ON entities.canonical_id = aliases.canonical_id
                WHERE aliases.normalized_alias = ? AND aliases.core_type = ?
                  AND entities.status = 'active'
                LIMIT 1
                """,
                (normalized, profile.entity_type, normalized, profile.entity_type),
            ).fetchone()
            if row:
                result[profile.key] = {
                    "canonical_id": str(row[0]),
                    "source": str(row[1]),
                    "canonical_name": str(row[2]),
                }
        return result

    def _existing_canonical_id(self, name: str, core_type: str) -> str:
        row = self.connection.execute(
            """
            SELECT canonical_id FROM entities
            WHERE normalized_name = ? AND core_type = ?
            LIMIT 1
            """,
            (surface_key(name), core_type),
        ).fetchone()
        return str(row[0]) if row else ""

    def _existing_id(self, name: str, core_type: str) -> str:
        normalized = surface_key(name)
        row = self.connection.execute(
            """
            SELECT canonical_id FROM entities
            WHERE normalized_name = ? AND core_type = ?
            UNION
            SELECT canonical_id FROM aliases
            WHERE normalized_alias = ? AND core_type = ?
            LIMIT 1
            """,
            (normalized, core_type, normalized, core_type),
        ).fetchone()
        return str(row[0]) if row else ""

    @staticmethod
    def _new_id(name: str, core_type: str) -> str:
        digest = hashlib.sha256(
            f"{core_type}\0{surface_key(name)}".encode("utf-8")
        ).hexdigest()[:20]
        return f"entity:{digest}"

    def register(
        self,
        profiles: list[EntityProfile],
        canonicalization: CanonicalizationResult,
        *,
        baseline_entities: list[dict[str, Any]],
        schema_version: str,
        algorithm_version: str,
        model: str,
        release_id: str,
        preferred_existing_ids: dict[str, str] | None = None,
        incremental: bool = False,
    ) -> RegistryResult:
        profiles_by_key = {profile.key: profile for profile in profiles}
        baseline_ids = {
            (surface_key(str(entity.get("name") or "")), str(entity.get("type") or "")): str(
                entity.get("id") or ""
            )
            for entity in baseline_entities
            if str(entity.get("name") or "").strip() and str(entity.get("id") or "").strip()
        }
        now = utc_now()
        registered: list[RegisteredEntity] = []
        profile_to_id: dict[str, str] = {}
        profile_to_name: dict[str, str] = {}
        preferred_ids = preferred_existing_ids or {}
        reserved_ids = {value for value in preferred_ids.values() if value}
        assigned_ids: set[str] = set()
        decision_source_by_member = {
            str(decision.get("member_profile_key") or ""): str(
                decision.get("source") or "edc"
            )
            for decision in canonicalization.decisions
            if decision.get("decision") == "SAME" and decision.get("applied")
        }

        with self.connection:
            if not incremental:
                self.connection.execute(
                    "UPDATE entities SET status = 'inactive', updated_at = ?", (now,)
                )
            for canonical_key, member_keys in canonicalization.groups.items():
                canonical = profiles_by_key[canonical_key]
                canonical_id = preferred_ids.get(canonical.key, "")
                if not canonical_id:
                    member_existing_ids = {
                        existing_id
                        for member_key in member_keys
                        for existing_id in [
                            self._existing_id(
                                profiles_by_key[member_key].name,
                                profiles_by_key[member_key].entity_type,
                            )
                        ]
                        if existing_id
                    }
                    if len(member_existing_ids) == 1:
                        candidate_existing_id = next(iter(member_existing_ids))
                        if (
                            candidate_existing_id not in reserved_ids
                            and candidate_existing_id not in assigned_ids
                        ):
                            canonical_id = candidate_existing_id
                if not canonical_id:
                    canonical_id = self._existing_canonical_id(
                        canonical.name, canonical.entity_type
                    )
                if not canonical_id:
                    candidate = baseline_ids.get(
                        (surface_key(canonical.name), canonical.entity_type), ""
                    )
                    collision = self.connection.execute(
                        "SELECT 1 FROM entities WHERE canonical_id = ?", (candidate,)
                    ).fetchone() if candidate else None
                    canonical_id = candidate if candidate and not collision else self._new_id(
                        canonical.name, canonical.entity_type
                    )
                assigned_ids.add(canonical_id)
                self.connection.execute(
                    """
                    INSERT INTO entities (
                        canonical_id, canonical_name, normalized_name, core_type,
                        subtype, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, '', 'active', ?, ?)
                    ON CONFLICT(canonical_id) DO UPDATE SET
                        canonical_name = excluded.canonical_name,
                        normalized_name = excluded.normalized_name,
                        core_type = excluded.core_type,
                        status = 'active',
                        updated_at = excluded.updated_at
                    """,
                    (
                        canonical_id,
                        canonical.name,
                        surface_key(canonical.name),
                        canonical.entity_type,
                        now,
                        now,
                    ),
                )

                aliases: set[str] = set()
                paper_ids: set[str] = set()
                mention_count = 0
                for member_key in member_keys:
                    member = profiles_by_key[member_key]
                    profile_to_id[member_key] = canonical_id
                    profile_to_name[member_key] = canonical.name
                    aliases.update(member.aliases | {member.name})
                    paper_ids.update(member.paper_ids)
                    mention_count += member.mention_count
                    contexts = member.contexts or [""]
                    for index, paper_id in enumerate(sorted(member.paper_ids)):
                        context = contexts[min(index, len(contexts) - 1)]
                        context_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
                        self.connection.execute(
                            """
                            INSERT OR IGNORE INTO mentions (
                                canonical_id, paper_id, raw_mention, context,
                                context_sha256, source_profile_key, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                canonical_id,
                                paper_id,
                                member.name,
                                context,
                                context_hash,
                                member.key,
                                now,
                            ),
                        )
                for alias in sorted(aliases, key=str.casefold):
                    alias_profile = next(
                        (
                            profiles_by_key[key]
                            for key in member_keys
                            if alias in profiles_by_key[key].aliases | {profiles_by_key[key].name}
                        ),
                        canonical,
                    )
                    source = (
                        "canonical"
                        if alias == canonical.name
                        else decision_source_by_member.get(alias_profile.key, "edc")
                    )
                    self.connection.execute(
                        """
                        INSERT INTO aliases (
                            normalized_alias, core_type, alias, canonical_id, source,
                            confidence_info, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(normalized_alias, core_type) DO UPDATE SET
                            alias = excluded.alias,
                            canonical_id = excluded.canonical_id,
                            source = excluded.source,
                            confidence_info = excluded.confidence_info,
                            updated_at = excluded.updated_at
                        """,
                        (
                            surface_key(alias),
                            canonical.entity_type,
                            alias,
                            canonical_id,
                            source,
                            json.dumps({"algorithm": algorithm_version}, sort_keys=True),
                            now,
                            now,
                        ),
                    )
                registered.append(
                    RegisteredEntity(
                        canonical_id=canonical_id,
                        canonical_name=canonical.name,
                        core_type=canonical.entity_type,
                        subtype="",
                        status="active",
                        aliases=tuple(
                            sorted((alias for alias in aliases if alias != canonical.name), key=str.casefold)
                        ),
                        paper_ids=tuple(sorted(paper_ids)),
                        mention_count=mention_count,
                    )
                )

            for decision in canonicalization.decisions:
                canonical_id = profile_to_id.get(str(decision.get("canonical_profile_key") or ""))
                cache_key = str(decision.get("cache_key") or "")
                if not cache_key:
                    continue
                self.connection.execute(
                    """
                    INSERT INTO decisions (
                        cache_key, canonical_id, canonical_name, member_name,
                        core_type, label, rule, model, schema_version,
                        algorithm_version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        canonical_id = excluded.canonical_id,
                        label = excluded.label,
                        rule = excluded.rule,
                        model = excluded.model,
                        schema_version = excluded.schema_version,
                        algorithm_version = excluded.algorithm_version
                    """,
                    (
                        cache_key,
                        canonical_id,
                        str(decision.get("canonical") or ""),
                        str(decision.get("member") or ""),
                        str(decision.get("core_type") or ""),
                        str(decision.get("decision") or ""),
                        str(decision.get("source") or ""),
                        model,
                        schema_version,
                        algorithm_version,
                        now,
                    ),
                )
                if decision.get("decision") == "SAME" and canonical_id:
                    event_seed = f"{release_id}\0{cache_key}\0{canonical_id}"
                    event_id = hashlib.sha256(event_seed.encode("utf-8")).hexdigest()
                    self.connection.execute(
                        """
                        INSERT OR IGNORE INTO merge_events (
                            event_id, source_name, target_canonical_id, target_name,
                            decision_cache_key, release_id, reversible, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (
                            event_id,
                            str(decision.get("member") or ""),
                            canonical_id,
                            str(decision.get("canonical") or ""),
                            cache_key,
                            release_id,
                            now,
                        ),
                    )

                left_key = str(decision.get("left_profile_key") or "")
                right_key = str(decision.get("right_profile_key") or "")
                if left_key and right_key:
                    decision_key = str(decision.get("cache_key") or "") or hashlib.sha256(
                        f"{left_key}\0{right_key}\0{algorithm_version}".encode("utf-8")
                    ).hexdigest()
                    self.connection.execute(
                        """
                        INSERT INTO resolution_decisions_v2 (
                            decision_key, left_profile_key, right_profile_key,
                            left_name, right_name, core_type, label,
                            decision_source, applied, candidate_sources,
                            schema_version, algorithm_version, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(decision_key) DO UPDATE SET
                            label = excluded.label,
                            decision_source = excluded.decision_source,
                            applied = excluded.applied,
                            candidate_sources = excluded.candidate_sources,
                            schema_version = excluded.schema_version,
                            algorithm_version = excluded.algorithm_version
                        """,
                        (
                            decision_key,
                            left_key,
                            right_key,
                            str(decision.get("left") or ""),
                            str(decision.get("right") or ""),
                            str(decision.get("core_type") or ""),
                            str(decision.get("decision") or ""),
                            str(decision.get("source") or ""),
                            int(bool(decision.get("applied"))),
                            json.dumps(
                                decision.get("candidate_sources") or [],
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                            schema_version,
                            algorithm_version,
                            now,
                        ),
                    )

            meta = {
                "schema_version": schema_version,
                "algorithm_version": algorithm_version,
                "release_id": release_id,
                "updated_at": now,
            }
            for key, value in meta.items():
                self.connection.execute(
                    """
                    INSERT INTO meta(key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (key, str(value), now),
                )

        registered.sort(key=lambda entity: (entity.core_type, entity.canonical_name.casefold()))
        return RegistryResult(
            entities=registered,
            profile_to_id=profile_to_id,
            profile_to_name=profile_to_name,
        )

    def register_incremental(self, *args, **kwargs) -> RegistryResult:
        kwargs["incremental"] = True
        return self.register(*args, **kwargs)


def existing_registry_names(path: str | Path) -> set[tuple[str, str]]:
    registry_path = Path(path)
    if not registry_path.is_file():
        return set()
    with CanonicalRegistry(registry_path) as registry:
        return registry.existing_canonical_names()
