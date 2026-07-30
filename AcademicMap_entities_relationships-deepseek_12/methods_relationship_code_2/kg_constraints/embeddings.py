from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .cache import EmbeddingCache
from .profiles import EntityProfile


EmbeddingProvider = Callable[[list[str]], list[list[float]]]


def _record_metrics(name: str, *args: Any, **kwargs: Any) -> None:
    try:
        module = __import__("llm_output_utils", fromlist=[name])
        getattr(module, name)(*args, **kwargs)
    except (ImportError, AttributeError):
        return


def _default_provider(
    *,
    model: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
) -> EmbeddingProvider:
    from openai import OpenAI

    client = OpenAI(base_url=base_url or None, api_key=api_key or "ollama")

    def provide(texts: list[str]) -> list[list[float]]:
        _record_metrics("record_logical_request")
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                _record_metrics("record_http_attempt", retry=attempt > 1)
                response = client.embeddings.create(
                    model=model,
                    input=texts,
                    timeout=request_timeout,
                )
                _record_metrics("record_token_usage", response)
                vectors = [[float(value) for value in item.embedding] for item in response.data]
                if len(vectors) != len(texts):
                    raise ValueError(
                        f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
                    )
                _record_metrics("record_request_success")
                return vectors
            except Exception as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                time.sleep(min(retry_base_delay * (2 ** (attempt - 1)), retry_max_delay))
        _record_metrics("record_request_failure")
        assert last_error is not None
        raise last_error

    return provide


def load_profile_embeddings(
    profiles: list[EntityProfile],
    *,
    cache_path: str | Path,
    model: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    provider: EmbeddingProvider | None = None,
    batch_size: int = 128,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    vectors: dict[str, list[float]] = {}
    misses: list[EntityProfile] = []
    stats = {"profiles": len(profiles), "cache_hits": 0, "embedded": 0, "batches": 0}
    with EmbeddingCache(cache_path) as cache:
        for profile in profiles:
            vector = cache.get(model, profile.profile_hash())
            if vector is None:
                misses.append(profile)
            else:
                vectors[profile.key] = vector
                stats["cache_hits"] += 1

        if misses:
            active_provider = provider or _default_provider(
                model=model,
                base_url=base_url,
                api_key=api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
            )
            for offset in range(0, len(misses), max(1, batch_size)):
                batch = misses[offset : offset + max(1, batch_size)]
                produced = active_provider([profile.embedding_text() for profile in batch])
                if len(produced) != len(batch):
                    raise ValueError(
                        f"Embedding provider returned {len(produced)} vectors for {len(batch)} profiles"
                    )
                stats["batches"] += 1
                for profile, vector in zip(batch, produced):
                    values = [float(value) for value in vector]
                    if not values:
                        raise ValueError(f"Empty embedding for entity profile: {profile.name}")
                    vectors[profile.key] = values
                    cache.put(model, profile.profile_hash(), values)
                    stats["embedded"] += 1
    return vectors, stats


def name_embedding_cache_hash(name: str, algorithm_version: str) -> str:
    payload = f"{algorithm_version}\0{name}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_name_embeddings(
    profiles: list[EntityProfile],
    *,
    cache_path: str | Path,
    model: str,
    algorithm_version: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    provider: EmbeddingProvider | None = None,
    batch_size: int = 128,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    vectors: dict[str, list[float]] = {}
    vectors_by_hash: dict[str, list[float]] = {}
    misses: dict[str, list[EntityProfile]] = {}
    names_by_hash: dict[str, str] = {}
    stats = {
        "profiles": len(profiles),
        "unique_names": 0,
        "cache_hits": 0,
        "runtime_reuses": 0,
        "embedded": 0,
        "batches": 0,
    }
    with EmbeddingCache(cache_path) as cache:
        for profile in profiles:
            name_hash = name_embedding_cache_hash(profile.name, algorithm_version)
            if name_hash in vectors_by_hash:
                vectors[profile.key] = vectors_by_hash[name_hash]
                stats["runtime_reuses"] += 1
                continue
            if name_hash in misses:
                misses[name_hash].append(profile)
                stats["runtime_reuses"] += 1
                continue
            names_by_hash[name_hash] = profile.name
            vector = cache.get(model, name_hash)
            if vector is None:
                misses[name_hash] = [profile]
            else:
                vectors_by_hash[name_hash] = vector
                vectors[profile.key] = vector
                stats["cache_hits"] += 1
                _record_metrics("record_cache_hit")

        stats["unique_names"] = len(names_by_hash)
        if misses:
            active_provider = provider or _default_provider(
                model=model,
                base_url=base_url,
                api_key=api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
            )
            missing_items = list(misses.items())
            for offset in range(0, len(missing_items), max(1, batch_size)):
                batch = missing_items[offset : offset + max(1, batch_size)]
                produced = active_provider([names_by_hash[name_hash] for name_hash, _ in batch])
                if len(produced) != len(batch):
                    raise ValueError(
                        f"Embedding provider returned {len(produced)} vectors for "
                        f"{len(batch)} entity names"
                    )
                stats["batches"] += 1
                for (name_hash, grouped_profiles), vector in zip(batch, produced):
                    values = [float(value) for value in vector]
                    if not values:
                        raise ValueError(
                            f"Empty name embedding for entity: {names_by_hash[name_hash]}"
                        )
                    vectors_by_hash[name_hash] = values
                    cache.put(model, name_hash, values)
                    stats["embedded"] += 1
                    for profile in grouped_profiles:
                        vectors[profile.key] = values

        for name_hash, grouped_profiles in misses.items():
            vector = vectors_by_hash.get(name_hash)
            if vector is None:
                continue
            for profile in grouped_profiles:
                vectors[profile.key] = vector
    return vectors, stats


def cached_text_hash(namespace: str, text: str) -> str:
    return hashlib.sha256(f"{namespace}\0{text}".encode("utf-8")).hexdigest()


def load_cached_text_embeddings(
    texts: dict[str, str],
    *,
    namespace: str,
    cache_path: str | Path,
    model: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    provider: EmbeddingProvider | None = None,
    batch_size: int = 128,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    vectors: dict[str, list[float]] = {}
    misses: list[tuple[str, str, str]] = []
    stats = {
        "items": len(texts),
        "cache_hits": 0,
        "embedded": 0,
        "batches": 0,
    }
    with EmbeddingCache(cache_path) as cache:
        for key, text in texts.items():
            text_hash = cached_text_hash(namespace, text)
            vector = cache.get(model, text_hash)
            if vector is None:
                misses.append((key, text, text_hash))
            else:
                vectors[key] = vector
                stats["cache_hits"] += 1
                _record_metrics("record_cache_hit")
        if misses:
            active_provider = provider or _default_provider(
                model=model,
                base_url=base_url,
                api_key=api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
            )
            for offset in range(0, len(misses), max(1, batch_size)):
                batch = misses[offset : offset + max(1, batch_size)]
                produced = active_provider([text for _, text, _ in batch])
                if len(produced) != len(batch):
                    raise ValueError(
                        f"Embedding provider returned {len(produced)} vectors for "
                        f"{len(batch)} cached texts"
                    )
                stats["batches"] += 1
                for (key, _, text_hash), vector in zip(batch, produced):
                    values = [float(value) for value in vector]
                    if not values:
                        raise ValueError(f"Empty embedding for cached text: {key}")
                    vectors[key] = values
                    cache.put(model, text_hash, values)
                    stats["embedded"] += 1
    return vectors, stats
