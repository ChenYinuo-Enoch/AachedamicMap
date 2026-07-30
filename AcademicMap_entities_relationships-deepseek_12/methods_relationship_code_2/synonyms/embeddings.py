"""Embedding request entry point used by synonym decisions.

The stateful retry and metrics configuration remains in ``decisions`` so the
legacy ``synonym_detector.configure`` contract stays exact. This module gives
the embedding stage a stable, discoverable import without duplicating state.
"""

from .decisions import get_entity_embeddings


__all__ = ["get_entity_embeddings"]

