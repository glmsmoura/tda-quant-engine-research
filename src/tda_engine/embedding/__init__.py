"""Causal delay embeddings, parameter diagnostics and sliding windows."""

from __future__ import annotations

from tda_engine.embedding.diagnostics import (
    EmbeddingDiagnostics,
    ami_curve,
    choose_delay,
    choose_dimension,
    false_nearest_neighbor_curve,
    fit_embedding_parameters,
    select_embedding_parameters,
)
from tda_engine.embedding.takens import (
    TakensEmbedding,
    multivariate_takens_embedding,
    takens_embedding,
)
from tda_engine.embedding.windows import CausalWindow, iter_causal_windows

__all__ = [
    "CausalWindow",
    "EmbeddingDiagnostics",
    "TakensEmbedding",
    "ami_curve",
    "choose_delay",
    "choose_dimension",
    "false_nearest_neighbor_curve",
    "fit_embedding_parameters",
    "iter_causal_windows",
    "multivariate_takens_embedding",
    "select_embedding_parameters",
    "takens_embedding",
]
