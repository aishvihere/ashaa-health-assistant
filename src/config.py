"""Typed config loader for config/settings.yaml.

No API keys here - those stay in .env and are read directly by llm.py,
so a secret never passes through an object other code might log or print.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config" / "settings.yaml"


class ChunkingSettings(BaseModel):
    chunk_size: int
    chunk_overlap: int
    strategy: str


class RerankSettings(BaseModel):
    """LLM reranker applied to the dense top-N from ALL tiers (see src.retrieval.reranker)."""
    enabled: bool = False            # off by default in code; config/settings.yaml turns it on
    model: str = "gpt-4o"            # must accept temperature 0; a different model family from the eval judge
    candidates: int = 20             # dense candidates sent to the reranker
    passage_chars: int = 650         # characters of each candidate shown to the reranker
    min_score: float = 4.0           # 0-10 relevance; chunks scoring below are dropped (can leave nothing -> ASHAA abstains)
    tier_bonus: dict[int, float] = {1: 1.0, 2: 0.5}   # soft authority prior added to the relevance score
    # Rare-term supplement (src.retrieval.rare_terms): chunks containing words that are rare in the knowledge base
    # (appear in <= rare_term_max_df chunks) are ADDED to the dense candidates before reranking. 0 turns it off.
    rare_term_candidates: int = 10
    rare_term_max_df: int = 60
    # Query decomposition (src.retrieval.decompose): for "possible causes / could this be" questions only, extra search
    # queries cover other cause families and warning signs. 0 turns it off. decompose_candidates = dense hits per extra query.
    decompose_queries: int = 0
    decompose_candidates: int = 10
    decompose_model: str | None = None   # None -> llm.clinical_model (gpt-6-luna rejects temperature 0); the reranker still decides what is kept


class RetrievalSettings(BaseModel):
    top_k: int
    score_threshold: float
    tier_priority: list[int]
    tier_score_floor: dict[int, float] = {}   # per-tier minimum similarity, on top of score_threshold
    authority_margin: float | None = None     # None = off; else drop chunks this far below the best overall
    rerank: RerankSettings = RerankSettings()


class EmbeddingSettings(BaseModel):
    provider: str
    model: str


class LLMSettings(BaseModel):
    provider: str
    chat_model: str
    clinical_model: str
    guard_model: str


class Settings(BaseModel):
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    embedding: EmbeddingSettings
    llm: LLMSettings


@lru_cache
def get_settings(path: Path = SETTINGS_PATH) -> Settings:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings(**data)
