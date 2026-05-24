"""检索融合 + 重排。

参考 AgentCpp::Fusion::reciprocalRankFusion + Reranker (BM25 + 向量 + 时序 + recency)。

公式::

    RRF(d) = Σ_lists 1 / (k + rank_in_list(d))      # k 默认 60
    final  = 0.55·RRF_norm + 0.20·recency + 0.25·temporal_relevance

recency 用指数衰减 (半衰期 30 天), temporal 由调用方提供 (例如和 query 的时间距离)。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass
class MergedCandidate:
    doc_id: str
    rrf_score: float
    rank_per_source: dict[str, int]
    metadata: dict = None


def reciprocal_rank_fusion(
    *ranked_lists: list[tuple[str, float]],
    source_names: list[str] | None = None,
    k: int = 60,
) -> list[MergedCandidate]:
    """把多路 (doc_id, score) 排序结果融合成 RRF 总分。"""
    if not ranked_lists:
        return []
    if source_names is None:
        source_names = [f"src{i}" for i in range(len(ranked_lists))]

    rrf: dict[str, float] = {}
    per_src: dict[str, dict[str, int]] = {}
    for src_idx, lst in enumerate(ranked_lists):
        src = source_names[src_idx] if src_idx < len(source_names) else f"src{src_idx}"
        for rank, (doc_id, _) in enumerate(lst, start=1):
            rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (k + rank)
            per_src.setdefault(doc_id, {})[src] = rank
    merged = [
        MergedCandidate(doc_id=d, rrf_score=s, rank_per_source=per_src.get(d, {}), metadata={})
        for d, s in rrf.items()
    ]
    merged.sort(key=lambda x: x.rrf_score, reverse=True)
    return merged


# ---------- Reranker (启发式, 不需要 LLM) ----------


def _recency_score(created_at_ms: int, *, halflife_sec: float = 30 * 24 * 3600) -> float:
    """指数衰减: 半衰期 30 天, 当前时刻得 1.0, 30 天前得 0.5。"""
    if created_at_ms <= 0:
        return 0.0
    age_sec = (time.time() * 1000 - created_at_ms) / 1000.0
    if age_sec < 0:
        age_sec = 0.0
    return math.pow(0.5, age_sec / halflife_sec)


def heuristic_rerank(
    candidates: list[MergedCandidate],
    *,
    created_at_lookup: dict[str, int],
    temporal_lookup: dict[str, float] | None = None,
    weight_rrf: float = 0.55,
    weight_recency: float = 0.20,
    weight_temporal: float = 0.25,
    halflife_sec: float = 30 * 24 * 3600,
) -> list[tuple[str, float]]:
    """启发式重排 → 返回 (doc_id, final_score) 列表 (高到低)。

    final = 0.55·RRF_norm + 0.20·recency + 0.25·temporal_relevance
    """
    if not candidates:
        return []
    max_rrf = max((c.rrf_score for c in candidates), default=0.0) or 1.0
    out: list[tuple[str, float]] = []
    for c in candidates:
        rrf_norm = c.rrf_score / max_rrf
        recency = _recency_score(created_at_lookup.get(c.doc_id, 0), halflife_sec=halflife_sec)
        temporal = 0.0
        if temporal_lookup is not None:
            temporal = float(temporal_lookup.get(c.doc_id, 0.0))
        final = (
            weight_rrf * rrf_norm
            + weight_recency * recency
            + weight_temporal * temporal
        )
        out.append((c.doc_id, final))
    out.sort(key=lambda x: x[1], reverse=True)
    return out


__all__ = ["reciprocal_rank_fusion", "MergedCandidate", "heuristic_rerank"]
