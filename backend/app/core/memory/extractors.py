"""FactExtractor + EntityResolver — 启发式实现 (零 LLM 依赖)。

参考:
  AgentCpp::FactExtractor (句子分割 + 资本化短语挖掘)
  AgentCpp::EntityResolver (规范化 + Jaccard 合并)
  AgentRust::retain phase 1 (LLM 优先, fallback heuristic)

提供:
  HeuristicFactExtractor: 把一段文本切成多条短句作为"候选事实"
  HeuristicEntityResolver: 在 bank 内做 Entity 去重 / 合并

留 IFactExtractor / IEntityResolver Protocol 供注入 LLM 实现。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.core.memory.types import Entity, MemoryUnit


# ---------- 接口 ----------


class IFactExtractor(Protocol):
    def extract(self, text: str) -> list[str]: ...
    def extract_entities(self, text: str) -> list[str]: ...


class IEntityResolver(Protocol):
    def resolve(self, name: str, candidates: list[Entity]) -> Entity | None: ...


# ---------- 启发式实现 ----------


# 句末标点 (中英)
_SENT_SPLIT = re.compile(r"(?<=[。！？\.!?])\s+|\n+")
# 资本化短语 (英文) + 中文专有名词 (启发: 连续 2~6 个汉字)
_CAP_PHRASE = re.compile(r"\b[A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3}\b")
_CN_PROPER = re.compile(r"[一-鿿]{2,6}")
# 常见停用词 (中英) — 简单去掉
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "and", "or",
    "在", "是", "的", "了", "和", "或者", "这个", "那个", "如果", "因为",
}


class HeuristicFactExtractor:
    """把段落切句, 每句作为一条候选 fact; 同时抽取实体短语。"""

    def __init__(self, *, max_facts: int = 12, min_chars: int = 6, max_chars: int = 200) -> None:
        self.max_facts = max_facts
        self.min_chars = min_chars
        self.max_chars = max_chars

    def extract(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        sentences = [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
        result: list[str] = []
        seen: set[str] = set()
        for s in sentences:
            if not (self.min_chars <= len(s) <= self.max_chars):
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(s)
            if len(result) >= self.max_facts:
                break
        return result

    def extract_entities(self, text: str) -> list[str]:
        if not text:
            return []
        cands: list[str] = []
        cands.extend(_CAP_PHRASE.findall(text))
        cands.extend(_CN_PROPER.findall(text))
        # 去重 + 过滤停用词
        out: list[str] = []
        seen: set[str] = set()
        for c in cands:
            key = c.lower()
            if key in seen or key in _STOPWORDS:
                continue
            seen.add(key)
            out.append(c)
        return out[:16]


class HeuristicEntityResolver:
    """Jaccard 字符级相似度匹配 — 命中 >= 阈值视为同一实体。"""

    def __init__(self, *, threshold: float = 0.62) -> None:
        self.threshold = threshold

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        sa, sb = set(a.lower()), set(b.lower())
        if not sa or not sb:
            return 0.0
        inter = len(sa & sb)
        union = len(sa | sb)
        return inter / union if union else 0.0

    def resolve(self, name: str, candidates: list[Entity]) -> Entity | None:
        best: Entity | None = None
        best_score = 0.0
        for ent in candidates:
            score = self._jaccard(name, ent.canonical_name)
            for alias in ent.aliases:
                score = max(score, self._jaccard(name, alias))
            if score > best_score and score >= self.threshold:
                best_score = score
                best = ent
        return best


__all__ = [
    "IFactExtractor", "IEntityResolver",
    "HeuristicFactExtractor", "HeuristicEntityResolver",
]
