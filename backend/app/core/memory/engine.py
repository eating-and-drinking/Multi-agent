"""MemoryEngine — 长期记忆引擎 (retain / recall / reflect / consolidate)。

参考 AgentCpp::MemoryEngine + AgentRust::MemoryManager。

四个动词:
  retain(items, bank)       — 写入 (含 fact 抽取 + entity 链接 + embedding + BM25 索引)
  recall(query, bank)       — 检索 (BM25 + 向量, RRF 融合, 启发式重排)
  reflect(query, bank)      — 反思: 把多条相关记忆压成一段"洞察"返回 (heuristic 或 LLM)
  consolidate(bank)         — 巩固: 把高频/相似的 Observation 合并为 World/Experience

支持三层 (通过不同 bank 字符串区分):
  bank = "{agent_id}"          → 个人记忆
  bank = "team:{team_id}"      → 共享记忆
  bank = "agent:{agent_id}:wm" → (备用) 工作记忆持久化
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from app.core.memory.bm25 import BM25Index
from app.core.memory.embedder import HashEmbedder, IEmbedder, NullEmbedder, cosine
from app.core.memory.extractors import (
    HeuristicEntityResolver, HeuristicFactExtractor, IEntityResolver, IFactExtractor,
)
from app.core.memory.fusion import (
    MergedCandidate, heuristic_rerank, reciprocal_rank_fusion,
)
from app.core.memory.storage import InMemoryStorage, IStorage, SqliteStorage
from app.core.memory.types import (
    Entity, FactType, LinkType, MemoryLink, MemoryUnit, MentalModel,
)


# ---------- Public DTO ----------


@dataclass
class RetainContent:
    """retain() 的输入单元 — 可指定 fact_type, 也可批量。"""

    fact_type: FactType
    text: str
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def world(cls, text: str, **kw: Any) -> "RetainContent":
        return cls(fact_type=FactType.WORLD, text=text, **kw)

    @classmethod
    def experience(cls, text: str, **kw: Any) -> "RetainContent":
        return cls(fact_type=FactType.EXPERIENCE, text=text, **kw)

    @classmethod
    def observation(cls, text: str, **kw: Any) -> "RetainContent":
        return cls(fact_type=FactType.OBSERVATION, text=text, **kw)


@dataclass
class RecallQuery:
    text: str
    top_k: int = 5
    fact_types: tuple[FactType, ...] | None = None    # 过滤
    tags: tuple[str, ...] | None = None                # 过滤 (任一命中即可)
    include_links: bool = False


@dataclass
class ScoredResult:
    unit: MemoryUnit
    score: float
    rank_per_source: dict[str, int] = field(default_factory=dict)


# ---------- MemoryEngine ----------


class MemoryEngine:
    """统一记忆引擎: 一个 storage + 一个 BM25 索引 + (可选) embedder。

    多个 bank 共享同一 storage, 在检索时按 bank 过滤。
    """

    def __init__(
        self,
        *,
        storage: IStorage,
        embedder: IEmbedder | None = None,
        fact_extractor: IFactExtractor | None = None,
        entity_resolver: IEntityResolver | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder or HashEmbedder()
        self.facts = fact_extractor or HeuristicFactExtractor()
        self.entities = entity_resolver or HeuristicEntityResolver()
        # BM25 索引按 bank 维护 (cold-start 时按需重建)
        self._bm25: dict[str, BM25Index] = {}
        # 简易"已构建过 BM25"标记
        self._bm25_built: set[str] = set()

    # ---------- 工厂方法 ----------

    @classmethod
    def local(
        cls,
        path: str | None = None,
        *,
        bank: str | None = None,
        embedder: IEmbedder | None = None,
    ) -> "MemoryEngine":
        """快捷工厂: 文件路径给 SqliteStorage, 否则 InMemoryStorage。
        bank 参数仅在 retain/recall 时使用 (作为默认 bank), 不影响 engine 本身。
        """
        storage = SqliteStorage(path) if path else InMemoryStorage()
        return cls(storage=storage, embedder=embedder)

    # ---------- BM25 维护 ----------

    def _ensure_bm25(self, bank: str) -> BM25Index:
        idx = self._bm25.get(bank)
        if idx is None:
            idx = BM25Index()
            self._bm25[bank] = idx
        if bank not in self._bm25_built:
            for u in self.storage.list_units(bank):
                idx.add(u.id, u.text)
            self._bm25_built.add(bank)
        return idx

    # ---------- retain ----------

    def retain(
        self,
        items: Iterable[RetainContent],
        *,
        bank: str = "default",
    ) -> dict[str, Any]:
        """写入一批内容, 自动 fact_extract + entity_link + embedding + BM25。"""
        items = list(items)
        if not items:
            return {"units": [], "entities": [], "facts": 0}

        bm25 = self._ensure_bm25(bank)
        existing_entities = self.storage.list_entities(bank)
        all_unit_ids: list[str] = []
        all_entity_ids: list[str] = []
        facts_total = 0

        # 计算嵌入 (batch)
        embeddings = self.embedder.embed_batch([c.text for c in items])

        for content, emb in zip(items, embeddings):
            unit = MemoryUnit.new(
                bank=bank, fact_type=content.fact_type,
                text=content.text, embedding=emb,
                tags=list(content.tags), confidence=content.confidence,
                metadata=dict(content.metadata),
            )

            # 抽取实体短语 (启发式)
            ent_names = self.facts.extract_entities(content.text)
            for name in ent_names:
                # 实体解析: 命中既有实体 → mention++; 否则新建
                hit = self.entities.resolve(name, existing_entities)
                if hit is None:
                    new_ent = Entity.new(bank=bank, name=name)
                    self.storage.put_entity(new_ent)
                    existing_entities.append(new_ent)
                    unit.entities.append(new_ent.id)
                    all_entity_ids.append(new_ent.id)
                else:
                    hit.mention_count += 1
                    hit.last_seen_ms = int(time.time() * 1000)
                    if name.lower() not in (a.lower() for a in hit.aliases) and name != hit.canonical_name:
                        hit.aliases.append(name)
                    self.storage.put_entity(hit)
                    unit.entities.append(hit.id)
                    all_entity_ids.append(hit.id)

            self.storage.put_unit(unit)
            bm25.add(unit.id, unit.text)
            all_unit_ids.append(unit.id)

            # 启发式 fact 抽取: 把整段拆成子句作为 Observation 写额外单元
            if content.fact_type == FactType.WORLD:
                sub_facts = self.facts.extract(content.text)
                for s in sub_facts:
                    if s.strip() == content.text.strip():
                        continue
                    facts_total += 1
                    sub_unit = MemoryUnit.new(
                        bank=bank, fact_type=FactType.OBSERVATION,
                        text=s, embedding=self.embedder.embed(s),
                        tags=list(content.tags) + ["from_fact_extract"],
                        confidence=content.confidence * 0.8,
                    )
                    self.storage.put_unit(sub_unit)
                    bm25.add(sub_unit.id, sub_unit.text)
                    all_unit_ids.append(sub_unit.id)
                    # 同步建一条 Semantic link 指回原单元
                    link = MemoryLink.new(
                        bank=bank, from_id=sub_unit.id, to_id=unit.id,
                        link_type=LinkType.SEMANTIC, weight=0.6,
                    )
                    self.storage.put_link(link)

        return {
            "units": all_unit_ids,
            "entities": all_entity_ids,
            "facts": facts_total,
        }

    # ---------- recall ----------

    def recall(self, query: RecallQuery, *, bank: str = "default") -> list[ScoredResult]:
        """BM25 + 向量并行检索 → RRF 融合 → 启发式重排。"""
        bm25 = self._ensure_bm25(bank)

        # 1) BM25
        bm25_hits = bm25.search(query.text, top_k=max(query.top_k * 3, 20))

        # 2) 向量 cosine (暴力, units 数大时可加 ANN)
        units = self.storage.list_units(bank)
        q_emb = self.embedder.embed(query.text)
        vec_hits: list[tuple[str, float]] = []
        if q_emb is not None:
            scored = []
            for u in units:
                if u.embedding is None:
                    continue
                s = cosine(q_emb, u.embedding)
                if s > 0.0:
                    scored.append((u.id, s))
            scored.sort(key=lambda x: x[1], reverse=True)
            vec_hits = scored[: max(query.top_k * 3, 20)]

        # 3) 融合
        merged = reciprocal_rank_fusion(
            bm25_hits, vec_hits, source_names=["bm25", "vector"], k=60,
        )
        if not merged:
            return []

        # 4) 重排 (recency + temporal)
        idx_by_id: dict[str, MemoryUnit] = {u.id: u for u in units}
        created_lookup = {u.id: u.created_at_ms for u in units}
        reranked = heuristic_rerank(merged, created_at_lookup=created_lookup)

        # 5) 过滤 + 组装
        results: list[ScoredResult] = []
        for unit_id, score in reranked:
            unit = idx_by_id.get(unit_id)
            if unit is None:
                continue
            if query.fact_types and unit.fact_type not in query.fact_types:
                continue
            if query.tags and not (set(query.tags) & set(unit.tags)):
                continue
            unit.last_accessed_ms = int(time.time() * 1000)
            self.storage.put_unit(unit)
            results.append(ScoredResult(
                unit=unit, score=score,
                rank_per_source=next(
                    (c.rank_per_source for c in merged if c.doc_id == unit_id), {}
                ),
            ))
            if len(results) >= query.top_k:
                break
        return results

    # 便捷: 拿最近 k 条非过期记忆作为"prompt 注入候选"
    def recall_recent(self, *, bank: str, k: int = 5) -> list[str]:
        units = self.storage.list_units(bank, limit=k)
        return [u.text for u in units]

    # ---------- reflect (启发式版) ----------

    def reflect(self, query_text: str, *, bank: str = "default", top_k: int = 8) -> str:
        """把相关记忆聚合成一段"洞察总结" — 不调 LLM, 仅做模板拼装。"""
        hits = self.recall(RecallQuery(text=query_text, top_k=top_k), bank=bank)
        if not hits:
            return ""
        lines = ["## 反思综述", f"基于 {len(hits)} 条相关记忆 (bank={bank}):"]
        for r in hits:
            tag = f"[{r.unit.fact_type.value}]"
            lines.append(f"- {tag} {r.unit.text}  (score={r.score:.2f})")
        return "\n".join(lines)

    # ---------- consolidate (巩固: 启发式聚类合并) ----------

    def consolidate(
        self,
        *,
        bank: str = "default",
        similarity_threshold: float = 0.78,
        max_clusters: int = 20,
    ) -> dict[str, Any]:
        """巩固未处理的 Observation: 高相似度的合并成 World/Experience。

        AgentRust 的 fallback_decision (consolidate.rs:178-180) 同款思路。
        """
        units = [u for u in self.storage.list_units(bank)
                 if u.fact_type == FactType.OBSERVATION
                 and u.consolidated_at_ms is None
                 and u.embedding is not None]
        if len(units) < 2:
            return {"merged": 0, "created": 0}

        clusters: list[list[MemoryUnit]] = []
        for u in units:
            placed = False
            for cl in clusters:
                rep = cl[0]
                if cosine(u.embedding, rep.embedding) >= similarity_threshold:
                    cl.append(u)
                    placed = True
                    break
            if not placed:
                clusters.append([u])
            if len(clusters) >= max_clusters:
                break

        now_ms = int(time.time() * 1000)
        created = 0
        merged = 0
        for cl in clusters:
            if len(cl) < 2:
                continue
            # 合并: 写一个新的 EXPERIENCE 单元, 标记 source units consolidated_at
            joined = " / ".join(u.text for u in cl[:5])
            summary_text = f"[巩固·{len(cl)}条] {joined}"
            avg_conf = sum(u.confidence for u in cl) / len(cl)
            new_unit = MemoryUnit.new(
                bank=bank, fact_type=FactType.EXPERIENCE,
                text=summary_text,
                embedding=self.embedder.embed(summary_text),
                tags=list({t for u in cl for t in u.tags} | {"consolidated"}),
                confidence=min(0.95, avg_conf + 0.05),
            )
            self.storage.put_unit(new_unit)
            self._ensure_bm25(bank).add(new_unit.id, new_unit.text)
            created += 1
            for u in cl:
                u.consolidated_at_ms = now_ms
                self.storage.put_unit(u)
                merged += 1
                # 建 CAUSED_BY 链接 (新单元由这些观察导致)
                link = MemoryLink.new(
                    bank=bank, from_id=new_unit.id, to_id=u.id,
                    link_type=LinkType.CAUSED_BY, weight=0.8,
                )
                self.storage.put_link(link)
        return {"merged": merged, "created": created, "clusters": len(clusters)}


__all__ = [
    "MemoryEngine", "RetainContent", "RecallQuery", "ScoredResult",
]
