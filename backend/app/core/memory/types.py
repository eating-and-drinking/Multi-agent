"""记忆数据结构 — 与 AgentCpp / AgentRust 完全对齐。

  FactType: World / Experience / Observation
  MemoryUnit: 原子事实 (含 embedding / tags / confidence / timestamps / bank)
  Entity: 实体节点 (canonical_name + mention_count)
  MemoryLink: 关系边 (Temporal/Semantic/Entity/Causes/CausedBy/Enables/Prevents)
  MentalModel: 自动生成的领域摘要 (Layer 3 自模型 / 用户偏好)
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FactType(str, Enum):
    WORLD = "world"            # 关于世界的稳定知识 (人/物/事实)
    EXPERIENCE = "experience"  # 关于 Agent 自己经历的事件 (任务结果/失败)
    OBSERVATION = "observation"  # 临时观测/未整合的原始片段


class LinkType(str, Enum):
    TEMPORAL = "temporal"
    SEMANTIC = "semantic"
    ENTITY = "entity"
    CAUSES = "causes"
    CAUSED_BY = "caused_by"
    ENABLES = "enables"
    PREVENTS = "prevents"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class MemoryUnit:
    """一个原子记忆单元。"""

    id: str
    bank: str                       # 命名空间 (agent_id 或 team_id)
    fact_type: FactType
    text: str
    embedding: list[float] | None = None
    tags: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)  # entity id 列表
    confidence: float = 0.8
    created_at_ms: int = field(default_factory=_now_ms)
    last_accessed_ms: int = field(default_factory=_now_ms)
    consolidated_at_ms: int | None = None    # 被 consolidate 处理后写入
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(cls, bank: str, fact_type: FactType, text: str, **kw: Any) -> "MemoryUnit":
        return cls(id=_uid("mu"), bank=bank, fact_type=fact_type, text=text, **kw)


@dataclass
class Entity:
    id: str
    canonical_name: str
    bank: str
    mention_count: int = 1
    first_seen_ms: int = field(default_factory=_now_ms)
    last_seen_ms: int = field(default_factory=_now_ms)
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(cls, bank: str, name: str, **kw: Any) -> "Entity":
        return cls(id=_uid("ent"), bank=bank, canonical_name=name, **kw)


@dataclass
class MemoryLink:
    id: str
    bank: str
    from_id: str
    to_id: str
    link_type: LinkType
    weight: float = 1.0
    created_at_ms: int = field(default_factory=_now_ms)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(cls, bank: str, from_id: str, to_id: str, link_type: LinkType, **kw: Any) -> "MemoryLink":
        return cls(id=_uid("ln"), bank=bank, from_id=from_id, to_id=to_id, link_type=link_type, **kw)


@dataclass
class MentalModel:
    """自动汇总的"主题模型"— 对某个话题/角色的紧凑表达。"""

    id: str
    bank: str
    topic: str
    summary: str
    supporting_units: list[str] = field(default_factory=list)   # MemoryUnit.id
    confidence: float = 0.5
    updated_at_ms: int = field(default_factory=_now_ms)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(cls, bank: str, topic: str, summary: str, **kw: Any) -> "MentalModel":
        return cls(id=_uid("mm"), bank=bank, topic=topic, summary=summary, **kw)


__all__ = [
    "FactType", "LinkType", "MemoryUnit", "Entity", "MemoryLink", "MentalModel",
]
