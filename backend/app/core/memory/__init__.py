"""分层记忆模块 — 工作记忆 / 个人记忆 / 共享记忆。

参考:
  - AgentCpp::MemoryEngine (Bank/Unit/Link/MentalModel + RRF Fusion + Reranker)
  - AgentRust::MemoryManager (SQLite + FTS5 + 三阶段 retain + consolidate)

分三层::

    WorkingMemory   ── 进程内, 单次 Goal/Session, 直接 list of messages
    PersonalMemory  ── SQLite + BM25 + (可选) 向量, 单 Agent 跨会话持久
    SharedMemory    ── 同上, bank = team_id, 多 Agent 共写共读 (Blackboard 风格)

PersonalMemory 和 SharedMemory 共用 MemoryEngine 实现, 仅 bank 不同。
"""
from app.core.memory.types import (
    FactType, MemoryUnit, MemoryLink, LinkType, Entity, MentalModel,
)
from app.core.memory.engine import (
    MemoryEngine, RetainContent, RecallQuery, ScoredResult,
)
from app.core.memory.working import WorkingMemory

__all__ = [
    "FactType", "MemoryUnit", "MemoryLink", "LinkType", "Entity", "MentalModel",
    "MemoryEngine", "RetainContent", "RecallQuery", "ScoredResult",
    "WorkingMemory",
]
