"""WorkingMemory — Agent 的短期工作记忆 (进程内, 单次 Goal/Session)。

参考 AgentCpp 没有 explicit 短期记忆类 (用 message 列表), AgentRust 的
SessionManager 充当短期 buffer。这里抽出一个明确接口, 便于 Agent 在
loop 内只持有"短期"句柄, 长期通过 MemoryEngine 持久化。

特性:
  - 滑动窗口 (默认保留最近 32 条)
  - 自动 epoch_ms 戳
  - to_history(): 转成 OpenAI/Anthropic 风格 [{"role":..., "content":...}]
  - flush_to(memory): 把全量短期内容当作 Observation 写到长期
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from app.core.memory.engine import MemoryEngine


@dataclass
class WorkingMessage:
    role: str          # "user" / "assistant" / "system" / "tool"
    content: str
    epoch_ms: int
    name: str | None = None
    metadata: dict[str, Any] | None = None


class WorkingMemory:
    def __init__(self, *, max_size: int = 32) -> None:
        self._buf: deque[WorkingMessage] = deque(maxlen=max_size)

    # ---- write ----
    def add(self, role: str, content: str, *, name: str | None = None, **meta: Any) -> None:
        self._buf.append(WorkingMessage(
            role=role, content=content, epoch_ms=int(time.time() * 1000),
            name=name, metadata=dict(meta) if meta else None,
        ))

    def add_user(self, content: str, **meta: Any) -> None:
        self.add("user", content, **meta)

    def add_assistant(self, content: str, **meta: Any) -> None:
        self.add("assistant", content, **meta)

    def add_tool(self, content: str, *, name: str, **meta: Any) -> None:
        self.add("tool", content, name=name, **meta)

    def add_system(self, content: str, **meta: Any) -> None:
        self.add("system", content, **meta)

    # ---- read ----
    def as_history(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in self._buf:
            entry: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.name:
                entry["name"] = m.name
            out.append(entry)
        return out

    def recent_texts(self, k: int = 6) -> list[str]:
        result = list(self._buf)[-k:]
        return [m.content for m in result]

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self):
        return iter(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    # ---- flush 到长期记忆 ----
    def flush_to(self, memory: "MemoryEngine", *, bank: str) -> int:
        """把当前短期消息以 Observation 形式写入长期, 返回写入条数。"""
        from app.core.memory.engine import RetainContent
        from app.core.memory.types import FactType

        items = [
            RetainContent(
                fact_type=FactType.OBSERVATION,
                text=f"[{m.role}] {m.content}",
                tags=[f"role:{m.role}"] + ([f"name:{m.name}"] if m.name else []),
            )
            for m in self._buf
            if m.content.strip()
        ]
        if not items:
            return 0
        memory.retain(items, bank=bank)
        return len(items)


__all__ = ["WorkingMemory", "WorkingMessage"]
