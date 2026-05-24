"""Blackboard — 多 Agent 共享黑板 (基于 SharedMemory bank 的语法糖)。

经典的"黑板模式" (Blackboard Pattern):
  - 一组 Agent 围绕一个共享数据池协作 (而非点对点 RPC)
  - 任一 Agent 可以 write/read/subscribe 任意 key

本实现选择"持久 + 可订阅":
  - 底层 = MemoryEngine 的一个共享 bank (默认 "blackboard:default")
  - 同时把每次 write 广播到 ChannelBus 的 "blackboard:{bank}" channel
  - read 默认拉最新值, 也支持检索历史 (走 MemoryEngine 的 recall)
"""
from __future__ import annotations

from typing import Any, Iterable

from app.core.bus.channel import ChannelBus
from app.core.memory.engine import MemoryEngine, RecallQuery, RetainContent
from app.core.memory.types import FactType


class Blackboard:
    def __init__(
        self,
        *,
        memory: MemoryEngine,
        bus: ChannelBus | None = None,
        bank: str = "blackboard:default",
    ) -> None:
        self.memory = memory
        self.bus = bus or ChannelBus.instance()
        self.bank = bank
        self._channel = f"blackboard:{bank}"
        # 简易"最新值"缓存 (key → text), 让 read 不必每次 recall
        self._latest: dict[str, str] = {}

    # ---- 写 ----

    def write(
        self,
        key: str,
        value: str,
        *,
        sender: str,
        tags: Iterable[str] = (),
        fact_type: FactType = FactType.OBSERVATION,
    ) -> str:
        """写一条键值到黑板, 同时广播。返回 MemoryUnit.id 的占位。"""
        all_tags = list(tags) + [f"bb_key:{key}", f"bb_writer:{sender}"]
        self.memory.retain(
            [RetainContent(fact_type=fact_type, text=f"{key} = {value}", tags=all_tags)],
            bank=self.bank,
        )
        self._latest[key] = value
        self.bus.publish(
            self._channel, sender=sender, text=f"{key} = {value}",
            payload={"key": key, "value": value, "tags": all_tags},
        )
        return key

    # ---- 读 ----

    def read(self, key: str) -> str | None:
        if key in self._latest:
            return self._latest[key]
        # cache miss → recall
        hits = self.memory.recall(
            RecallQuery(text=key, top_k=5, tags=(f"bb_key:{key}",)),
            bank=self.bank,
        )
        if not hits:
            return None
        # 取最新
        hits.sort(key=lambda r: r.unit.created_at_ms, reverse=True)
        first = hits[0].unit.text
        if " = " in first:
            value = first.split(" = ", 1)[1]
            self._latest[key] = value
            return value
        return first

    # ---- 搜索 (跨 key) ----

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[str, str]]:
        """模糊搜索黑板内容, 返回 [(key, value)]."""
        hits = self.memory.recall(RecallQuery(text=query, top_k=top_k), bank=self.bank)
        out: list[tuple[str, str]] = []
        for r in hits:
            text = r.unit.text
            if " = " in text:
                k, v = text.split(" = ", 1)
                out.append((k, v))
            else:
                out.append(("?", text))
        return out

    # ---- 订阅 ----

    def subscribe(self, *, replay_recent: int = 0):
        return self.bus.subscribe(self._channel, replay_recent=replay_recent)


__all__ = ["Blackboard"]
