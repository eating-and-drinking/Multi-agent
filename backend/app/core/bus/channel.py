"""ChannelBus — 异步友好的 Pub/Sub 消息总线 (单例)。

完全对齐 AgentCpp/AgentRust 设计:
  - publish(channel, sender, text, payload) → 单调递增的 message_id
  - read(channel, since_id) → 增量消息列表 (轮询风格)
  - 每 channel 一个环形缓冲 (默认 256 条最近消息, 超出丢最旧)

为 asyncio 增强:
  - subscribe(channel) 返回一个 asyncio.Queue, 实时推送 (而不是只能轮询)
  - 单 channel 可以同时被多个 subscriber 监听 (fan-out)

线程安全: 用 asyncio.Lock + 普通锁混合保护内部结构 (publish 同步可用)。
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, ClassVar


@dataclass
class ChannelMessage:
    id: int
    epoch_ms: int
    channel: str
    sender: str
    text: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class _ChannelState:
    name: str
    ring_size: int
    last_id: int = 0
    buffer: deque[ChannelMessage] = field(default_factory=deque)
    subscribers: list["asyncio.Queue[ChannelMessage]"] = field(default_factory=list)


class ChannelBus:
    _instance: ClassVar["ChannelBus | None"] = None
    _DEFAULT_RING: int = 256

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._channels: dict[str, _ChannelState] = {}

    @classmethod
    def instance(cls) -> "ChannelBus":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """测试用 — 清空单例。"""
        cls._instance = None

    # ---- 内部 ----

    def _ensure(self, channel: str, *, ring_size: int | None = None) -> _ChannelState:
        with self._lock:
            st = self._channels.get(channel)
            if st is None:
                st = _ChannelState(
                    name=channel,
                    ring_size=ring_size or self._DEFAULT_RING,
                    buffer=deque(maxlen=ring_size or self._DEFAULT_RING),
                )
                self._channels[channel] = st
            return st

    # ---- 写 ----

    def publish(
        self,
        channel: str,
        *,
        sender: str,
        text: str,
        payload: dict[str, Any] | None = None,
    ) -> int:
        with self._lock:
            st = self._ensure(channel)
            st.last_id += 1
            msg = ChannelMessage(
                id=st.last_id,
                epoch_ms=int(time.time() * 1000),
                channel=channel,
                sender=sender,
                text=text,
                payload=dict(payload or {}),
            )
            st.buffer.append(msg)
            # fan-out 给所有订阅者 (非阻塞: 用 put_nowait)
            for q in list(st.subscribers):
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    # 订阅者落后 → 丢这条 (与环形缓冲一致的"丢最新")
                    pass
            return msg.id

    # ---- 读 (轮询) ----

    def read(self, channel: str, since_id: int = 0) -> list[ChannelMessage]:
        with self._lock:
            st = self._channels.get(channel)
            if st is None:
                return []
            return [m for m in st.buffer if m.id > since_id]

    def list_channels(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"name": st.name, "last_id": st.last_id, "buffered": len(st.buffer)}
                for st in self._channels.values()
            ]

    def clear(self, channel: str | None = None) -> None:
        with self._lock:
            if channel is None:
                self._channels.clear()
                return
            self._channels.pop(channel, None)

    # ---- 读 (订阅) ----

    def subscribe(
        self,
        channel: str,
        *,
        replay_recent: int = 0,
        queue_size: int = 256,
    ) -> "asyncio.Queue[ChannelMessage]":
        """订阅一个 channel — 返回一个 asyncio.Queue, 新消息自动 put 进去。

        replay_recent: 订阅时先把 channel 里最近 N 条灌进 queue (供新订阅者补全上下文)
        """
        q: asyncio.Queue[ChannelMessage] = asyncio.Queue(maxsize=queue_size)
        with self._lock:
            st = self._ensure(channel)
            if replay_recent > 0:
                for m in list(st.buffer)[-replay_recent:]:
                    try:
                        q.put_nowait(m)
                    except asyncio.QueueFull:
                        break
            st.subscribers.append(q)
        return q

    def unsubscribe(self, channel: str, q: "asyncio.Queue[ChannelMessage]") -> None:
        with self._lock:
            st = self._channels.get(channel)
            if st is None:
                return
            try:
                st.subscribers.remove(q)
            except ValueError:
                pass

    async def stream(
        self,
        channel: str,
        *,
        replay_recent: int = 0,
    ) -> AsyncIterator[ChannelMessage]:
        """异步迭代器 — for-each 风格订阅。调用方退出循环时记得用 break。"""
        q = self.subscribe(channel, replay_recent=replay_recent)
        try:
            while True:
                yield await q.get()
        finally:
            self.unsubscribe(channel, q)


__all__ = ["ChannelBus", "ChannelMessage"]
