"""调度/通信层 — Channel 总线 + Dispatcher + Blackboard。

参考 AgentCpp::ChannelBus (include/channels/ChannelBus.hpp) +
    AgentRust::channels::mod (src/channels/mod.rs)。

  ChannelBus  — 全局 pub/sub 环形缓冲 (asyncio 友好), 任意 Agent 可写可读
  Dispatcher  — 上层 Goal/PlanStep 拆给 N 个 Agent 并收集结果
  Blackboard  — 多 Agent 共享的"黑板" (基于 SharedMemory bank 的语法糖)
"""
from app.core.bus.channel import ChannelBus, ChannelMessage
from app.core.bus.dispatcher import Dispatcher, DispatchTask
from app.core.bus.blackboard import Blackboard

__all__ = ["ChannelBus", "ChannelMessage", "Dispatcher", "DispatchTask", "Blackboard"]
