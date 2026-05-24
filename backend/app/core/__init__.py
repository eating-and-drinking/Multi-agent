"""通用多智能体框架 (core)
=================================

参考 AgentCpp / AgentRust 实现的"通用 Agent + 记忆 + 总线 + 推理"四件套，
完全独立于现有 LangGraph 5 节点 / V1 conductor 这两套硬编码实现。

分层（自下而上）::

    bus/     ┐  消息总线 (ChannelBus, Dispatcher, Blackboard)
    memory/  ┤  分层记忆 (Working / Personal / Shared) + 检索 (BM25 + Embedding + RRF + Reranker)
    reason/  ┤  推理算法 (PlanGraph, Planner, Reflector, MetaController, ReAct loop)
    agent/   ┘  Agent 抽象 (Persona, Goal, Tool, BaseAgent, GeneralAgent)

任何上层（LangGraph 节点 / FastAPI 路由 / CLI）都可以::

    from app.core import GeneralAgent, Persona, Goal, ChannelBus, MemoryEngine

    agent = GeneralAgent(
        persona=Persona.from_registry("writer"),
        memory=MemoryEngine.local("./.cache/mem.db", bank="writer"),
        bus=ChannelBus.instance(),
    )
    outcome = await agent.run(Goal(objective="给面膜写小红书标题"))

设计原则::

    1. 接口先行 — 任何具体实现都可替换 (Storage / Embedder / Reranker / Planner / LLM)
    2. 训练自由 — 启发式实现保底，可选挂 LLM/Embedding 增强
    3. 单文件可读 — 每个模块 ≤ 250 行，便于读懂参考算法
"""
from __future__ import annotations

from app.core.agent.persona import Persona, PersonaProfile, PersonaRegistry
from app.core.agent.goal import Goal, GoalStatus
from app.core.agent.tool import Tool, ToolRegistry, ToolResult
from app.core.agent.base import BaseAgent, AgentConfig, Observation, Action
from app.core.agent.general import GeneralAgent, RunOutcome, StopReason

from app.core.bus.channel import ChannelBus, ChannelMessage
from app.core.bus.dispatcher import Dispatcher, DispatchTask
from app.core.bus.blackboard import Blackboard

from app.core.memory.types import (
    FactType,
    MemoryUnit,
    MemoryLink,
    LinkType,
    Entity,
    MentalModel,
)
from app.core.memory.engine import (
    MemoryEngine,
    RetainContent,
    RecallQuery,
    ScoredResult,
)
from app.core.memory.working import WorkingMemory

from app.core.reason.plan import PlanStep, PlanGraph, PlanStatus
from app.core.reason.planner import PlannerEngine
from app.core.reason.reflector import Reflector, ReflectionResult
from app.core.reason.meta_controller import (
    MetaController,
    MetaAction,
    MetaDecision,
    IterationObservation,
)
from app.core.reason.self_belief import SelfBelief

__all__ = [
    # agent
    "Persona", "PersonaProfile", "PersonaRegistry",
    "Goal", "GoalStatus",
    "Tool", "ToolRegistry", "ToolResult",
    "BaseAgent", "AgentConfig", "Observation", "Action",
    "GeneralAgent", "RunOutcome", "StopReason",
    # bus
    "ChannelBus", "ChannelMessage", "Dispatcher", "DispatchTask", "Blackboard",
    # memory
    "FactType", "MemoryUnit", "MemoryLink", "LinkType", "Entity", "MentalModel",
    "MemoryEngine", "RetainContent", "RecallQuery", "ScoredResult",
    "WorkingMemory",
    # reason
    "PlanStep", "PlanGraph", "PlanStatus",
    "PlannerEngine", "Reflector", "ReflectionResult",
    "MetaController", "MetaAction", "MetaDecision", "IterationObservation",
    "SelfBelief",
]
