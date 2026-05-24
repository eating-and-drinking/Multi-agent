"""BaseAgent — 所有 Agent 的抽象基类。

设计映射:
  AgentCpp::QueryEngine  → BaseAgent.run_turn  (单轮决策 + 执行)
  AgentRust::AgentRunner → GeneralAgent (继承 BaseAgent, 多轮 ReAct 循环)

BaseAgent 只规定接口 + 公共组合 (persona / memory / bus / tools / config),
具体多轮 loop 放在 GeneralAgent (general.py)。这样允许业务自定义:
    class VideoEditorAgent(BaseAgent): ...
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core.agent.goal import Goal
from app.core.agent.persona import PersonaProfile
from app.core.agent.tool import Tool, ToolRegistry, ToolResult

if TYPE_CHECKING:
    from app.core.bus.channel import ChannelBus
    from app.core.memory.engine import MemoryEngine
    from app.core.memory.working import WorkingMemory


# ---------- AgentConfig -------------------------------------------------------


@dataclass
class AgentConfig:
    """Agent 运行级配置 (model / 推理预算 / 反思频率等)。"""

    agent_id: str
    model: str = "claude-3-5-haiku"
    max_steps: int = 12              # 最多 ReAct 轮数
    max_tokens: int = 2048
    temperature: float | None = None  # None → 继承 Persona
    reflect_every: int = 4            # 每 N 轮触发一次 Reflector
    enable_planner: bool = True       # 是否开启 PlannerEngine
    enable_meta: bool = True          # 是否开启 MetaController 决策机
    extras: dict[str, Any] = field(default_factory=dict)


# ---------- Observation / Action ---------------------------------------------


@dataclass
class Observation:
    """一轮推理的输入快照 (供 MetaController 决策)。"""

    turn: int
    last_action: "Action | None" = None
    last_result: ToolResult | None = None
    recent_messages: list[str] = field(default_factory=list)
    has_error: bool = False
    progress_signal: float = 0.0      # 0.0~1.0, 进度自评
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """Agent 决定要做的一件事 — think + (可选) tool call + (可选) message。"""

    thought: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    say: str | None = None        # 给用户/总线的可见输出
    final: bool = False           # 是否本轮终结 (Agent 自评完成)


# ---------- BaseAgent ---------------------------------------------------------


class BaseAgent(ABC):
    """所有 Agent 的基类 — 持有 persona/memory/bus, 但具体循环由子类实现。"""

    def __init__(
        self,
        *,
        config: AgentConfig,
        persona: PersonaProfile,
        memory: "MemoryEngine | None" = None,
        working_memory: "WorkingMemory | None" = None,
        bus: "ChannelBus | None" = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.config = config
        self.persona = persona
        self.memory = memory
        self.working_memory = working_memory
        self.bus = bus
        self._tool_registry = tools or ToolRegistry.instance()

    # ---- 公共能力 ----

    @property
    def id(self) -> str:
        return self.config.agent_id

    @property
    def temperature(self) -> float:
        return self.config.temperature if self.config.temperature is not None else self.persona.temperature

    def available_tools(self) -> list[Tool]:
        return self._tool_registry.by_bundles(self.persona.toolsets)

    async def call_tool(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self._tool_registry.get(name)
        return await tool.invoke(**kwargs)

    # ---- 消息总线发布 (便捷方法) ----

    def publish(self, channel: str, text: str, **payload: Any) -> int | None:
        if self.bus is None:
            return None
        return self.bus.publish(channel, sender=self.id, text=text, payload=payload)

    # ---- 抽象接口 ----

    @abstractmethod
    async def run(self, goal: Goal) -> Any:
        """跑一个完整 Goal — 子类实现具体循环。"""

    @abstractmethod
    async def run_turn(self, observation: Observation) -> Action:
        """跑单轮决策 + 执行 — 子类实现。"""


__all__ = ["BaseAgent", "AgentConfig", "Observation", "Action"]
