"""通用 Agent 抽象层。

参考 AgentCpp 的 Persona/SelfBelief、AgentRust 的 AgentRunner/Goal，
把"角色定义"、"任务目标"、"工具"、"推理循环"四块解耦。
"""
from app.core.agent.persona import Persona, PersonaProfile, PersonaRegistry
from app.core.agent.goal import Goal, GoalStatus
from app.core.agent.tool import Tool, ToolRegistry, ToolResult
from app.core.agent.base import BaseAgent, AgentConfig, Observation, Action
from app.core.agent.general import GeneralAgent, RunOutcome, StopReason

__all__ = [
    "Persona", "PersonaProfile", "PersonaRegistry",
    "Goal", "GoalStatus",
    "Tool", "ToolRegistry", "ToolResult",
    "BaseAgent", "AgentConfig", "Observation", "Action",
    "GeneralAgent", "RunOutcome", "StopReason",
]
