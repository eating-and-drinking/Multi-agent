"""Goal — Agent 要完成的具体目标 (任务说明书)。

参考 AgentRust::Goal (src/agent/goal.rs):
  - objective: 自然语言任务描述
  - success_criteria: 多条验收标准 (用于停止判定 + 反思)
  - context: 背景信息列表
  - deadline: 截止时间 (可选)
  - status: Pending/Running/Succeeded/Failed
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class GoalStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass
class Goal:
    objective: str
    success_criteria: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    deadline: datetime | None = None
    status: GoalStatus = GoalStatus.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)

    # ---- builder helpers (借鉴 AgentRust) ----
    def with_criterion(self, *criteria: str) -> "Goal":
        self.success_criteria.extend(c for c in criteria if c)
        return self

    def with_context(self, *items: str) -> "Goal":
        self.context.extend(c for c in items if c)
        return self

    def with_deadline(self, dt: datetime) -> "Goal":
        self.deadline = dt
        return self

    # ---- 渲染成 prompt 段落 ----
    def to_prompt_block(self) -> str:
        """供 system_prompt 拼接, 把目标 + 验收标准 + 背景塞给模型。"""
        lines: list[str] = ["## 目标", self.objective.strip()]
        if self.success_criteria:
            lines.append("\n## 验收标准 (满足全部即可结束)")
            for i, c in enumerate(self.success_criteria, 1):
                lines.append(f"{i}. {c}")
        if self.context:
            lines.append("\n## 背景")
            for c in self.context:
                lines.append(f"- {c}")
        if self.deadline:
            lines.append(f"\n## 截止时间: {self.deadline.isoformat()}")
        return "\n".join(lines)

    # ---- 状态流转 ----
    def mark_running(self) -> None:
        self.status = GoalStatus.RUNNING

    def mark_succeeded(self) -> None:
        self.status = GoalStatus.SUCCEEDED

    def mark_failed(self, reason: str = "") -> None:
        self.status = GoalStatus.FAILED
        if reason:
            self.metadata["failure_reason"] = reason

    def mark_aborted(self, reason: str = "") -> None:
        self.status = GoalStatus.ABORTED
        if reason:
            self.metadata["abort_reason"] = reason


__all__ = ["Goal", "GoalStatus"]
