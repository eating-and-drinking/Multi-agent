"""PlanGraph + PlanStep — Agent 的"任务计划"数据结构。

完全对齐 AgentCpp::PlanGraph (include/agent/PlanGraph.hpp):

    PlanStep = {id, subject, acceptance, tool_hints, blockers, status}
    PlanGraph = {goal, steps, revision}

提供:
  - next_runnable(): 找下一个 blockers 全部 Done 的 Pending 步骤
  - to_markdown(): 渲染成可注入 system prompt 的 markdown 列表
  - mark / update / replace: 流转状态
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class PlanStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


def _sid() -> str:
    return f"s_{uuid.uuid4().hex[:8]}"


@dataclass
class PlanStep:
    id: str
    subject: str                          # 这一步做什么
    acceptance: str = ""                  # 验收标准 (口语描述即可)
    tool_hints: list[str] = field(default_factory=list)  # 建议的工具
    blockers: list[str] = field(default_factory=list)    # 依赖的其它 step id
    status: PlanStatus = PlanStatus.PENDING
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(cls, subject: str, **kw: Any) -> "PlanStep":
        return cls(id=_sid(), subject=subject, **kw)


@dataclass
class PlanGraph:
    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    revision: int = 0

    # ---- 查询 ----
    def by_id(self, step_id: str) -> PlanStep | None:
        for s in self.steps:
            if s.id == step_id:
                return s
        return None

    def next_runnable(self) -> PlanStep | None:
        for s in self.steps:
            if s.status != PlanStatus.PENDING:
                continue
            if all(self._is_done(b) for b in s.blockers):
                return s
        return None

    def _is_done(self, step_id: str) -> bool:
        s = self.by_id(step_id)
        return s is not None and s.status == PlanStatus.DONE

    def is_complete(self) -> bool:
        if not self.steps:
            return False
        return all(s.status in (PlanStatus.DONE, PlanStatus.SKIPPED) for s in self.steps)

    def has_failure(self) -> bool:
        return any(s.status == PlanStatus.FAILED for s in self.steps)

    # ---- 修改 ----
    def add(self, step: PlanStep) -> str:
        self.steps.append(step)
        return step.id

    def mark(self, step_id: str, status: PlanStatus, *, note: str = "") -> None:
        s = self.by_id(step_id)
        if s is None:
            return
        s.status = status
        if note:
            s.notes = (s.notes + "\n" + note).strip() if s.notes else note

    def replace_steps(self, steps: Iterable[PlanStep], *, reason: str = "") -> None:
        self.steps = list(steps)
        self.revision += 1
        if reason:
            # 在第一个 step.notes 中追加修订原因
            if self.steps:
                self.steps[0].notes = (
                    self.steps[0].notes + f"\n[rev={self.revision}] {reason}"
                ).strip()

    # ---- 渲染 ----
    def to_markdown(self) -> str:
        if not self.steps:
            return f"## 计划\n(目标: {self.goal} — 暂无具体步骤)"
        lines = [f"## 计划 (rev {self.revision})", f"目标: {self.goal}", ""]
        for i, s in enumerate(self.steps, 1):
            mark = {
                PlanStatus.PENDING: "[ ]",
                PlanStatus.IN_PROGRESS: "[~]",
                PlanStatus.DONE: "[x]",
                PlanStatus.SKIPPED: "[-]",
                PlanStatus.FAILED: "[!]",
            }[s.status]
            line = f"{i}. {mark} {s.subject}"
            if s.acceptance:
                line += f" — 验收: {s.acceptance}"
            if s.tool_hints:
                line += f" (工具: {', '.join(s.tool_hints)})"
            if s.blockers:
                line += f" (依赖: {', '.join(s.blockers)})"
            lines.append(line)
            if s.notes:
                for n in s.notes.splitlines():
                    lines.append(f"   · {n}")
        return "\n".join(lines)


__all__ = ["PlanStep", "PlanGraph", "PlanStatus"]
