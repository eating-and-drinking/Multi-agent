"""PlannerEngine — 生成 / 修改 PlanGraph。

参考 AgentCpp::PlannerEngine (include/agent/PlannerEngine.hpp):
  - plan(goal): 一次 LLM 调用生成完整 PlanGraph
  - replan(plan, reason): 接收修订原因 + 上下文摘要, 重新生成

提供两种模式:
  - heuristic_plan: 启发式拆分 (按目标动词数 / 多步骤指示词切), 完全离线
  - llm_plan(goal, llm_fn): 注入一个 async LLM 函数 (signature: str → PlanStep list)

shouldPlan(persona, goal): 决定是否启用 planning (与 AgentCpp 启发式一致):
  - persona.extras.plan_by_default = True → 一定 plan
  - len(goal.objective) > 240 → plan
  - 目标中含 ≥3 个动词 (启发式) → plan
"""
from __future__ import annotations

import re
from typing import Any, Awaitable, Callable

from app.core.agent.goal import Goal
from app.core.agent.persona import PersonaProfile
from app.core.reason.plan import PlanGraph, PlanStep


# 多步指示词 (中英文)
_MULTI_HINTS = (
    "step", "steps", "first", "then", "finally", "after that",
    "首先", "然后", "接下来", "最后", "依次", "分别",
    "再", "之后",
)


def should_plan(persona: PersonaProfile, goal: Goal) -> bool:
    if persona.extras.get("plan_by_default"):
        return True
    text = goal.objective
    if len(text) > 240:
        return True
    if any(h in text.lower() for h in _MULTI_HINTS):
        return True
    # 启发: 动词标志位 (一个粗略指标: 中文逗号 + 动词后缀 / 英文 "and" 数量)
    if text.count(",") + text.count("，") + text.count(" and ") >= 2:
        return True
    return False


# ---------- 启发式 plan ----------


_HEURISTIC_SPLITTERS = re.compile(r"[;；]|然后|接着|接下来|之后|最后|再")


def heuristic_plan(goal: Goal) -> PlanGraph:
    """没有 LLM 时的兜底: 把目标按句号/分号/标志词切 → 每段一步。"""
    obj = goal.objective.strip()
    chunks = [c.strip() for c in _HEURISTIC_SPLITTERS.split(obj) if c.strip()]
    if len(chunks) <= 1:
        # 单段也至少给"理解 → 执行 → 验收"三步
        chunks = [
            f"理解需求: {obj}",
            f"执行核心动作: {obj}",
            f"自检并产出可交付物 (验收 = {', '.join(goal.success_criteria) or '默认'})",
        ]
    steps: list[PlanStep] = []
    prev_id: str | None = None
    for ch in chunks:
        s = PlanStep.new(
            subject=ch,
            blockers=[prev_id] if prev_id else [],
        )
        steps.append(s)
        prev_id = s.id
    return PlanGraph(goal=goal.objective, steps=steps, revision=0)


# ---------- PlannerEngine ----------


LLMPlanFn = Callable[[Goal, PersonaProfile], Awaitable[list[PlanStep]]]
LLMReplanFn = Callable[[PlanGraph, str], Awaitable[list[PlanStep]]]


class PlannerEngine:
    def __init__(
        self,
        *,
        persona: PersonaProfile,
        llm_plan: LLMPlanFn | None = None,
        llm_replan: LLMReplanFn | None = None,
    ) -> None:
        self.persona = persona
        self._llm_plan = llm_plan
        self._llm_replan = llm_replan

    async def plan(self, goal: Goal) -> PlanGraph:
        if self._llm_plan is not None:
            try:
                steps = await self._llm_plan(goal, self.persona)
                if steps:
                    return PlanGraph(goal=goal.objective, steps=steps, revision=0)
            except Exception:
                pass
        return heuristic_plan(goal)

    async def replan(self, plan: PlanGraph | None, reason: str) -> PlanGraph:
        if plan is None:
            return PlanGraph(goal="(unknown)", steps=[], revision=1)
        if self._llm_replan is not None:
            try:
                new_steps = await self._llm_replan(plan, reason)
                if new_steps:
                    plan.replace_steps(new_steps, reason=reason)
                    return plan
            except Exception:
                pass
        # heuristic replan: 把所有 IN_PROGRESS / PENDING 步骤标 SKIPPED, 然后新增一步"重做"
        kept: list[PlanStep] = []
        for s in plan.steps:
            if s.status.value in ("done", "skipped"):
                kept.append(s)
        kept.append(PlanStep.new(subject=f"根据反思重新执行 ({reason})"))
        plan.replace_steps(kept, reason=reason)
        return plan


__all__ = ["PlannerEngine", "should_plan", "heuristic_plan"]
