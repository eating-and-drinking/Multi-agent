"""Reflector — 反思层。

参考 AgentCpp::Reflector (include/agent/Reflector.hpp):
  - 输入: 当前 PlanGraph + 最近 M 条消息 + 当前 turn
  - 输出: ReflectionResult {plan_needs_revision, revision_reason, propositions[], step_updates[], user_visible_note}
  - 调用方: MetaController.decide() == Reflect, 或 GeneralAgent 周期性触发

提供:
  - heuristic 反思: 检查近期错误信号 / 进度信号, 决定是否需要 revise
  - llm 反思 (注入): 用户给 async function 即可
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from app.core.reason.plan import PlanGraph, PlanStep, PlanStatus


@dataclass
class ReflectionResult:
    plan_needs_revision: bool = False
    revision_reason: str = ""
    propositions: list[str] = field(default_factory=list)
    step_updates: list[tuple[str, PlanStatus]] = field(default_factory=list)
    user_visible_note: str = ""


# 用于启发式: 在最近消息里检测"错误信号"
_ERROR_PATTERNS = re.compile(
    r"\b(error|fail|exception|traceback|timeout|invalid|unauthorized)\b",
    re.IGNORECASE,
)
_STUCK_PATTERNS = ("我不确定", "无法", "找不到", "stuck", "no progress", "loop")


LLMReflectFn = Callable[[PlanGraph | None, list[str], int], Awaitable[ReflectionResult]]


class Reflector:
    def __init__(
        self,
        *,
        llm_reflect: LLMReflectFn | None = None,
        error_window: int = 4,
    ) -> None:
        self._llm_reflect = llm_reflect
        self.error_window = error_window

    async def reflect(
        self,
        plan: PlanGraph | None,
        recent_messages: list[str],
        turn: int,
    ) -> ReflectionResult:
        if self._llm_reflect is not None:
            try:
                return await self._llm_reflect(plan, recent_messages, turn)
            except Exception:
                pass
        return self._heuristic(plan, recent_messages, turn)

    def _heuristic(
        self,
        plan: PlanGraph | None,
        recent_messages: list[str],
        turn: int,
    ) -> ReflectionResult:
        recent = recent_messages[-self.error_window:]
        joined = "\n".join(recent)
        result = ReflectionResult()

        error_hits = bool(_ERROR_PATTERNS.search(joined))
        stuck_hits = any(p in joined for p in _STUCK_PATTERNS)

        # 启发: 错误集中 / 进度停滞 → 建议重规划
        if error_hits or stuck_hits:
            result.plan_needs_revision = True
            if error_hits:
                result.revision_reason = "近期出现错误/异常信号, 建议跳过或拆解失败步骤"
            else:
                result.revision_reason = "进度停滞, 建议把当前步骤拆得更细"
            result.user_visible_note = f"[反思 turn={turn}] {result.revision_reason}"
        else:
            result.user_visible_note = f"[反思 turn={turn}] 暂无修订需要, 继续推进"

        # 把"已完成但状态没更新"的步骤标 DONE (启发)
        if plan is not None:
            for s in plan.steps:
                if s.status == PlanStatus.IN_PROGRESS and turn >= 2:
                    # 简单规则: 上一轮 in_progress 且最近无错误 → 标 DONE
                    if not error_hits:
                        result.step_updates.append((s.id, PlanStatus.DONE))

        # 抽取"自我命题" (启发): 收集最后 1-2 句作为本次复盘观察
        for line in recent[-2:]:
            line = line.strip()
            if 8 <= len(line) <= 200:
                result.propositions.append(line)

        return result


__all__ = ["Reflector", "ReflectionResult"]
