"""GeneralAgent — 通用多轮 Agent (ReAct + Plan + Reflect)。

主循环结构 (参考 AgentRust::AgentRunner::run + AgentCpp::QueryEngine::runTurn):

    1. compose_system_prompt = Persona.system_prompt + Goal.to_prompt_block + Plan.to_markdown + SelfBeliefHints
    2. plan (可选) = PlannerEngine.plan(goal)
    3. for turn in 1..max_steps:
        a) obs = build_observation(...)
        b) if enable_meta: decision = MetaController.decide(obs)
            - Reflect → reflector.reflect → maybe replan
            - Abort/Escalate → break
            - Decompose → planner.replan
            - Act → 继续
        c) action = await self.run_turn(obs)
        d) 调工具 / 发消息 / 记忆
        e) action.final → 跳出
    4. memory.retain (Experience fact)
    5. 返回 RunOutcome

支持两种 backend:
  - has_llm=False (DEMO 模式): 走启发式 step 函数, 仅做"工具串行 + 模板回复"
  - has_llm=True: 用 LLM 决策每轮 (Action), 这里给一个接口插槽 llm_step,
    具体 Anthropic/DeepSeek 实现由调用方注入 (不要在 core 层硬绑 vendor)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from app.core.agent.base import AgentConfig, Action, BaseAgent, Observation
from app.core.agent.goal import Goal, GoalStatus
from app.core.agent.persona import PersonaProfile
from app.core.agent.tool import ToolRegistry, ToolResult


class StopReason(str, Enum):
    AGENT_FINAL = "agent_final"          # agent 自评完成 (action.final=True)
    MAX_STEPS_REACHED = "max_steps_reached"
    META_ABORT = "meta_abort"            # MetaController 决策放弃
    META_ESCALATE = "meta_escalate"      # MetaController 决策上报
    TOOL_FATAL = "tool_fatal"            # 工具发生不可恢复错误
    NO_LLM_AND_NO_TOOL = "no_llm_and_no_tool"   # 既无 LLM 又没工具可调


@dataclass
class RunOutcome:
    goal: Goal
    stop_reason: StopReason
    turns: int = 0
    final_message: str = ""
    actions: list[Action] = field(default_factory=list)
    tool_calls: list[tuple[str, ToolResult]] = field(default_factory=list)
    plan_revisions: int = 0
    reflections: int = 0
    elapsed_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# 上层注入的 LLM 单步决策器: (system_prompt, history, available_tools) -> Action
LLMStepFn = Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], Awaitable[Action]]


class GeneralAgent(BaseAgent):
    """通用 Agent — ReAct 循环 + 可选 Plan/Reflect/MetaController。"""

    def __init__(
        self,
        *,
        config: AgentConfig,
        persona: PersonaProfile,
        memory: Any = None,
        working_memory: Any = None,
        bus: Any = None,
        tools: ToolRegistry | None = None,
        llm_step: LLMStepFn | None = None,
        planner: Any = None,
        reflector: Any = None,
        meta_controller: Any = None,
    ) -> None:
        super().__init__(
            config=config, persona=persona, memory=memory,
            working_memory=working_memory, bus=bus, tools=tools,
        )
        self.llm_step = llm_step
        self.planner = planner
        self.reflector = reflector
        self.meta = meta_controller

    # ----------------------- 单轮 step -----------------------

    async def run_turn(self, observation: Observation) -> Action:
        """单轮决策: LLM 优先, 没 LLM 走启发式 (尝试调第一个可用工具或终止)。"""
        if self.llm_step is not None:
            sys_prompt = self._compose_system_prompt()
            tools_meta = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in self.available_tools()
            ]
            history = self._history_snapshot()
            try:
                return await self.llm_step(sys_prompt, history, tools_meta)
            except Exception as e:  # noqa: BLE001 — 失败时降级到启发式
                return Action(
                    thought=f"llm_step failed: {e}",
                    say=f"[fallback] LLM 调用失败, 转入启发式: {e}",
                    final=True,
                )

        # 启发式: 第一轮调第一个可用工具 → 第二轮终结
        available = self.available_tools()
        if observation.turn == 1 and available:
            t = available[0]
            return Action(
                thought=f"启发式 → 调用第一个可用工具 {t.name!r}",
                tool_name=t.name,
                tool_args={},
                final=False,
            )
        return Action(
            thought="无 LLM 可用 → 模板回复终结",
            say=self._fallback_say(),
            final=True,
        )

    # ----------------------- 主循环 -----------------------

    async def run(self, goal: Goal) -> RunOutcome:
        start = time.time()
        goal.mark_running()
        outcome = RunOutcome(goal=goal, stop_reason=StopReason.MAX_STEPS_REACHED)
        last_action: Action | None = None
        last_result: ToolResult | None = None

        # 1. 初始 plan (可选)
        if self.config.enable_planner and self.planner is not None:
            try:
                plan = await _maybe_await(self.planner.plan(goal))
                self._plan = plan
            except Exception:
                self._plan = None
        else:
            self._plan = None

        # 2. ReAct 循环
        for turn in range(1, self.config.max_steps + 1):
            obs = Observation(
                turn=turn,
                last_action=last_action,
                last_result=last_result,
                recent_messages=self._recent_messages(),
                has_error=bool(last_result and not last_result.ok),
                progress_signal=outcome.turns / max(self.config.max_steps, 1),
            )

            # 2.a 元决策 (MetaController)
            if self.config.enable_meta and self.meta is not None:
                decision = self.meta.decide(obs)
                act_name = getattr(decision, "action", None)
                act_value = getattr(act_name, "value", act_name)
                if act_value == "abort":
                    outcome.stop_reason = StopReason.META_ABORT
                    break
                if act_value == "escalate":
                    outcome.stop_reason = StopReason.META_ESCALATE
                    break
                if act_value == "reflect" and self.reflector is not None:
                    ref = await _maybe_await(self.reflector.reflect(
                        plan=self._plan,
                        recent_messages=obs.recent_messages,
                        turn=turn,
                    ))
                    outcome.reflections += 1
                    if ref and getattr(ref, "plan_needs_revision", False) and self.planner is not None:
                        self._plan = await _maybe_await(self.planner.replan(
                            self._plan, getattr(ref, "revision_reason", "")
                        ))
                        outcome.plan_revisions += 1
                    continue  # reflect 后进入下一轮 (重新 observe)
                if act_value == "decompose" and self.planner is not None:
                    self._plan = await _maybe_await(self.planner.replan(
                        self._plan, "decompose subtasks"
                    ))
                    outcome.plan_revisions += 1
                    continue

            # 2.b 周期反思 (Reflector, 与 MetaController 解耦)
            if (
                self.reflector is not None
                and self.config.reflect_every > 0
                and turn > 1
                and (turn - 1) % self.config.reflect_every == 0
            ):
                ref = await _maybe_await(self.reflector.reflect(
                    plan=self._plan,
                    recent_messages=obs.recent_messages,
                    turn=turn,
                ))
                outcome.reflections += 1
                if ref and getattr(ref, "plan_needs_revision", False) and self.planner is not None:
                    self._plan = await _maybe_await(self.planner.replan(
                        self._plan, getattr(ref, "revision_reason", "")
                    ))
                    outcome.plan_revisions += 1

            # 2.c 单轮 step
            action = await self.run_turn(obs)
            outcome.actions.append(action)
            outcome.turns = turn
            last_action = action

            # 2.d 执行工具调用
            if action.tool_name:
                result = await self.call_tool(action.tool_name, **action.tool_args)
                last_result = result
                outcome.tool_calls.append((action.tool_name, result))
            else:
                last_result = None

            # 2.e 消息发布 + 工作记忆
            if action.say and self.working_memory is not None:
                self.working_memory.add_assistant(action.say)
            if action.say and self.bus is not None:
                self.publish(channel=self.id, text=action.say, kind="say", turn=turn)

            # 2.f 终止判断
            if action.final:
                outcome.final_message = action.say or ""
                outcome.stop_reason = StopReason.AGENT_FINAL
                break

        # 3. 持久记忆 (Experience: 整次 Goal 的总结)
        if self.memory is not None:
            try:
                from app.core.memory.engine import RetainContent

                self.memory.retain([
                    RetainContent.experience(
                        text=f"[goal={goal.objective}] {outcome.final_message or '(no final)'}",
                        tags=[f"agent:{self.id}", "goal_complete"],
                    )
                ])
            except Exception:
                pass

        goal.mark_succeeded() if outcome.stop_reason == StopReason.AGENT_FINAL else (
            goal.mark_aborted("max_steps_or_abort")
            if outcome.stop_reason in (StopReason.MAX_STEPS_REACHED, StopReason.META_ABORT)
            else goal.mark_failed(outcome.stop_reason.value)
        )
        outcome.elapsed_sec = time.time() - start
        return outcome

    # ----------------------- helpers -----------------------

    def _compose_system_prompt(self) -> str:
        extra: list[str] = []
        if self._plan is not None and hasattr(self._plan, "to_markdown"):
            extra.append(self._plan.to_markdown())
        if self.memory is not None:
            try:
                # 注入近期检索到的"高价值记忆" (top-k by recency)
                hits = self.memory.recall_recent(bank=self.id, k=3)
                if hits:
                    extra.append("## 相关记忆\n" + "\n".join(f"- {h}" for h in hits))
            except Exception:
                pass
        return self.persona.system_prompt(extra_block="\n\n".join(extra))

    def _history_snapshot(self) -> list[dict[str, Any]]:
        if self.working_memory is None:
            return []
        return self.working_memory.as_history()

    def _recent_messages(self) -> list[str]:
        if self.working_memory is None:
            return []
        return self.working_memory.recent_texts(k=6)

    def _fallback_say(self) -> str:
        return (
            f"[{self.persona.display_name} fallback] 当前为 DEMO 模式 (无 LLM), "
            "已根据 persona/goal 给出占位回复, 接入 LLM 后会替换为真实推理结果。"
        )


# ---------- util ----------


async def _maybe_await(value: Any) -> Any:
    """planner/reflector 可同步或异步, 这里统一收口。"""
    if hasattr(value, "__await__"):
        return await value
    return value


__all__ = ["GeneralAgent", "RunOutcome", "StopReason"]
