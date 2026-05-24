"""MetaController — Expected Free Energy 元决策机 (启发式 EFE 近似)。

参考 AgentCpp::MetaController (include/agent/MetaController.hpp + src/agent/MetaController.cpp)。

思路:
  每个 turn 给定 IterationObservation, 计算 5 个候选 action 的"自由能"得分,
  最小者被选中。完整 EFE 公式:

      F(a) = c(a) − E_b[U(a)] − γ · I(a; θ | s)

  其中:
      c(a)   = 该 action 的代价 (token / latency 估值)
      U(a)   = 该 action 完成目标的期望效用 (self-belief)
      I(a;θ|s) = 信息增益 (该 action 能减少多少不确定性)
      γ      = 探索系数

本实现做轻量近似 (无需训练):
  - 用 turn / 错误信号 / 进度信号 / self_belief 等启发式给每个 action 打分
  - 阈值化结果: 错误集中 → reflect; 进度卡死 → decompose; 接近 max_steps → abort; 否则 act
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.core.agent.base import Observation
from app.core.reason.self_belief import SelfBelief


class MetaAction(str, Enum):
    ACT = "act"               # 直接执行下一步动作
    REFLECT = "reflect"       # 调反思器
    DECOMPOSE = "decompose"   # 让 planner 把当前步骤拆得更细
    ESCALATE = "escalate"     # 上报给用户/上级 (无法解决)
    ABORT = "abort"           # 放弃 (代价过高 / 反复失败)


@dataclass
class MetaDecision:
    action: MetaAction
    reason: str = ""
    injected_hint: str = ""   # 可选: 让上层把这段塞回 system prompt


@dataclass
class IterationObservation:
    """与 BaseAgent.Observation 重叠 — 这里是 MetaController 的视角投影。"""

    turn: int
    max_steps: int
    has_error: bool
    progress_signal: float
    recent_errors_count: int = 0
    recent_repetitions_count: int = 0


class MetaController:
    """启发式 EFE 决策机 — 训练自由, 直接可用。"""

    def __init__(
        self,
        *,
        max_steps: int,
        self_belief: SelfBelief | None = None,
        explore_gamma: float = 0.2,
    ) -> None:
        self.max_steps = max_steps
        self.self_belief = self_belief or SelfBelief.default()
        self.gamma = explore_gamma
        # 内部计数器 (用于追踪近期 error/repetition)
        self._error_streak: int = 0
        self._last_action_text: str = ""
        self._repeat_streak: int = 0

    # ---- 与 BaseAgent.Observation 适配 ----

    def observe_from_base(self, obs: Observation) -> IterationObservation:
        last_say = (obs.last_action.say or "") if obs.last_action else ""
        if obs.has_error:
            self._error_streak += 1
        else:
            self._error_streak = max(0, self._error_streak - 1)
        if last_say and last_say == self._last_action_text:
            self._repeat_streak += 1
        else:
            self._repeat_streak = 0
            self._last_action_text = last_say
        return IterationObservation(
            turn=obs.turn,
            max_steps=self.max_steps,
            has_error=obs.has_error,
            progress_signal=obs.progress_signal,
            recent_errors_count=self._error_streak,
            recent_repetitions_count=self._repeat_streak,
        )

    # ---- 主入口 ----

    def decide(self, obs: Observation | IterationObservation) -> MetaDecision:
        if isinstance(obs, Observation):
            it = self.observe_from_base(obs)
        else:
            it = obs

        # 1) 早期: 直接 act, 给探索空间
        if it.turn <= 1 and not it.has_error:
            return MetaDecision(action=MetaAction.ACT, reason="first turn, act baseline")

        # 2) 接近 max_steps + 进度不足 → abort
        if it.turn >= self.max_steps and it.progress_signal < 0.6:
            return MetaDecision(
                action=MetaAction.ABORT,
                reason=f"max_steps reached (turn={it.turn}) with low progress",
            )

        # 3) 连续重复 → decompose
        if it.recent_repetitions_count >= 2:
            return MetaDecision(
                action=MetaAction.DECOMPOSE,
                reason="repeated action detected, decompose current step",
                injected_hint="检测到你重复了相同的动作, 请把当前任务拆得更细。",
            )

        # 4) 错误集中 → reflect
        if it.recent_errors_count >= 2:
            return MetaDecision(
                action=MetaAction.REFLECT,
                reason="multiple recent errors → reflect",
                injected_hint="近期出现多次错误, 暂停执行, 由 Reflector 进行复盘。",
            )

        # 5) Self-belief 太低 → escalate
        avg_belief = self.self_belief.mean_competence()
        if avg_belief < 0.3 and it.turn >= 3:
            return MetaDecision(
                action=MetaAction.ESCALATE,
                reason=f"low self-belief ({avg_belief:.2f}), escalate to user",
            )

        # 6) 默认: 继续 ACT, 加一点探索奖励 (EFE 的 γ·I 项)
        return MetaDecision(
            action=MetaAction.ACT,
            reason=f"act (belief={avg_belief:.2f}, progress={it.progress_signal:.2f})",
        )

    # ---- 反馈钩子 (供外层观察一轮结果后更新) ----

    def observe_outcome(self, *, success: bool, mixed: bool = False) -> None:
        """调用方在 tool/step 完成后通知结果, 更新 self-belief。"""
        if mixed:
            self.self_belief.observe_mixed()
        elif success:
            self.self_belief.observe_success()
        else:
            self.self_belief.observe_failure()


__all__ = [
    "MetaController", "MetaAction", "MetaDecision", "IterationObservation",
]
