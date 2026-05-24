"""SelfBelief — Beta(α,β) 共轭分布的"自我能力信念"。

参考 AgentCpp::SelfBelief (include/agent/SelfBelief.hpp):
  - 一个 Agent 在多个"竞争力维度"上维持 Beta(α, β) 后验
  - 每次任务结束: observe_success → α += 1; observe_failure → β += 1; mixed → 各加 0.5
  - mean = α / (α + β), variance = (α·β) / ((α+β)^2 · (α+β+1))
  - 用于 MetaController 的 Expected Free Energy 计算 (U(a) 的估值)

仅用 Python 标准库实现, 训练自由。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _BetaDim:
    alpha: float = 1.0      # 先验对称: Beta(1,1) = uniform
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        s = self.alpha + self.beta
        return (self.alpha * self.beta) / (s * s * (s + 1))


@dataclass
class SelfBelief:
    """多维度 Beta 信念向量。"""

    dims: dict[str, _BetaDim] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "SelfBelief":
        return cls(dims={
            "planning_quality": _BetaDim(),
            "tool_use": _BetaDim(),
            "reasoning": _BetaDim(),
            "code_gen": _BetaDim(),
            "communication": _BetaDim(),
        })

    # ---- 更新 ----

    def observe_success(self, dim: str | None = None, *, amount: float = 1.0) -> None:
        if dim is not None:
            self.dims.setdefault(dim, _BetaDim()).alpha += amount
            return
        for d in self.dims.values():
            d.alpha += amount

    def observe_failure(self, dim: str | None = None, *, amount: float = 1.0) -> None:
        if dim is not None:
            self.dims.setdefault(dim, _BetaDim()).beta += amount
            return
        for d in self.dims.values():
            d.beta += amount

    def observe_mixed(self, dim: str | None = None) -> None:
        # mixed: alpha += 0.5, beta += 0.5
        if dim is not None:
            t = self.dims.setdefault(dim, _BetaDim())
            t.alpha += 0.5
            t.beta += 0.5
            return
        for d in self.dims.values():
            d.alpha += 0.5
            d.beta += 0.5

    # ---- 查询 ----

    def mean_competence(self) -> float:
        if not self.dims:
            return 0.5
        return sum(d.mean for d in self.dims.values()) / len(self.dims)

    def confidence(self, dim: str) -> float:
        return self.dims.get(dim, _BetaDim()).mean

    def uncertainty(self, dim: str) -> float:
        return self.dims.get(dim, _BetaDim()).variance ** 0.5

    def to_prompt_hint(self) -> str:
        """渲染成可注入 system prompt 的一行小提示, 让模型知道自己哪方面更弱。"""
        if not self.dims:
            return ""
        ranked = sorted(self.dims.items(), key=lambda kv: kv[1].mean)
        weakest = ranked[0]
        strongest = ranked[-1]
        return (
            f"(自我评估) 当前最弱维度: {weakest[0]}={weakest[1].mean:.2f}, "
            f"最强维度: {strongest[0]}={strongest[1].mean:.2f}"
        )


__all__ = ["SelfBelief"]
