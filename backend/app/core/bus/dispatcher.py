"""Dispatcher — 把 Goal/PlanStep 拆到一组 Agent, 并通过 Bus 收集回报。

设计:
  - DispatchTask: 一份"待派活" (step_id + capability + payload + depends_on)
  - Dispatcher.register_agent(agent_id, capability, runner) 登记 Agent 的入口函数
  - Dispatcher.run_plan(plan_steps): 拓扑序执行 (尊重 depends_on), 并发执行无依赖项
  - Dispatcher.shutdown(): 清理订阅

与 ChannelBus 配合:
  - 每个 task 完成后 publish 到 channel "dispatch:result"
  - Agent 之间也可以通过 channel "agent:<id>" 互相留言
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.core.bus.channel import ChannelBus


@dataclass
class DispatchTask:
    step_id: str
    capability: str             # T / I / V / D / 任意自定义角色
    agent_id: str | None = None  # 指定 agent (留空则按 capability 查一个)
    payload: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)


@dataclass
class DispatchResult:
    step_id: str
    ok: bool
    output: Any = None
    error: str | None = None


# Agent 入口函数签名: payload -> Awaitable[Any]
AgentRunner = Callable[[dict[str, Any]], Awaitable[Any]]


class Dispatcher:
    def __init__(self, *, bus: ChannelBus | None = None) -> None:
        self.bus = bus or ChannelBus.instance()
        # agent_id → runner
        self._agents_by_id: dict[str, AgentRunner] = {}
        # capability → [agent_id]
        self._agents_by_cap: dict[str, list[str]] = {}

    # ---- 注册 ----

    def register_agent(
        self,
        agent_id: str,
        capability: str,
        runner: AgentRunner,
    ) -> None:
        self._agents_by_id[agent_id] = runner
        self._agents_by_cap.setdefault(capability, []).append(agent_id)

    def unregister_agent(self, agent_id: str) -> None:
        self._agents_by_id.pop(agent_id, None)
        for cap, ids in list(self._agents_by_cap.items()):
            if agent_id in ids:
                ids.remove(agent_id)
                if not ids:
                    del self._agents_by_cap[cap]

    def list_agents(self) -> dict[str, list[str]]:
        return {cap: list(ids) for cap, ids in self._agents_by_cap.items()}

    # ---- 执行单个 task ----

    async def execute(self, task: DispatchTask) -> DispatchResult:
        runner = self._resolve_runner(task)
        if runner is None:
            err = (
                f"no agent registered for capability={task.capability!r}"
                + (f" / agent_id={task.agent_id!r}" if task.agent_id else "")
            )
            self.bus.publish(
                "dispatch:result", sender="dispatcher", text=err,
                payload={"step_id": task.step_id, "ok": False, "error": err},
            )
            return DispatchResult(step_id=task.step_id, ok=False, error=err)
        try:
            output = await runner(task.payload)
            self.bus.publish(
                "dispatch:result", sender="dispatcher",
                text=f"step {task.step_id} ok",
                payload={"step_id": task.step_id, "ok": True, "output_kind": type(output).__name__},
            )
            return DispatchResult(step_id=task.step_id, ok=True, output=output)
        except Exception as e:  # noqa: BLE001 — dispatcher 永不崩
            self.bus.publish(
                "dispatch:result", sender="dispatcher",
                text=f"step {task.step_id} failed: {e}",
                payload={"step_id": task.step_id, "ok": False, "error": str(e)},
            )
            return DispatchResult(step_id=task.step_id, ok=False, error=str(e))

    # ---- 拓扑序 + 并发 ----

    async def run_plan(self, tasks: list[DispatchTask]) -> dict[str, DispatchResult]:
        """按 depends_on 拓扑批次并发执行。"""
        pending = {t.step_id: t for t in tasks}
        results: dict[str, DispatchResult] = {}
        completed: set[str] = set()

        while pending:
            # 找出当前可执行批次 (依赖全部完成)
            batch = [
                t for t in pending.values()
                if all(dep in completed for dep in t.depends_on)
            ]
            if not batch:
                # 死锁: 还有任务没跑但依赖永远不满足
                for t in pending.values():
                    results[t.step_id] = DispatchResult(
                        step_id=t.step_id, ok=False,
                        error=f"unresolvable deps: {t.depends_on}",
                    )
                break
            # 并发跑
            batch_results = await asyncio.gather(
                *(self.execute(t) for t in batch),
                return_exceptions=False,
            )
            for r in batch_results:
                results[r.step_id] = r
                completed.add(r.step_id)
                pending.pop(r.step_id, None)
        return results

    # ---- helpers ----

    def _resolve_runner(self, task: DispatchTask) -> AgentRunner | None:
        if task.agent_id:
            return self._agents_by_id.get(task.agent_id)
        candidates = self._agents_by_cap.get(task.capability) or []
        if not candidates:
            return None
        # 简单轮询第一个 (后续可加负载均衡)
        return self._agents_by_id.get(candidates[0])


__all__ = ["Dispatcher", "DispatchTask", "DispatchResult", "AgentRunner"]
