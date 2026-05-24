"""Tool 抽象 + 注册表。

参考 AgentCpp::Skill/SkillRegistry 和 AgentRust 的 bundle 机制。
Tool 是 Agent 在 ReAct 循环里可调用的"动作单元", 任何 callable 都可以注册。

设计要点:
  - Tool 仅做"能力", 不绑定具体 Agent (任何 persona 都可声明 toolsets 引用)
  - 同步/异步统一: 注册时声明 is_async, 调度方根据它走不同路径
  - ToolResult 是 universal 结构 (ok / output / error / metadata), 方便 Observation 收集
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, ClassVar


# ---------- ToolResult --------------------------------------------------------


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, output: Any, **meta: Any) -> "ToolResult":
        return cls(ok=True, output=output, metadata=dict(meta))

    @classmethod
    def failure(cls, error: str, **meta: Any) -> "ToolResult":
        return cls(ok=False, error=error, metadata=dict(meta))


# ---------- Tool --------------------------------------------------------------


ToolFn = Callable[..., Any]


@dataclass
class Tool:
    name: str
    description: str
    handler: ToolFn
    bundle: str = "core"            # 工具组 (persona.toolsets 引用这里)
    input_schema: dict[str, Any] = field(default_factory=dict)  # JSON Schema (可选)
    is_async: bool = False

    @classmethod
    def make(
        cls,
        name: str,
        handler: ToolFn,
        *,
        description: str = "",
        bundle: str = "core",
        input_schema: dict[str, Any] | None = None,
    ) -> "Tool":
        return cls(
            name=name,
            description=description or (handler.__doc__ or "").strip(),
            handler=handler,
            bundle=bundle,
            input_schema=dict(input_schema or {}),
            is_async=inspect.iscoroutinefunction(handler),
        )

    async def invoke(self, **kwargs: Any) -> ToolResult:
        try:
            if self.is_async:
                out = await self.handler(**kwargs)
            else:
                # 同步函数也放到 thread 里跑, 不阻塞事件循环
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(None, lambda: self.handler(**kwargs))
            if isinstance(out, ToolResult):
                return out
            return ToolResult.success(out)
        except Exception as e:  # noqa: BLE001  统一收口
            return ToolResult.failure(f"{type(e).__name__}: {e}")


# ---------- ToolRegistry ------------------------------------------------------


class ToolRegistry:
    _instance: ClassVar["ToolRegistry | None"] = None
    _tools: dict[str, Tool]

    def __init__(self) -> None:
        self._tools = {}

    @classmethod
    def instance(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, tool: Tool, *, override: bool = False) -> None:
        if not override and tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def register_callable(
        self,
        name: str,
        handler: ToolFn,
        *,
        description: str = "",
        bundle: str = "core",
        input_schema: dict[str, Any] | None = None,
        override: bool = False,
    ) -> Tool:
        tool = Tool.make(
            name, handler,
            description=description, bundle=bundle, input_schema=input_schema,
        )
        self.register(tool, override=override)
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name!r}")
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    # 按 bundle 过滤 (供 Persona.toolsets 用)
    def by_bundles(self, bundles: tuple[str, ...] | list[str]) -> list[Tool]:
        wanted = set(bundles)
        if not wanted:
            return list(self._tools.values())
        return [t for t in self._tools.values() if t.bundle in wanted]

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def reset(self) -> None:
        """测试用 — 清空注册表。"""
        self._tools.clear()


__all__ = ["Tool", "ToolRegistry", "ToolResult"]
