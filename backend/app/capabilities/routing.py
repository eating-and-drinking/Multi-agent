"""V1 能力 agent 调度入口 — 两条路径并存。

  legacy 路径 (硬写在 text/image/video/doc.py 里的 4 个 capability):
      capability = "T" / "I" / "V" / "D"   → 走 app/capabilities/{text,image,video,doc}.py

  通用路径 (通过 core 框架 + persona 注入):
      capability = "<key>:<persona>"        → 走 app/capabilities/generic.py
      例如  "T:writer" / "T:analyst" / "core:operator" / "I:researcher"

为什么把 dispatch_to_capability 拆到 routing.py 而不是放在 __init__.py?
因为 __init__.py 里写 `from app.skills.registry import SkillStep` 这种语句会触发
Python 对 `app.capabilities.SkillStep` 的隐式 submodule 查找, 进而把 image.py 等
sibling 模块拉起来 (它们带有重依赖如 aiofiles, 在 DEMO/测试时不该被强制加载)。
把所有真实逻辑放在 routing.py 后, __init__.py 仅做 re-export, 不再触发 submodule 扫描。
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from app.skills.registry import SkillStep
    from app.conductor.intent import Intent


# legacy 硬编码 capability → runner (惰性加载, 避免拖累 generic 路径的 import)
def _legacy_runner(capability: str):
    if capability == "T":
        from app.capabilities import text
        return text.run
    if capability == "I":
        from app.capabilities import image
        return image.run
    if capability == "V":
        from app.capabilities import video
        return video.run
    if capability == "D":
        from app.capabilities import doc
        return doc.run
    return None


async def dispatch_to_capability(
    capability: str,
    task: "SkillStep",
    intent: "Intent",
    upstream: list[Any],
    session_id: str,
) -> AsyncIterator[dict]:
    """两条路径分流: persona-aware key 走 generic, 单字符 key 走 legacy。"""
    from app.capabilities import generic  # 惰性 import

    # 通用路径: "T:writer", "core:operator", "T:custom-id" 等
    if ":" in capability:
        async for ev in generic.run(
            task=task, intent=intent, upstream=upstream,
            session_id=session_id, capability_key=capability,
        ):
            yield ev
        return

    # legacy 路径
    runner = _legacy_runner(capability)
    if runner is None:
        # 未知 key → 自动转用通用 runner + general persona
        async for ev in generic.run(
            task=task, intent=intent, upstream=upstream,
            session_id=session_id, capability_key=f"{capability}:general",
        ):
            yield ev
        return

    async for ev in runner(task=task, intent=intent,
                           upstream=upstream, session_id=session_id):
        yield ev


__all__ = ["dispatch_to_capability"]
