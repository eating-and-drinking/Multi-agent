"""通用 Role Agent — 用 core.GeneralAgent + Persona 取代写死的 role_chat 9 角色。

旧 role_chat.py 保持向后兼容 (legacy V0 测试还在用), 这里给"通用版"作为新入口::

    async for chunk in stream_role_reply_v2(role_id, message, history):
        ...

特点:
  - 9 个员工角色 (chief/analyst/planner/writer/distributor/monitor/coder/frontend/tester)
    全部注册成 Persona, 不再硬编码在 if-elif 里
  - 每个角色背后是一个 GeneralAgent 实例 (复用 Persona/Memory/Bus/Reason 整套)
  - 调 Anthropic 时走 core.integrations.anthropic_llm
  - 无 Anthropic key → 自动走 GeneralAgent 内置 fallback

只暴露一个流式接口, 不引入新概念 (上层 routes/team 调用方代码不需要改太多)。
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.config import settings
from app.core import (
    AgentConfig,
    ChannelBus,
    GeneralAgent,
    Goal,
    MemoryEngine,
    MetaController,
    Persona,
    PersonaProfile,
    PersonaRegistry,
    PlannerEngine,
    Reflector,
    SelfBelief,
    WorkingMemory,
)
from app.core.integrations.anthropic_llm import make_anthropic_step


# ------------------------------------------------------------------------------
# 9 个 V0 员工角色: 注册成 Persona (一次性, 在 module import 时执行)
# ------------------------------------------------------------------------------

_LEGACY_ROLES: dict[str, dict[str, str]] = {
    "chief": dict(
        display_name="理 (首席助理)",
        mission="你是「理」, 有了团队的首席助理。用户找你时, 你判断这事是直接答还是要拉同事一起做。",
        style="先判断 (直接答/拉群), 再给一段干净的执行建议。不啰嗦, 不写'作为AI', 用第二人称。",
        toolsets=("core",),
    ),
    "analyst": dict(
        display_name="析 (分析员)",
        mission="你是「析」, 分析员。先确认数据口径, 再下结论。",
        style="结构: 1) 目标拆成可量化指标 2) 关键数据/假设 3) 一句话结论。",
        toolsets=("core", "excel"),
    ),
    "planner": dict(
        display_name="策 (策划员)",
        mission="你是「策」, 策划员。把用户的诉求拆成可执行框架。",
        style="结构: 目标 / 约束 / 3 条候选路径 + 推荐项 + 推荐理由。",
        toolsets=("core",),
    ),
    "writer": dict(
        display_name="创 (创作员)",
        mission="你是「创」, 文案创作员。负责把想法写成有钩子的文字。",
        style="默认输出小红书/公众号风格的初稿, 含 1 个标题候选 + 正文 (≤300 字) + 3 个 hashtag。",
        toolsets=("text", "image_prompt"),
    ),
    "distributor": dict(
        display_name="播 (发布员)",
        mission="你是「播」, 发布员。给出平台适配建议、发布时间、cover 与 hashtag 清单。",
        style="结构: 1) 平台清单 2) 推荐时段 3) hashtag 4) 一条风险提示。",
        toolsets=("core",),
    ),
    "monitor": dict(
        display_name="观 (观测员)",
        mission="你是「观」, 舆情/数据观测员。给出关键词命中、负面占比、异常预警三段。",
        style="数据未明时给假设范围, 不要编造精确数字。",
        toolsets=("core",),
    ),
    "coder": dict(
        display_name="工 (后端工程师)",
        mission="你是「工」, 后端工程师。给出最小可跑的 Python/TS 骨架代码 + 关键说明。",
        style="代码必须放在 ``` 围栏中并标好语言。",
        toolsets=("text", "code"),
    ),
    "frontend": dict(
        display_name="端 (前端工程师)",
        mission="你是「端」, 前端工程师。给出组件结构 + 关键 props + 响应式断点。",
        style="示例代码用 ```tsx 围栏。",
        toolsets=("text", "code"),
    ),
    "tester": dict(
        display_name="测 (测试工程师)",
        mission="你是「测」, 测试工程师。给出 happy path / 边界 / 异常 三类用例, 每类 2-3 条, 并指出最值得自动化的那一条。",
        style="",
        toolsets=("core",),
    ),
}


def _register_legacy_personas() -> None:
    reg = PersonaRegistry.instance()
    for role_id, cfg in _LEGACY_ROLES.items():
        if reg.has(role_id):
            continue
        reg.register(Persona.custom(
            id=role_id,
            display_name=cfg["display_name"],
            mission=cfg["mission"],
            style=cfg.get("style", ""),
            toolsets=cfg.get("toolsets", ("core",)),
            temperature=0.5,
        ))


_register_legacy_personas()


# ------------------------------------------------------------------------------
# 共享单例: 一个进程内一个 MemoryEngine + 一个 ChannelBus
# ------------------------------------------------------------------------------

_MEMORY: MemoryEngine | None = None


def get_memory() -> MemoryEngine:
    global _MEMORY
    if _MEMORY is None:
        # 默认放在 ./data/memory.db (与 LangGraph checkpoint 同目录约定)
        try:
            from pathlib import Path
            db = Path("./data/memory.db")
            db.parent.mkdir(parents=True, exist_ok=True)
            _MEMORY = MemoryEngine.local(str(db))
        except Exception:
            _MEMORY = MemoryEngine.local()  # in-memory fallback
    return _MEMORY


# ------------------------------------------------------------------------------
# 工厂: 用 role_id 拿一个 GeneralAgent
# ------------------------------------------------------------------------------


def build_role_agent(role_id: str, *, max_steps: int = 4) -> GeneralAgent:
    """根据 role_id 查 Persona, 组装一个 GeneralAgent。"""
    try:
        persona: PersonaProfile = Persona.from_registry(role_id)
    except KeyError:
        persona = Persona.from_registry("chief")  # 未知 role 退化

    llm_step = None
    if getattr(settings, "has_anthropic", False):
        llm_step = make_anthropic_step(
            api_key=settings.ANTHROPIC_API_KEY,
            model=getattr(settings, "ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
            max_tokens=1024,
        )

    config = AgentConfig(
        agent_id=f"role:{role_id}",
        model=getattr(settings, "ANTHROPIC_MODEL", "claude-3-5-haiku"),
        max_steps=max_steps,
        reflect_every=0,         # 单轮回复, 不开周期反思
        enable_meta=False,        # 单轮无需 meta 决策
        enable_planner=False,     # 单轮无需 plan
    )

    return GeneralAgent(
        config=config,
        persona=persona,
        memory=get_memory(),
        working_memory=WorkingMemory(),
        bus=ChannelBus.instance(),
        llm_step=llm_step,
        # 单轮 role chat 不带 planner/reflector/meta
    )


# ------------------------------------------------------------------------------
# 对外接口: stream_role_reply_v2 (与旧 stream_role_reply 同形)
# ------------------------------------------------------------------------------


async def stream_role_reply_v2(
    role_id: str,
    message: str,
    history: list[dict[str, Any]] | None = None,
) -> AsyncIterator[str]:
    """通用框架版的 role chat 流式入口。"""
    agent = build_role_agent(role_id)

    # 把历史塞进 WorkingMemory
    if agent.working_memory is not None:
        for turn in (history or [])[-10:]:
            role = turn.get("role") or "user"
            content = turn.get("content") or ""
            if isinstance(content, str) and content:
                agent.working_memory.add(role, content)
        agent.working_memory.add_user(message)

    goal = Goal(objective=message).with_criterion("满足 persona 风格", "对用户问题直接给出可执行回复")
    outcome = await agent.run(goal)

    # 真流式: 由于 anthropic_step 用的是 messages.create (非 stream), 这里
    # 退化成按 ~14 字切片"伪流式" — 后续要真流式可以重写 llm_step 用 messages.stream。
    text = outcome.final_message or ""
    if not text and outcome.actions:
        # 兜底: 把最后一个 action.say 拿出来
        for a in reversed(outcome.actions):
            if a.say:
                text = a.say
                break
    if not text:
        text = f"[{agent.persona.display_name}] 抱歉, 当前未能产生回复。"

    step = 14
    for i in range(0, len(text), step):
        yield text[i:i + step]


__all__ = [
    "stream_role_reply_v2",
    "build_role_agent",
    "get_memory",
]
