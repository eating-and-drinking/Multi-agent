"""通用多智能体架构 — 最小可运行 demo (零外部依赖, 完全离线)。

跑法::

    cd backend
    python scripts/demo_multi_agent.py

演示 4 件事:
    1) 注册自定义 Persona + 实例化两个 Agent
    2) 跑一个 Goal (writer + analyst 通过 ChannelBus 协作)
    3) Memory: retain → recall → consolidate 全链路
    4) Reason: PlanGraph + Reflector + MetaController 元决策

输出会打印到 stdout, 全部步骤可观察。
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 让脚本可以从 backend/ 直接运行
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from app.core import (  # noqa: E402
    AgentConfig,
    Blackboard,
    ChannelBus,
    Dispatcher,
    DispatchTask,
    GeneralAgent,
    Goal,
    MemoryEngine,
    MetaController,
    Persona,
    PersonaRegistry,
    PlannerEngine,
    RecallQuery,
    Reflector,
    RetainContent,
    SelfBelief,
    Tool,
    ToolRegistry,
    WorkingMemory,
    FactType,
)


# ---------- 1) 注册自定义 Persona ----------------------------------------------

def step1_register_personas() -> None:
    print("=" * 60)
    print("STEP 1: 注册 Persona")
    print("=" * 60)
    reg = PersonaRegistry.instance()
    if not reg.has("xhs_writer"):
        reg.register(Persona.custom(
            id="xhs_writer",
            display_name="小红书爆款撰稿员",
            mission="你是小红书爆款撰稿员, 擅长 3 秒留住读者的钩子标题 + 30 秒完读的种草正文。",
            style="标题 ≤ 22 字含数字/反差/利益点; 正文 200-280 字; 末尾 3 个 hashtag。",
            toolsets=("text",),
            temperature=0.85,
        ))
    if not reg.has("zh_analyst"):
        reg.register(Persona.custom(
            id="zh_analyst",
            display_name="数据分析员",
            mission="你是营销数据分析员, 给出可量化的事实判断。",
            style="结构: 目标 / 关键指标 / 数据 / 结论。",
            toolsets=("text", "excel"),
            temperature=0.2,
        ))
    print(f"  注册完毕, 当前 persona: {reg.list_ids()}")
    print()


# ---------- 2) Memory 全链路演示 ----------------------------------------------

def step2_memory_pipeline() -> MemoryEngine:
    print("=" * 60)
    print("STEP 2: Memory pipeline (retain → recall → consolidate)")
    print("=" * 60)
    mem = MemoryEngine.local()  # in-memory storage

    # 2.1 retain (World fact + Experience)
    mem.retain([
        RetainContent.world(
            text="敏感肌人群在春季更易出现泛红, 推荐含神经酰胺成分的面膜。",
            tags=["skincare", "knowledge"],
        ),
        RetainContent.world(
            text="小红书爆款笔记标题平均长度 18 字, 含 1 个数字或 emoji。",
            tags=["content", "platform"],
        ),
        RetainContent.experience(
            text="上次给 25-35 岁敏感肌用户写的'7 天泛红消退'测评篇 CTR 9.2%。",
            tags=["history", "ctr"],
        ),
    ], bank="team:marketing")

    # 一些 Observation (用于后续 consolidate)
    for i in range(4):
        mem.retain([RetainContent.observation(
            text=f"观察 {i+1}: 用户对'修复'类目关键词点击率 +18% (相似主题).",
            tags=["analytics"],
        )], bank="team:marketing")

    # 2.2 recall
    hits = mem.recall(
        RecallQuery(text="敏感肌 面膜 修复 文案", top_k=4),
        bank="team:marketing",
    )
    print(f"  recall 命中 {len(hits)} 条:")
    for h in hits:
        print(f"    - [{h.unit.fact_type.value}] {h.unit.text[:50]}...  score={h.score:.3f}")

    # 2.3 consolidate
    summary = mem.consolidate(bank="team:marketing", similarity_threshold=0.55)
    print(f"  consolidate 结果: {summary}")

    print()
    return mem


# ---------- 3) ChannelBus + Dispatcher 多 Agent 协作 --------------------------

async def step3_multi_agent(mem: MemoryEngine) -> None:
    print("=" * 60)
    print("STEP 3: 多 Agent 协作 (ChannelBus + Dispatcher + Blackboard)")
    print("=" * 60)

    ChannelBus.reset()
    bus = ChannelBus.instance()
    blackboard = Blackboard(memory=mem, bus=bus, bank="bb:campaign-2025q3")

    # 注册一个简单工具
    tools = ToolRegistry()
    tools.register(Tool.make(
        "lookup_memory",
        handler=lambda topic="content": "找到平台标题平均长度 18 字, 含数字/emoji.",
        description="查询 marketing 共享记忆里的某个主题的近似洞察",
        bundle="text",
    ))

    # 两个 agent: writer + analyst (都用 GeneralAgent + Persona)
    writer = GeneralAgent(
        config=AgentConfig(agent_id="writer-1", max_steps=3, enable_meta=True, enable_planner=False),
        persona=Persona.from_registry("xhs_writer"),
        memory=mem, working_memory=WorkingMemory(),
        bus=bus, tools=tools,
        meta_controller=MetaController(max_steps=3),
    )
    analyst = GeneralAgent(
        config=AgentConfig(agent_id="analyst-1", max_steps=3, enable_meta=True, enable_planner=False),
        persona=Persona.from_registry("zh_analyst"),
        memory=mem, working_memory=WorkingMemory(),
        bus=bus, tools=tools,
        meta_controller=MetaController(max_steps=3),
    )

    # Dispatcher 演示: 拆 2 步, 顺序执行 (analyst 先, writer 依赖 analyst)
    dispatcher = Dispatcher(bus=bus)

    async def analyst_runner(payload):
        goal = Goal(objective=payload["objective"]).with_criterion("给一句可量化结论")
        out = await analyst.run(goal)
        # 把结论写到黑板
        blackboard.write(
            "analyst.insight",
            out.final_message or "(empty)",
            sender="analyst-1",
            tags=["insight"],
        )
        return out

    async def writer_runner(payload):
        # 读黑板里 analyst 的洞察作为上下文
        insight = blackboard.read("analyst.insight") or "(no upstream)"
        goal = Goal(
            objective=payload["objective"],
            context=[f"分析员洞察: {insight}"],
        ).with_criterion("≤22 字标题 + 200-280 字正文 + 3 个 hashtag")
        return await writer.run(goal)

    dispatcher.register_agent("analyst-1", "analysis", analyst_runner)
    dispatcher.register_agent("writer-1", "writing", writer_runner)

    tasks = [
        DispatchTask(
            step_id="s1", capability="analysis", agent_id="analyst-1",
            payload={"objective": "评估'敏感肌+春季泛红'选题的内容机会."},
        ),
        DispatchTask(
            step_id="s2", capability="writing", agent_id="writer-1",
            payload={"objective": "给敏感肌人群写一篇'7 天泛红消退'测评笔记."},
            depends_on=["s1"],
        ),
    ]

    results = await dispatcher.run_plan(tasks)
    for sid, r in results.items():
        print(f"  step {sid}: ok={r.ok}  stop={getattr(r.output, 'stop_reason', '?')}  turns={getattr(r.output, 'turns', '?')}")
        if r.output is not None and getattr(r.output, "final_message", None):
            print(f"    final: {r.output.final_message[:80]}")
        if r.error:
            print(f"    error: {r.error}")

    # 总线总状态
    print(f"  bus channels: {bus.list_channels()}")
    bb_text = blackboard.read('analyst.insight') or '(empty)'
    print(f"  blackboard.analyst.insight = {bb_text[:60]}...")
    print()


# ---------- 4) Reason: Plan + Reflect + MetaController -----------------------

async def step4_reason() -> None:
    print("=" * 60)
    print("STEP 4: Reason 层 (Plan / Reflect / MetaController)")
    print("=" * 60)

    # 4.1 PlannerEngine 启发式 plan
    persona = Persona.from_registry("operator")
    planner = PlannerEngine(persona=persona)
    goal = Goal(objective="先做用户调研, 再设计 3 条 hashtag 方案, 然后选定一条投放并撰写主推文").with_criterion("3 条方案 + 1 推荐 + 推文 ≤ 300 字")
    plan = await planner.plan(goal)
    print("  PlannerEngine.plan:")
    print("  " + plan.to_markdown().replace("\n", "\n  "))

    # 4.2 Reflector (启发式) — 模拟"近期消息含错误"
    reflector = Reflector()
    reflection = await reflector.reflect(
        plan=plan,
        recent_messages=[
            "正在调用 search 工具...",
            "Error: timeout while contacting search API.",
            "我不确定下一步该怎么做.",
        ],
        turn=3,
    )
    print(f"  Reflector: revise={reflection.plan_needs_revision}, reason={reflection.revision_reason}")
    print(f"            note={reflection.user_visible_note}")

    # 4.3 MetaController 多场景决策
    sb = SelfBelief.default()
    meta = MetaController(max_steps=8, self_belief=sb)
    for scenario, obs_kwargs in [
        ("baseline", dict(turn=1, has_error=False, progress_signal=0.1)),
        ("error_streak", dict(turn=4, has_error=True, progress_signal=0.3)),
        ("near_max_low_progress", dict(turn=8, has_error=False, progress_signal=0.4)),
    ]:
        from app.core import Observation
        # 先把"上下文"灌进去: 错误连续多次
        if "error" in scenario:
            for _ in range(3):
                meta.decide(Observation(turn=2, has_error=True, progress_signal=0.2))
        decision = meta.decide(Observation(**obs_kwargs))
        print(f"  MetaController[{scenario}]: action={decision.action.value}  reason={decision.reason}")

    # 4.4 SelfBelief 演示
    sb2 = SelfBelief.default()
    for _ in range(4):
        sb2.observe_success("planning_quality")
    for _ in range(2):
        sb2.observe_failure("tool_use")
    print(f"  SelfBelief: mean={sb2.mean_competence():.3f}  hint={sb2.to_prompt_hint()}")
    print()


# ---------- main ----------

async def main() -> None:
    step1_register_personas()
    mem = step2_memory_pipeline()
    await step3_multi_agent(mem)
    await step4_reason()
    print("=" * 60)
    print("DEMO 完成 — 通用多智能体框架全链路通过.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
