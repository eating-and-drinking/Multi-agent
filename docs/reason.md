# 推理层 (Plan / Reflect / Meta / SelfBelief)

参考 AgentCpp 的 PlannerEngine / Reflector / MetaController / SelfBelief, 提供一套
**训练自由**的元决策与计划机制。

## PlanGraph — 任务计划数据结构

```
PlanStep = {id, subject, acceptance, tool_hints, blockers, status, notes, metadata}
PlanGraph = {goal, steps, revision}

PlanStatus: pending / in_progress / done / skipped / failed
```

### 使用

```python
from app.core import PlanStep, PlanGraph, PlanStatus

plan = PlanGraph(goal="...")
s1 = PlanStep.new("收集数据", acceptance="不少于 20 条样本")
s2 = PlanStep.new("初步分析", blockers=[s1.id])
plan.add(s1); plan.add(s2)

plan.mark(s1.id, PlanStatus.IN_PROGRESS)
plan.mark(s1.id, PlanStatus.DONE)

print(plan.next_runnable())   # → s2
print(plan.to_markdown())
print(plan.is_complete())     # False
```

`next_runnable()` 找下一个 `blockers` 全部 DONE 的 PENDING 步骤;
`to_markdown()` 渲染成可注入 system prompt 的 checklist。

## PlannerEngine — 生成 / 修订计划

```python
from app.core import PlannerEngine, Persona, Goal

planner = PlannerEngine(persona=Persona.from_registry("operator"))
plan = await planner.plan(Goal(objective="先调研, 再做 3 个方案, 选一个落地"))
# → 启发式按句切, 自动加 blockers 形成链

plan = await planner.replan(plan, reason="第二步失败了, 改成两步走")
# → 启发式: 把所有未完成步骤标 SKIPPED + 新增一步, revision++
```

### 接 LLM

注入 `llm_plan` / `llm_replan` 钩子, 接口签名:

```python
async def my_plan(goal: Goal, persona: PersonaProfile) -> list[PlanStep]: ...
async def my_replan(plan: PlanGraph, reason: str) -> list[PlanStep]: ...

planner = PlannerEngine(
    persona=persona,
    llm_plan=my_plan,
    llm_replan=my_replan,
)
```

LLM 任意一处抛异常都会自动回退到启发式实现, **永不让主循环崩**。

### 启动条件

`should_plan(persona, goal)` 启发式判断 (与 AgentCpp 一致):

- `persona.extras.plan_by_default` = True → 一定 plan
- 目标长度 > 240 字符 → plan
- 目标含多步指示词 (`首先 / 然后 / 接下来 / 最后 / first / then / finally` 等) → plan
- 目标含 ≥ 2 个并列连接 (中英逗号 / `and`) → plan

## Reflector — 反思层

```python
from app.core import Reflector

reflector = Reflector(error_window=4)
result = await reflector.reflect(
    plan=plan,
    recent_messages=[
        "正在调用 search 工具...",
        "Error: timeout while contacting search API.",
        "我不确定下一步该怎么做.",
    ],
    turn=3,
)

result.plan_needs_revision    # True
result.revision_reason        # "近期出现错误/异常信号, 建议跳过或拆解失败步骤"
result.propositions           # 提炼到的自我命题 (可推到 SelfModelStore)
result.step_updates           # [(step_id, new_status), ...]
result.user_visible_note      # 给用户可看的小结
```

### 触发时机

1. **MetaController 决策 = Reflect** 时 (错误集中 / 进度卡死)
2. **周期触发** — `GeneralAgent.config.reflect_every` 控制 (默认 4 轮一次)

两者解耦, 都用同一个 `Reflector` 实例。

### 接 LLM

```python
async def my_reflect(plan, recent_messages, turn) -> ReflectionResult: ...
reflector = Reflector(llm_reflect=my_reflect)
```

## MetaController — 元决策机

启发式 EFE (Expected Free Energy) 近似, 决定每轮的"宏动作":

```
MetaAction:
   ACT         直接执行下一步
   REFLECT     调反思器
   DECOMPOSE   让 planner 把当前步拆细
   ESCALATE    上报给用户 (无法解决)
   ABORT       放弃 (代价过高 / 反复失败)
```

### 决策规则

```
1) 第一轮且无错误      → ACT
2) 接近 max_steps 且进度 < 0.6  → ABORT
3) 连续重复同一动作 ≥ 2 次     → DECOMPOSE
4) 连续错误 ≥ 2 次            → REFLECT
5) Self-belief 平均 < 0.3 且 turn ≥ 3 → ESCALATE
6) 否则                       → ACT
```

### 与 SelfBelief 联动

```python
from app.core import MetaController, SelfBelief

meta = MetaController(max_steps=8, self_belief=SelfBelief.default())

# 每完成一个工具/步骤, 通知结果, 自动更新 SelfBelief
meta.observe_outcome(success=True)              # 全维度 alpha+=1
meta.observe_outcome(success=False)             # 全维度 beta+=1
meta.observe_outcome(success=True, mixed=True)  # 半度更新
```

后续决策时, `mean_competence()` 会影响 ESCALATE 触发。

## SelfBelief — 多维度 Beta(α, β) 后验

```python
from app.core import SelfBelief

sb = SelfBelief.default()
# 默认 5 维: planning_quality / tool_use / reasoning / code_gen / communication

sb.observe_success("planning_quality")
sb.observe_failure("tool_use", amount=2.0)
sb.observe_mixed("reasoning")

sb.mean_competence()                # 全维平均
sb.confidence("tool_use")            # 单维均值 (Beta 后验均值)
sb.uncertainty("tool_use")           # 单维 σ (Beta 后验标准差)
sb.to_prompt_hint()
# → "(自我评估) 当前最弱维度: tool_use=0.25, 最强维度: planning_quality=0.83"
```

这一行 hint 会自动拼到 system prompt, 让 LLM 知道"自己哪方面更弱",
间接影响下一轮决策的保守程度。

## 全部接进 GeneralAgent

```python
from app.core import (
    GeneralAgent, AgentConfig, Persona, Goal,
    PlannerEngine, Reflector, MetaController,
)

persona = Persona.from_registry("researcher")
agent = GeneralAgent(
    config=AgentConfig(agent_id="r-1", max_steps=10, reflect_every=3),
    persona=persona,
    planner=PlannerEngine(persona=persona),
    reflector=Reflector(),
    meta_controller=MetaController(max_steps=10),
    # ... memory / bus / llm_step
)

outcome = await agent.run(Goal(objective="..."))
outcome.plan_revisions    # planner.replan 触发次数
outcome.reflections       # reflector.reflect 触发次数
```

## 推理层是可选的

`AgentConfig.enable_planner = False` 或 `enable_meta = False` 可以关掉对应组件;
不传 `planner / reflector / meta_controller` 也能跑, 退化成纯 ReAct 循环。
