# Agent 开发指南

如何在通用框架上构建一个新 Agent。

## Persona — Agent 的"角色画像"

Persona 决定了 system prompt 首段、默认温度、可见的工具组。

### 使用内置 Persona

框架内置 6 个 persona, 覆盖最常见的角色:

| id | 适用场景 | 默认温度 | toolsets |
|---|---|---|---|
| `general` | 通用助理 (默认) | 0.4 | `core` |
| `writer` | 文案 / 内容创作 | 0.7 | `text, image_prompt` |
| `analyst` | 数据分析 / 结论判断 | 0.2 | `text, excel` |
| `researcher` | 调研 / 文献综述 | 0.3 | `text, search` |
| `coder` | 代码生成 / 工程任务 | 0.2 | `text, code` |
| `operator` | 任务拆解 / 派活调度 | 0.3 | `core` |

```python
from app.core import Persona

persona = Persona.from_registry("writer")
print(persona.system_prompt())   # 拼好的 system prompt
```

### 自定义 Persona (代码注册)

```python
from app.core import Persona, PersonaRegistry

PersonaRegistry.instance().register(Persona.custom(
    id="qa_engineer",
    display_name="测试工程师",
    mission="你是一个测试工程师, 给出 happy path / 边界 / 异常 三类用例.",
    style="每类 2-3 条, 标注最值得自动化的一条.",
    toolsets=("text", "code"),
    temperature=0.3,
    extras={"plan_by_default": True},
))
```

### 自定义 Persona (YAML)

```yaml
# backend/personas/qa_engineer.yaml
id: qa_engineer
display_name: 测试工程师
mission: 你是一个测试工程师, 给出 happy path / 边界 / 异常 三类用例.
style: 每类 2-3 条, 标注最值得自动化的一条.
toolsets: [text, code]
temperature: 0.3
extras:
  plan_by_default: true
```

启动时扫描 (在 `app.main.lifespan` 里 / 任何模块加载点调用):

```python
from app.core import PersonaRegistry
PersonaRegistry.instance().load_from_dir("./personas")
```

## Goal — 任务说明书

`Goal` 把"目标 + 验收标准 + 背景 + 截止时间"打包, 渲染到 system prompt:

```python
from datetime import datetime, timedelta
from app.core import Goal

goal = (Goal(objective="给一款敏感肌面膜起 3 个小红书标题")
    .with_criterion("≤22 字 / 含数字 / 含情绪钩子")
    .with_criterion("避免绝对化用词")
    .with_context("目标用户: 25-35 岁女性")
    .with_deadline(datetime.now() + timedelta(hours=2)))

print(goal.to_prompt_block())
```

`with_criterion` 写得越具体, Reflector 越容易判定"是否还要再轮"。

## Tool — Agent 可调用的动作

任何 callable (sync / async) 都能注册成 Tool:

```python
from app.core import Tool, ToolRegistry, ToolResult

def search_web(query: str, k: int = 5) -> dict:
    """Mock 搜索: 实际接入 Bing/Tavily/Brave 等."""
    return {"hits": [f"result {i} for {query}" for i in range(k)]}

ToolRegistry.instance().register(Tool.make(
    name="web_search",
    handler=search_web,
    description="按关键词搜索互联网, 返回最多 k 条结果",
    bundle="search",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer", "default": 5},
        },
        "required": ["query"],
    },
))
```

只有 `persona.toolsets` 包含该 bundle 的 Agent 才能看到这个 tool, 起隔离作用。

工具执行约定:
- 返回 `ToolResult.success(output)` / `ToolResult.failure(error)`
- 任何裸值 / dict 会被自动包成 `ToolResult.success`
- 异常被框架捕获, 转成 `ToolResult.failure(...)`, **不会让主循环崩**

## 组装一个 Agent

最小可跑配置:

```python
from app.core import AgentConfig, GeneralAgent, Persona, Goal

agent = GeneralAgent(
    config=AgentConfig(agent_id="w-1", max_steps=4),
    persona=Persona.from_registry("writer"),
)

import asyncio
outcome = asyncio.run(agent.run(Goal(objective="...").with_criterion("...")))
```

完整带记忆 + 总线 + 推理 + LLM 的配置:

```python
from app.core import (
    AgentConfig, GeneralAgent, Persona, Goal,
    MemoryEngine, ChannelBus, WorkingMemory,
    MetaController, PlannerEngine, Reflector,
)
from app.core.integrations.anthropic_llm import make_anthropic_step

persona = Persona.from_registry("writer")
config = AgentConfig(
    agent_id="w-1",
    model="claude-3-5-sonnet-20241022",
    max_steps=8,
    reflect_every=3,
    enable_planner=True,
    enable_meta=True,
)

agent = GeneralAgent(
    config=config,
    persona=persona,
    memory=MemoryEngine.local("./data/mem.db"),
    working_memory=WorkingMemory(max_size=40),
    bus=ChannelBus.instance(),
    planner=PlannerEngine(persona=persona),
    reflector=Reflector(),
    meta_controller=MetaController(max_steps=config.max_steps),
    llm_step=make_anthropic_step(
        api_key="sk-ant-...", model="claude-3-5-sonnet-20241022",
    ),
)
```

## 自定义 BaseAgent

如果"启发式 + LLM step 拼装"还不够, 可以继承 `BaseAgent` 自己实现 `run` / `run_turn`:

```python
from app.core import BaseAgent, Action, Observation

class VideoEditorAgent(BaseAgent):
    async def run_turn(self, obs: Observation) -> Action:
        # 自定义单轮逻辑: 看 working_memory, 调专门的视频工具
        ...

    async def run(self, goal):
        # 自定义整体循环 (不走 ReAct, 改成固定 pipeline 也行)
        ...
```

继承的好处: 自动获得 persona / memory / bus / tools 这些通用基础, 只需要写业务循环。

## RunOutcome — 跑完之后能拿什么

```python
outcome = await agent.run(goal)

outcome.goal              # 状态流转后的 Goal (succeeded / aborted / failed)
outcome.stop_reason       # StopReason (agent_final / max_steps / meta_abort / ...)
outcome.turns             # 实际跑了多少轮
outcome.final_message     # 最后一条用户可见消息
outcome.actions           # 全部 Action 列表 (含 thought / tool / say)
outcome.tool_calls        # [(tool_name, ToolResult), ...]
outcome.plan_revisions    # plan 被重写过几次
outcome.reflections       # reflect 触发过几次
outcome.elapsed_sec       # 总耗时
```
