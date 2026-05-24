# 通用多智能体框架 (General Multi-Agent Framework)

一个**通用、可插拔的多智能体系统**：把"角色定义、记忆、消息总线、推理决策"四块解耦，
任何业务（内容、研究、运维、代码、办公等）都可以通过组合 Persona + Goal + Tool
跑起来。

## 设计参考

核心算法与记忆机制直接参考 sibling 项目：

| 模块 | 参考来源 | 对应实现 |
|---|---|---|
| Agent 抽象 | `AgentCpp::Persona` / `AgentRust::AgentRunner` | `app/core/agent/` |
| 记忆引擎 | `AgentCpp::MemoryEngine` (Bank/Unit/Link/MentalModel + RRF Fusion + Reranker) | `app/core/memory/engine.py` |
| BM25 + 向量 + RRF | `AgentCpp::Fusion::reciprocalRankFusion` / `AgentRust::recall.rs` | `app/core/memory/{bm25,embedder,fusion}.py` |
| 巩固 (Consolidation) | `AgentRust::consolidate.rs` (LLM 决策 + 确定性聚类回退) | `MemoryEngine.consolidate()` |
| 消息总线 | `AgentCpp::ChannelBus` (单调 id + ring buffer) | `app/core/bus/channel.py` |
| PlanGraph + Reflector | `AgentCpp::PlannerEngine` / `AgentCpp::Reflector` | `app/core/reason/{plan,planner,reflector}.py` |
| MetaController | `AgentCpp::MetaController` (Expected Free Energy 启发式近似) | `app/core/reason/meta_controller.py` |
| SelfBelief | `AgentCpp::SelfBelief` (Beta(α,β) 共轭后验) | `app/core/reason/self_belief.py` |

## 架构总览

```
┌─────────────────────────────────────────────────────────────────────────┐
│  应用层 (业务定制 — 可换)                                                │
│   · LangGraph 节点 (graph/)   · FastAPI 路由 (api/)   · CLI / Notebook  │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────────┐
│  app/core/  通用多智能体框架 (不变层)                                    │
│                                                                          │
│   agent/      Persona · Goal · Tool · BaseAgent · GeneralAgent (ReAct)   │
│   reason/     PlanGraph · Planner · Reflector · MetaController · Belief  │
│   memory/     Working · Engine (BM25 + Embedding + RRF + Rerank +        │
│               FactExtractor + EntityResolver + Consolidate)              │
│   bus/        ChannelBus (pub/sub) · Dispatcher · Blackboard             │
│   integrations/   anthropic_llm 等 vendor 适配 (可换)                    │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                       Persona 注册表 (内置 6 个 + YAML 自定义)
                       Tool 注册表 (按 bundle 分组)
                       MemoryEngine 实例 (SQLite or in-memory)
                       ChannelBus 单例 (进程内消息总线)
```

## 仓库结构

```
.
├── backend/                              FastAPI + 通用多智能体后端 (端口 8001)
│   ├── app/
│   │   ├── core/                         通用多智能体框架 (0 业务耦合)
│   │   │   ├── agent/                    Persona / Goal / Tool / BaseAgent / GeneralAgent
│   │   │   ├── memory/                   types · working · storage · bm25 · embedder
│   │   │   │                             · fusion · extractors · engine
│   │   │   ├── bus/                      channel · dispatcher · blackboard
│   │   │   ├── reason/                   plan · planner · reflector · meta_controller · self_belief
│   │   │   └── integrations/             anthropic_llm (vendor 适配可换)
│   │   ├── agents/
│   │   │   └── generic_role.py           通用框架的 role chat 入口 (stream_role_reply_v2)
│   │   ├── capabilities/
│   │   │   ├── routing.py                dispatch_to_capability
│   │   │   └── generic.py                persona-aware capability runner ("T:writer" / "core:operator")
│   │   ├── conductor/                    主编排 (intent / clarify / retrieve / dispatch)
│   │   ├── skills/                       Skill 注册表 + YAML 加载
│   │   ├── api/routes.py                 SSE 端点
│   │   └── ...
│   ├── scripts/
│   │   ├── demo_multi_agent.py           通用框架最小可运行 demo
│   │   └── smoke_test.py
│   └── skills/                           内置 skill YAML 定义
└── frontend/                             Next.js 16 前端 (端口 3000, 可选)
```

| 子项目 | 技术栈 | 默认端口 | 启动方式 |
|---|---|---|---|
| `backend/` | Python 3.10+ · FastAPI · LangGraph · uv (可选) | **8001** | `cd backend && uv sync --extra dev && uv run uvicorn app.main:app --port 8001` |
| `frontend/` | Node 20+ · Next.js 16 · pnpm | **3000** | `cd frontend && pnpm install && pnpm dev` |

## 30 秒上手

```python
from app.core import (
    AgentConfig, GeneralAgent, Persona, Goal,
    MemoryEngine, ChannelBus, WorkingMemory,
    MetaController, PlannerEngine, Reflector,
)

# 1. 选一个 Persona (内置: general / writer / analyst / researcher / coder / operator)
persona = Persona.from_registry("writer")

# 2. 起一个 Agent (Memory + Bus + Reason 全套)
agent = GeneralAgent(
    config=AgentConfig(agent_id="w-1", max_steps=6, reflect_every=3),
    persona=persona,
    memory=MemoryEngine.local("./data/mem.db"),
    working_memory=WorkingMemory(),
    bus=ChannelBus.instance(),
    planner=PlannerEngine(persona=persona),
    reflector=Reflector(),
    meta_controller=MetaController(max_steps=6),
    # llm_step=make_anthropic_step(api_key=..., model=...)  # 可选, 无 LLM 自动 fallback
)

# 3. 给一个 Goal 跑
import asyncio
outcome = asyncio.run(agent.run(Goal(
    objective="给一款敏感肌面膜起 3 个小红书标题",
).with_criterion("≤22 字 / 含数字 / 含情绪钩子")))

print(outcome.final_message, outcome.turns, outcome.stop_reason.value)
```

## 跑通用 demo

```bash
cd backend
python scripts/demo_multi_agent.py
```

会演示 4 件事：

1. **Persona 注册** — 内置 6 个 + 自定义 2 个
2. **Memory pipeline** — retain (含事实抽取 + 实体链接) → recall (BM25 + 向量 RRF 融合 + 启发式重排) → consolidate (相似 Observation 聚类成 Experience)
3. **多 Agent 协作** — analyst-1 + writer-1 通过 Dispatcher 拓扑序执行, ChannelBus 跨 agent 通信, Blackboard 共享黑板
4. **Reason 决策** — PlannerEngine 拆 plan / Reflector 自动反思 / MetaController 三种场景 (act / reflect / abort) / SelfBelief 维度更新

完全离线运行, 不依赖 ANTHROPIC_API_KEY (走 GeneralAgent 内置启发式 fallback)。

## 自定义 Persona

```yaml
# backend/personas/copywriter.yaml  (启动时 PersonaRegistry.load_from_dir 扫描)
id: copywriter
display_name: 资深文案
mission: 你是一个 10 年经验的资深品牌文案, 擅长把功能价值翻译成情感故事.
style: 输出含 1 个钩子标题 + 3 段正文 (每段 ≤ 80 字) + 1 个 CTA.
toolsets: [text, image_prompt]
temperature: 0.7
extras:
  plan_by_default: false
```

## Capability key 约定

任意 capability key 由"能力域 + persona"组成：

```
"T:writer"          通用 Agent + writer persona
"T:analyst"         通用 Agent + analyst persona
"core:operator"     通用 Agent + operator persona
"research:researcher"
```

只要在 skill YAML 里写 `agent: "T:writer"`, 主编排会自动用通用框架跑这一步,
无需为新角色单写 capability 文件。
