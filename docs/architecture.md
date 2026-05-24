# 架构总览

通用多智能体框架的设计目标是让"角色定义、记忆、消息总线、推理决策"四块完全解耦,
任何上层业务都可以通过组合这些原语跑起来, 而不需要为每个新场景手写一套节点图。

## 分层

```
应用层 (LangGraph 节点 / FastAPI / CLI / Notebook)
   │
   ▼
core/  通用多智能体框架
   ├── agent/      Persona · Goal · Tool · BaseAgent · GeneralAgent
   ├── reason/     PlanGraph · Planner · Reflector · MetaController · SelfBelief
   ├── memory/     Working · Engine (BM25 + Embedding + RRF + Rerank + Consolidate)
   ├── bus/        ChannelBus (pub/sub) · Dispatcher · Blackboard
   └── integrations/  anthropic_llm 等 vendor 适配
```

## 概念关系

```
┌──────────────────────────────────────────────────────────────────┐
│                          GeneralAgent                            │
│                                                                  │
│   config: AgentConfig                                            │
│   persona: PersonaProfile      ← 由 PersonaRegistry 提供          │
│   memory:  MemoryEngine        ← 长期, 跨会话                     │
│   working: WorkingMemory       ← 短期, 单次 Goal                  │
│   bus:     ChannelBus          ← 进程内消息总线                   │
│   tools:   ToolRegistry        ← 按 bundle 分组                   │
│                                                                  │
│   planner:    PlannerEngine    ─┐                                │
│   reflector:  Reflector         │  推理层 (reason/), 全部可选     │
│   meta:       MetaController    │                                │
│   llm_step:   LLMStepFn        ─┘  vendor 适配 (integrations/)   │
└──────────────────────────────────────────────────────────────────┘
```

## 主循环

`GeneralAgent.run(goal)` 的循环结构:

```python
async def run(goal):
    1) compose_system_prompt = Persona.system_prompt
                             + Goal.to_prompt_block
                             + Plan.to_markdown
                             + SelfBelief.to_prompt_hint
                             + 相关记忆 (top-k recall)

    2) plan (可选) = PlannerEngine.plan(goal)

    3) for turn in 1..max_steps:
         obs = build_observation(turn, last_action, last_result, ...)

         # 元决策
         if meta:
             decision = meta.decide(obs)
             - Abort/Escalate → break
             - Reflect → reflector.reflect → maybe replan → continue
             - Decompose → planner.replan → continue
             - Act → 继续

         # 周期反思
         if turn % reflect_every == 0:
             ref = reflector.reflect(plan, recent_messages, turn)
             if ref.plan_needs_revision:
                 plan = planner.replan(plan, ref.revision_reason)

         # 单轮 step (LLM 或启发式 fallback)
         action = await run_turn(obs)

         # 工具执行
         if action.tool_name:
             result = await call_tool(action.tool_name, **action.tool_args)

         # 消息发布 + 工作记忆
         if action.say:
             working_memory.add_assistant(action.say)
             bus.publish(channel=agent.id, text=action.say)

         if action.final:
             break

    4) memory.retain([Experience(text=outcome.final_message)])
    5) return RunOutcome
```

## 数据流

```
用户 Goal
   ▼
Goal.to_prompt_block ──┐
Persona.system_prompt ─┼─→  LLM (llm_step)  ──→  Action {thought, tool, say, final}
PlanGraph.to_markdown ─┤                              │
SelfBelief.hint ───────┤                              ▼
相关记忆 (top-k) ───────┘                       Tool.invoke → ToolResult
   ▲                                                 │
   │                                                 ▼
MemoryEngine.recall ←───── Observation ←───── WorkingMemory.add
   │                                                 │
   ▼                                                 ▼
Storage (SQLite/InMemory)                      ChannelBus.publish
   │                                                 │
   ▼                                                 ▼
BM25Index + Embedder                          其它 Agent 订阅 / 黑板
   │
   ▼
Fusion (RRF) + Reranker
```

## 多 Agent 协作模型

三种协作模式可以叠加使用:

1. **直连**: Agent A 在 `tool_result` 里读 Agent B 的 channel
2. **拓扑派活**: `Dispatcher.run_plan([DispatchTask, ...])` 按 `depends_on` 拓扑序并发
3. **黑板共享**: `Blackboard.write(key, value)` 写入共享 bank, 其他 Agent `read(key)` 或订阅

```
┌─────────────┐                ┌─────────────┐
│  Agent A    │                │  Agent B    │
└──────┬──────┘                └──────┬──────┘
       │ publish                      │ publish
       ▼                              ▼
┌────────────────────────────────────────────┐
│         ChannelBus  (pub/sub)              │
│  channel "agent:A"   channel "agent:B"     │
│  channel "blackboard:team-x"               │
└──────┬─────────────────────────────────────┘
       │ subscribe / read
       ▼
┌─────────────┐
│  Agent C    │  (Listener / Coordinator)
└─────────────┘
```

## 训练自由

所有"看起来需要训练"的组件都给了启发式 fallback, 框架可以完全离线运行:

| 组件 | 启发式 fallback | LLM 增强 |
|---|---|---|
| Embedder | `HashEmbedder` (md5 散列 + L2 norm) | `HttpEmbedder` (OpenAI 兼容) |
| FactExtractor | `HeuristicFactExtractor` (句分割 + 资本化短语) | 通过 `IFactExtractor` 接口注入 |
| EntityResolver | Jaccard 字符级相似度 | 同上 |
| Reranker | 0.55·RRF + 0.20·recency + 0.25·temporal | 通过 `Reranker` 接口注入 |
| Planner | 按句切 + 三步模板 | 通过 `llm_plan` 钩子注入 |
| Reflector | 错误信号检测 + 停滞检测 | 通过 `llm_reflect` 钩子注入 |
| Consolidate | cosine ≥ 0.78 聚类 | 通过 LLM consolidate 接口注入 |
| LLM step | 启发式: 跑一个工具 → 模板回复 | `make_anthropic_step()` 等 |

接 LLM 后, 框架行为升级, 但接口与数据结构都不变。
