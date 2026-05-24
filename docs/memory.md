# 记忆机制

参考 `AgentCpp::MemoryEngine` 与 `AgentRust::MemoryManager`, 实现一套
**分层 + 多路检索 + 可巩固**的记忆引擎。

## 三层记忆

| 层 | 实现 | 生命周期 | 典型用途 |
|---|---|---|---|
| 工作记忆 | `WorkingMemory` | 单次 Goal / Session | 当前对话历史, ReAct 上下文 |
| 个人记忆 | `MemoryEngine(bank="agent:<id>")` | 跨会话, 单 Agent | 经验积累, 个性化 |
| 共享记忆 | `MemoryEngine(bank="team:<id>")` | 跨会话, 跨 Agent | 黑板, 团队共识, 知识库 |

三层共用同一套 `MemoryEngine`, 仅 `bank` 字符串不同。Bank 是命名空间, 检索时按 bank 过滤。

## 数据模型

```
MemoryUnit ── 原子记忆单元
   id, bank, fact_type, text, embedding, tags, entities,
   confidence, created_at_ms, last_accessed_ms,
   consolidated_at_ms, metadata

FactType   ── World / Experience / Observation
LinkType   ── Temporal / Semantic / Entity / Causes / CausedBy / Enables / Prevents

Entity      ── 实体节点 (canonical_name + mention_count + aliases)
MemoryLink  ── 关系边 (from_id → to_id, link_type, weight)
MentalModel ── 主题摘要 (topic + summary + supporting_units)
```

### Fact 三种类型

| FactType | 含义 | 例子 |
|---|---|---|
| `WORLD` | 关于世界的稳定知识 | "敏感肌春季更易出现泛红" |
| `EXPERIENCE` | Agent 自己的经历 | "上次给敏感肌写测评篇 CTR 9.2%" |
| `OBSERVATION` | 临时观测, 待整合 | "用户点击'修复'类目 +18%" |

`consolidate()` 会把高相似度的 Observation 聚类合并成 Experience。

## retain — 写入管道

```python
from app.core import MemoryEngine, RetainContent

mem = MemoryEngine.local("./data/mem.db")

mem.retain([
    RetainContent.world("敏感肌人群在春季更易出现泛红, 推荐含神经酰胺成分的面膜.",
                        tags=["skincare"]),
    RetainContent.experience("上次给 25-35 岁敏感肌用户写的测评篇 CTR 9.2%.",
                             tags=["history", "ctr"]),
    RetainContent.observation("用户对'修复'类目关键词点击率 +18%.",
                              tags=["analytics"]),
], bank="team:marketing")
```

`retain()` 内部做三件事:

1. **嵌入** — `embedder.embed_batch(texts)`, 把每条文本变成向量
2. **实体抽取 + 链接** — `HeuristicFactExtractor.extract_entities` + `HeuristicEntityResolver.resolve` (Jaccard 字符相似度 ≥ 0.62 视作同一实体, mention_count++)
3. **事实拆分** (仅 `WORLD`) — 按句切, 每句作为 Observation 单元, 用 `SEMANTIC` link 指回原单元
4. **持久化** — 写 `MemoryUnit` 到 storage, 更新 BM25 索引

## recall — 多路检索 + RRF + 重排

```python
from app.core import RecallQuery, FactType

hits = mem.recall(
    RecallQuery(
        text="敏感肌 面膜 修复 文案",
        top_k=5,
        fact_types=(FactType.WORLD, FactType.EXPERIENCE),  # 可选过滤
        tags=("skincare",),                                # 可选过滤
    ),
    bank="team:marketing",
)

for h in hits:
    print(h.score, h.unit.fact_type.value, h.unit.text[:60])
```

内部流程:

```
query
  ├─→ BM25Index.search          (top 3·k)  ──┐
  └─→ embedder.embed(query)                  │
        └─→ cosine 暴力扫描       (top 3·k)  ──┤
                                             ▼
                          reciprocal_rank_fusion (k=60)
                                             │
                                             ▼
                       heuristic_rerank (RRF + recency + temporal)
                                             │
                                             ▼
                            fact_type / tags 过滤 + top_k 截断
                                             │
                                             ▼
                                    [ScoredResult, ...]
```

### 检索分数权重

`heuristic_rerank` 默认权重 (与 AgentCpp 一致):

```
final = 0.55 · RRF_normalized
      + 0.20 · recency       (指数衰减, 半衰期 30 天)
      + 0.25 · temporal      (调用方提供, 默认 0)
```

可以传 `weight_rrf / weight_recency / weight_temporal` 调整。

## reflect — 把多条记忆压成洞察

```python
summary = mem.reflect("敏感肌相关营销洞察", bank="team:marketing", top_k=8)
# → 一段 Markdown 文本, 把命中的 unit 按 fact_type 分组列出
```

默认走启发式拼装。要接 LLM 复盘, 可以在外层把 `recall()` 的结果喂给自定义 prompt。

## consolidate — 巩固管线

把未处理的 Observation 用 cosine 聚类 (默认阈值 0.78), 合并成一条 Experience,
并打 `CAUSED_BY` link 指回所有源单元, 给源单元盖 `consolidated_at_ms` 戳。

```python
summary = mem.consolidate(bank="team:marketing", similarity_threshold=0.78)
# {"merged": 4, "created": 1, "clusters": 1}
```

这是 `AgentRust::consolidate::fallback_decision` 的同款思路: 即使没接 LLM,
也能从纯向量相似度里做基本的"长时间记忆压缩"。

## 替换组件

所有接口都可以注入自定义实现:

```python
from app.core import MemoryEngine
from app.core.memory.storage import SqliteStorage
from app.core.memory.embedder import HttpEmbedder

class MyFactExtractor:
    def extract(self, text): return [...]
    def extract_entities(self, text): return [...]

mem = MemoryEngine(
    storage=SqliteStorage("./data/mem.db"),
    embedder=HttpEmbedder(endpoint="https://...", api_key="...", model="text-embedding-3-small"),
    fact_extractor=MyFactExtractor(),
    entity_resolver=YourEntityResolver(),
)
```

Storage / Embedder / FactExtractor / EntityResolver 全部按 Protocol 定义,
鸭子类型注入即可, 无需继承。

## 何时用哪一层

```
┌──────────────────────────────────────────────────────────────────┐
│ 进行中的对话 / 当前任务上下文          → WorkingMemory             │
│ 这个 Agent 自己的经验 / 个性化偏好     → MemoryEngine bank=agent:X │
│ 多个 Agent 都要看到的事实 / 团队共识   → MemoryEngine bank=team:X  │
│ 跨进程 / 跨机器持久                    → SqliteStorage (default)   │
│ 纯进程内 / 测试场景                    → InMemoryStorage           │
└──────────────────────────────────────────────────────────────────┘
```
