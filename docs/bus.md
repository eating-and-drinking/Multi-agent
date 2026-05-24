# 调度与通信 (Bus / Dispatcher / Blackboard)

参考 AgentCpp::ChannelBus 与 AgentRust::channels, 提供进程内的消息总线 + 拓扑派活 +
共享黑板, 让多个 Agent 不必互相 import 也能协作。

## ChannelBus — 单例 Pub/Sub 环形缓冲

```python
from app.core import ChannelBus

bus = ChannelBus.instance()

# 任意 sender 写消息
msg_id = bus.publish("ch-1", sender="agent-a", text="hello",
                     payload={"kind": "say", "turn": 1})

# 轮询读 (增量)
new_msgs = bus.read("ch-1", since_id=0)
for m in new_msgs:
    print(m.id, m.epoch_ms, m.sender, m.text, m.payload)

# 列出所有 channel
bus.list_channels()
# → [{"name": "ch-1", "last_id": 1, "buffered": 1}, ...]
```

### 订阅 (asyncio)

```python
async for msg in bus.stream("ch-1", replay_recent=5):
    print(msg.text)
    if msg.text == "stop":
        break
```

`stream()` 是 async generator, 退出循环时自动 unsubscribe。
也可以手动 `subscribe()` 拿 `asyncio.Queue` 自己管理。

### 设计要点

| 特性 | 说明 |
|---|---|
| 单例 | 进程内一个 `ChannelBus.instance()`, 所有 Agent 共享 |
| 单调 id | 每个 channel 独立递增 id, 支持"自上次 since_id 之后的增量读" |
| 环形缓冲 | 默认每 channel 保留最近 256 条, 超出丢最旧 |
| Fan-out | 同 channel 可被多个 subscriber 监听, 互不干扰 |
| 线程安全 | RLock 保护内部结构, publish 同步可用 |
| 队列满 | subscriber queue 满时丢新消息 (与环形缓冲一致, 不阻塞 publisher) |

### channel 命名约定

无强制规范, 推荐:

```
agent:<agent_id>          每个 Agent 自己的 say/event
dispatch:result           Dispatcher 发布的派活结果
blackboard:<bank>         Blackboard 的内部广播
team:<team_id>            团队级广播
goal:<goal_id>            单个目标的事件流
```

## Dispatcher — 拓扑派活

把一组带依赖的 `DispatchTask` 按拓扑序并发执行:

```python
from app.core import Dispatcher, DispatchTask

dispatcher = Dispatcher()

async def writer_runner(payload):
    # 你自己的 Agent 入口
    return {"text": "..."}

async def analyst_runner(payload):
    return {"insight": "..."}

dispatcher.register_agent("writer-1", capability="writing", runner=writer_runner)
dispatcher.register_agent("analyst-1", capability="analysis", runner=analyst_runner)

tasks = [
    DispatchTask(step_id="s1", capability="analysis", agent_id="analyst-1",
                 payload={"objective": "..."}),
    DispatchTask(step_id="s2", capability="writing",  agent_id="writer-1",
                 payload={"objective": "..."},
                 depends_on=["s1"]),    # s2 等 s1 完成
]

results = await dispatcher.run_plan(tasks)
for sid, r in results.items():
    print(sid, r.ok, r.output, r.error)
```

执行逻辑:

1. 找出当前 `depends_on` 全部完成的 task 作为一个"批次"
2. 用 `asyncio.gather` 并发跑这一批
3. 把完成的 task 加入 `completed`, 进入下一批
4. 如果某批为空且仍有 pending task → 死锁, 全部标记失败返回

### 选 runner 的策略

- 指定 `agent_id` → 直接查 agent
- 只给 `capability` → 取该 capability 下注册的第一个 agent (后续可加负载均衡)
- 都找不到 → 返回 `ok=False` + 错误信息, 并 publish 到 `dispatch:result`

## Blackboard — 共享黑板

经典的"黑板模式": 一组 Agent 不点对点 RPC, 而是围绕一个共享数据池协作。

```python
from app.core import Blackboard, MemoryEngine

mem = MemoryEngine.local("./data/mem.db")
bb = Blackboard(memory=mem, bank="bb:campaign-2025q3")

# Agent A 写
bb.write("analyst.insight", "敏感肌选题 CTR 预期 8-12%", sender="analyst-1")

# Agent B 读
print(bb.read("analyst.insight"))

# 跨 key 模糊搜索
for k, v in bb.search("敏感肌", top_k=5):
    print(k, "=", v)

# 订阅黑板的所有写入事件
async for msg in bb.bus.stream(f"blackboard:{bb.bank}"):
    print(msg.payload.get("key"), msg.payload.get("value"))
```

### 实现

Blackboard 是 `SharedMemory bank` + `ChannelBus channel` 的语法糖:

- `write(key, value)` → `MemoryEngine.retain(Observation, tags=[bb_key:<key>])` + `bus.publish(channel="blackboard:<bank>")`
- `read(key)` → 进程内缓存命中则直接返回; miss 则 `MemoryEngine.recall(tags=(bb_key:<key>,))`
- `search(query)` → 跨 key 的模糊检索 (RRF + 重排)

好处:
- 自动持久化, 重启不丢
- 自动可订阅, 别的 Agent 实时看见
- 自动可检索, 不需要的话 key 可以模糊查

## 三种协作模式对比

| 模式 | API | 适用场景 |
|---|---|---|
| **直连消息** | `ChannelBus.publish/read/stream` | Agent 之间显式喊话, 实时 |
| **拓扑派活** | `Dispatcher.run_plan(tasks)` | 有明确依赖的 pipeline (DAG) |
| **共享黑板** | `Blackboard.write/read/search` | 松耦合协作, 黑板 = 真理之源 |

三者可以叠加: 同一组 Agent 既走 Dispatcher 调度流程, 又通过 Blackboard 共享中间产物,
还能用 ChannelBus 互相 say-hello。
