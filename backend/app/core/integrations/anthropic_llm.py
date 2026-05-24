"""Anthropic LLM 适配器 — 把 GeneralAgent 的 llm_step 钩子接到 Claude。

提供:
  make_anthropic_step(*, api_key, model, max_tokens=2048): 返回一个可以传给
    GeneralAgent(llm_step=...) 的 async 函数。

降级: 任何 ImportError / 网络异常都让上层进入 fallback 路径。
"""
from __future__ import annotations

from typing import Any

from app.core.agent.base import Action


def make_anthropic_step(
    *,
    api_key: str,
    model: str = "claude-3-5-sonnet-20241022",
    max_tokens: int = 2048,
    temperature: float | None = None,
):
    """构造一个 LLMStepFn。"""

    async def step(
        system_prompt: str,
        history: list[dict[str, Any]],
        tools_meta: list[dict[str, Any]],
    ) -> Action:
        try:
            import anthropic
        except ImportError:
            return Action(thought="anthropic SDK 未安装", say="[fallback] LLM 不可用", final=True)
        if not api_key:
            return Action(thought="no api key", say="[fallback] 未配置 ANTHROPIC_API_KEY", final=True)

        client = anthropic.AsyncAnthropic(api_key=api_key)

        # 过滤掉 system messages (Anthropic 用 system 参数), 把 tool/assistant/user 整理
        msgs: list[dict[str, Any]] = []
        for m in history:
            role = m.get("role")
            if role == "system":
                continue
            content = m.get("content", "")
            if not isinstance(content, str) or not content:
                continue
            if role == "tool":
                msgs.append({"role": "assistant", "content": f"[tool:{m.get('name','?')}] {content}"})
            else:
                msgs.append({"role": role, "content": content})

        if not msgs:
            msgs.append({"role": "user", "content": "请开始执行。"})

        # 把工具元信息塞进 system prompt (避免依赖 tool_use 协议复杂度)
        tools_block = ""
        if tools_meta:
            tools_block = "\n\n## 可用工具\n" + "\n".join(
                f"- {t['name']}: {t.get('description','')}" for t in tools_meta
            )
            tools_block += (
                "\n\n如需调用工具, 请在回复中以 JSON 行形式给出: "
                '{"tool":"<name>","args":{...}}, 否则直接给出最终答复。'
            )
        sys_prompt = system_prompt + tools_block

        try:
            kwargs: dict[str, Any] = dict(
                model=model, max_tokens=max_tokens, system=sys_prompt, messages=msgs,
            )
            if temperature is not None:
                kwargs["temperature"] = temperature
            resp = await client.messages.create(**kwargs)
            text = ""
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    text += getattr(block, "text", "")
        except Exception as e:  # noqa: BLE001
            return Action(thought=f"anthropic call failed: {e}", say=f"[fallback] {e}", final=True)

        # 朴素地嗅探 JSON 工具调用 (放在最后一行)
        tool_name = None
        tool_args: dict[str, Any] = {}
        say_text = text.strip()
        if say_text:
            lines = say_text.splitlines()
            for line in reversed(lines):
                s = line.strip()
                if s.startswith("{") and s.endswith("}") and '"tool"' in s:
                    try:
                        import json
                        obj = json.loads(s)
                        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                            tool_name = obj["tool"]
                            tool_args = obj.get("args") or {}
                            # 把这行从 say 中去掉
                            say_text = "\n".join(l for l in lines if l.strip() != s).strip()
                            break
                    except Exception:
                        pass

        final = tool_name is None  # 无工具调用 → 视为终结
        return Action(
            thought=f"anthropic step (model={model})",
            tool_name=tool_name, tool_args=tool_args,
            say=say_text or None,
            final=final,
        )

    return step


__all__ = ["make_anthropic_step"]
