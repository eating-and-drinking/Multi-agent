"""通用 Capability Runner — 任何 persona 都可作为 V1 capability 跑。"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from app.config import settings
from app.core import (
    AgentConfig,
    ChannelBus,
    GeneralAgent,
    Goal,
    MetaController,
    Persona,
    PlannerEngine,
    Reflector,
    WorkingMemory,
)
from app.core.integrations.anthropic_llm import make_anthropic_step
from app.agents.generic_role import get_memory

if TYPE_CHECKING:
    from app.skills.registry import SkillStep
    from app.conductor.intent import Intent


def parse_capability_key(key):
    """Parse 'T:writer' -> ('T', 'writer'); 'T' -> ('T', 'writer')."""
    if ":" in key:
        cap, persona = key.split(":", 1)
        return cap.strip(), persona.strip() or "writer"
    fallback = {"T": "writer", "I": "writer", "V": "writer", "D": "analyst"}
    return key.strip(), fallback.get(key.strip(), "general")


async def run(task, intent, upstream, session_id, *, capability_key=None):
    """General capability runner — run a GeneralAgent and emit V1 events."""
    key = capability_key or task.agent
    capability, persona_id = parse_capability_key(key)
    try:
        persona = Persona.from_registry(persona_id)
    except KeyError:
        persona = Persona.from_registry("general")

    llm_step = None
    if getattr(settings, "has_anthropic", False):
        llm_step = make_anthropic_step(
            api_key=settings.ANTHROPIC_API_KEY,
            model=getattr(settings, "ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
            max_tokens=2048,
        )

    config = AgentConfig(
        agent_id=f"{capability}:{persona_id}:{session_id}",
        model=getattr(settings, "ANTHROPIC_MODEL", "claude-3-5-haiku"),
        max_steps=6,
        reflect_every=3,
        enable_meta=True,
        enable_planner=False,
    )

    agent = GeneralAgent(
        config=config,
        persona=persona,
        memory=get_memory(),
        working_memory=WorkingMemory(),
        bus=ChannelBus.instance(),
        llm_step=llm_step,
        planner=PlannerEngine(persona=persona),
        reflector=Reflector(),
        meta_controller=MetaController(max_steps=config.max_steps),
    )

    outputs = getattr(task, "outputs", None) or []
    expected_artifact = outputs[0] if outputs else "markdown"
    objective_text = (
        getattr(task, "task", "")
        or getattr(task, "prompt_template", "")
        or "complete this step"
    )
    goal = Goal(
        objective=objective_text,
        success_criteria=[
            f"artifact_type: {expected_artifact}",
            f"vertical: {getattr(intent, 'vertical', None) or 'other'}",
            f"subject: {getattr(intent, 'subject', None) or 'unspecified'}",
        ],
        context=[f"upstream {i} type: {type(x).__name__}" for i, x in enumerate(upstream)],
    )

    yield {
        "type": "agent_start",
        "capability": capability,
        "persona": persona_id,
        "task": getattr(task, "task", ""),
    }

    outcome = await agent.run(goal)

    text = outcome.final_message or ""
    if not text:
        for a in reversed(outcome.actions):
            if a.say:
                text = a.say
                break

    if text:
        chunk_size = 16
        for i in range(0, len(text), chunk_size):
            yield {"type": "chunk", "text": text[i:i + chunk_size], "capability": capability}

    yield {
        "type": "artifact",
        "capability": capability,
        "persona": persona_id,
        "artifact_type": expected_artifact,
        "title": getattr(task, "task", "") or f"{persona.display_name} output",
        "content_inline": text,
        "session_id": session_id,
        "metadata": {
            "turns": outcome.turns,
            "stop_reason": outcome.stop_reason.value,
            "plan_revisions": outcome.plan_revisions,
            "reflections": outcome.reflections,
            "elapsed_sec": outcome.elapsed_sec,
        },
    }

    yield {"type": "agent_done", "capability": capability, "persona": persona_id}


__all__ = ["run", "parse_capability_key"]
