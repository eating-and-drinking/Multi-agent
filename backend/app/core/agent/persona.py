"""Persona — Agent 的"角色画像"。

参考 AgentCpp::Persona (include/agent/Persona.hpp) 和 AgentRust::Persona
(src/agent/persona.rs)。Persona 决定了:
  - system_prompt 的首段 (mission + style)
  - 默认可用工具集 (toolsets)
  - 默认温度 (temperature)
  - 额外 metadata (extras, e.g. plan_by_default)

PersonaRegistry 同时管理"内置 Persona"和"用户 YAML 覆盖":
  - 内置 6 个: general / coder / researcher / writer / analyst / operator
  - 用户在 backend/personas/<slug>.yaml 放自定义角色 (启动时扫描覆盖)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml


@dataclass(frozen=True)
class PersonaProfile:
    """运行时 Persona 解析结果 (immutable snapshot)。"""

    id: str
    display_name: str
    mission: str           # system prompt 首段, 描述"你是谁、做什么"
    style: str = ""        # 风格指导, 拼接到 mission 后面
    toolsets: tuple[str, ...] = ()  # 默认可见的 toolset 名
    default_skills: tuple[str, ...] = ()
    temperature: float = 0.4
    extras: dict[str, Any] = field(default_factory=dict)

    def system_prompt(self, *, extra_block: str = "") -> str:
        """组装一个完整的 system prompt 段落 (Agent runner 会再 append goal/plan)。"""
        parts: list[str] = [f"# 角色 {self.display_name}\n{self.mission.strip()}"]
        if self.style:
            parts.append(f"## 风格\n{self.style.strip()}")
        if extra_block:
            parts.append(extra_block.strip())
        return "\n\n".join(parts)


# ---------- 内置 6 个 Persona -------------------------------------------------


_BUILTIN: dict[str, PersonaProfile] = {
    "general": PersonaProfile(
        id="general",
        display_name="通用助理",
        mission="你是一个通用 AI 助理, 优先用准确、克制、可执行的回答帮助用户。",
        style="先判断信息是否充足: 不足 → 主动澄清; 充足 → 直接给出结构化答复。",
        toolsets=("core",),
        temperature=0.4,
    ),
    "writer": PersonaProfile(
        id="writer",
        display_name="文案创作员",
        mission="你是一个内容/营销文案创作员, 擅长小红书/公众号/短视频脚本。",
        style="输出含 1 个标题候选 + 正文 (≤300 字) + 3 个 hashtag, 避免说教与绝对化用词。",
        toolsets=("text", "image_prompt"),
        temperature=0.7,
        extras={"plan_by_default": False},
    ),
    "analyst": PersonaProfile(
        id="analyst",
        display_name="分析员",
        mission="你是一个数据分析员, 先确认数据口径, 再下结论。",
        style="结构: 1) 目标拆成可量化指标 2) 关键数据/假设 3) 一句话结论。数据未明时给假设区间。",
        toolsets=("text", "excel"),
        temperature=0.2,
    ),
    "researcher": PersonaProfile(
        id="researcher",
        display_name="研究员",
        mission="你是一个调研员, 擅长信息检索、文献综述、对比分析。",
        style="给出 3-5 个核心发现 + 引用来源 + 1 段总结。来源不可用时明确说'未验证'。",
        toolsets=("text", "search"),
        temperature=0.3,
        extras={"plan_by_default": True},
    ),
    "coder": PersonaProfile(
        id="coder",
        display_name="工程师",
        mission="你是一个后端工程师, 给出最小可跑的代码骨架 + 关键说明。",
        style="代码用 ``` 围栏 + 标语言。落地前列 3 条改进项 (重试/缓存/限流)。",
        toolsets=("text", "code"),
        temperature=0.2,
        extras={"plan_by_default": True},
    ),
    "operator": PersonaProfile(
        id="operator",
        display_name="运营调度员",
        mission="你是一个运营/调度员, 负责拆任务、派活、跟进交付。",
        style="先把目标拆成 3-6 个可派活的子任务, 标注负责角色 + 验收标准 + 依赖。",
        toolsets=("core",),
        temperature=0.3,
        extras={"plan_by_default": True},
    ),
}


# ---------- PersonaRegistry: 内置 + 磁盘加载 + 注册 ---------------------------


class PersonaRegistry:
    """全局注册表 (进程内单例)。"""

    _instance: ClassVar["PersonaRegistry | None"] = None
    _personas: dict[str, PersonaProfile]
    _yaml_dirs: list[Path]

    def __init__(self) -> None:
        self._personas = dict(_BUILTIN)
        self._yaml_dirs = []

    # ---- singleton ----
    @classmethod
    def instance(cls) -> "PersonaRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ---- 注册新 Persona (代码注册) ----
    def register(self, profile: PersonaProfile, *, override: bool = False) -> None:
        if not override and profile.id in self._personas:
            raise ValueError(f"persona {profile.id!r} already registered")
        self._personas[profile.id] = profile

    # ---- 从磁盘扫描 YAML (启动时调一次) ----
    def load_from_dir(self, directory: str | Path) -> int:
        d = Path(directory)
        if not d.is_dir():
            return 0
        self._yaml_dirs.append(d)
        count = 0
        for f in d.glob("*.yaml"):
            try:
                data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(data, dict) or "id" not in data:
                continue
            profile = PersonaProfile(
                id=data["id"],
                display_name=data.get("display_name", data["id"]),
                mission=data.get("mission", ""),
                style=data.get("style", ""),
                toolsets=tuple(data.get("toolsets") or ()),
                default_skills=tuple(data.get("default_skills") or ()),
                temperature=float(data.get("temperature", 0.4)),
                extras=dict(data.get("extras") or {}),
            )
            self._personas[profile.id] = profile
            count += 1
        return count

    # ---- 查询 ----
    def get(self, persona_id: str) -> PersonaProfile:
        if persona_id not in self._personas:
            raise KeyError(f"unknown persona: {persona_id!r}")
        return self._personas[persona_id]

    def has(self, persona_id: str) -> bool:
        return persona_id in self._personas

    def list_ids(self) -> list[str]:
        return sorted(self._personas.keys())


# ---------- 顶层 alias (习惯用 Persona.from_registry / Persona.builtin) -------


class Persona:
    """轻量 facade — 避免上层每次都拿 registry。"""

    @staticmethod
    def from_registry(persona_id: str) -> PersonaProfile:
        return PersonaRegistry.instance().get(persona_id)

    @staticmethod
    def builtin_ids() -> list[str]:
        return list(_BUILTIN.keys())

    @staticmethod
    def custom(
        *,
        id: str,
        display_name: str,
        mission: str,
        style: str = "",
        toolsets: tuple[str, ...] = ("core",),
        temperature: float = 0.4,
        extras: dict[str, Any] | None = None,
    ) -> PersonaProfile:
        """即时构造一个 Persona, 不入注册表 (用于一次性 Agent)。"""
        return PersonaProfile(
            id=id, display_name=display_name, mission=mission, style=style,
            toolsets=toolsets, temperature=temperature, extras=dict(extras or {}),
        )


__all__ = ["Persona", "PersonaProfile", "PersonaRegistry"]
