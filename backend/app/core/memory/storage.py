"""MemoryStorage — 抽象存储层 + SQLite/内存两种实现。

  IStorage:  put/get/list/remove for Unit/Entity/Link/MentalModel
  InMemoryStorage:  纯字典 — 默认实现, 零依赖, 适合测试 + 临时进程
  SqliteStorage:  持久化 — 单文件 .db, 包含 4 张表

参考 AgentRust storage.rs (SQLite + FTS5 + JSON 字段)。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Protocol

from app.core.memory.types import Entity, FactType, LinkType, MemoryLink, MemoryUnit, MentalModel


class IStorage(Protocol):
    # Units
    def put_unit(self, unit: MemoryUnit) -> None: ...
    def get_unit(self, unit_id: str) -> MemoryUnit | None: ...
    def list_units(self, bank: str, *, limit: int | None = None) -> list[MemoryUnit]: ...
    def remove_unit(self, unit_id: str) -> None: ...
    # Entities
    def put_entity(self, ent: Entity) -> None: ...
    def list_entities(self, bank: str) -> list[Entity]: ...
    # Links
    def put_link(self, link: MemoryLink) -> None: ...
    def list_links(self, bank: str, *, from_id: str | None = None) -> list[MemoryLink]: ...
    # Mental models
    def put_mental_model(self, mm: MentalModel) -> None: ...
    def list_mental_models(self, bank: str) -> list[MentalModel]: ...


# ---------- InMemory ----------


class InMemoryStorage:
    def __init__(self) -> None:
        self.units: dict[str, MemoryUnit] = {}
        self.entities: dict[str, Entity] = {}
        self.links: dict[str, MemoryLink] = {}
        self.mental_models: dict[str, MentalModel] = {}

    def put_unit(self, unit: MemoryUnit) -> None:
        self.units[unit.id] = unit

    def get_unit(self, unit_id: str) -> MemoryUnit | None:
        return self.units.get(unit_id)

    def list_units(self, bank: str, *, limit: int | None = None) -> list[MemoryUnit]:
        out = [u for u in self.units.values() if u.bank == bank]
        out.sort(key=lambda u: u.created_at_ms, reverse=True)
        return out[: limit or len(out)]

    def remove_unit(self, unit_id: str) -> None:
        self.units.pop(unit_id, None)

    def put_entity(self, ent: Entity) -> None:
        self.entities[ent.id] = ent

    def list_entities(self, bank: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.bank == bank]

    def put_link(self, link: MemoryLink) -> None:
        self.links[link.id] = link

    def list_links(self, bank: str, *, from_id: str | None = None) -> list[MemoryLink]:
        out = [l for l in self.links.values() if l.bank == bank]
        if from_id is not None:
            out = [l for l in out if l.from_id == from_id]
        return out

    def put_mental_model(self, mm: MentalModel) -> None:
        self.mental_models[mm.id] = mm

    def list_mental_models(self, bank: str) -> list[MentalModel]:
        return [m for m in self.mental_models.values() if m.bank == bank]


# ---------- SQLite ----------


_DDL = """
CREATE TABLE IF NOT EXISTS memory_units (
    id TEXT PRIMARY KEY, bank TEXT NOT NULL, fact_type TEXT NOT NULL, text TEXT,
    embedding TEXT, tags TEXT, entities TEXT, confidence REAL,
    created_at_ms INTEGER, last_accessed_ms INTEGER,
    consolidated_at_ms INTEGER, metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_units_bank_created ON memory_units (bank, created_at_ms);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY, bank TEXT NOT NULL, canonical_name TEXT,
    mention_count INTEGER, first_seen_ms INTEGER, last_seen_ms INTEGER,
    aliases TEXT, metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_entities_bank ON entities (bank);

CREATE TABLE IF NOT EXISTS memory_links (
    id TEXT PRIMARY KEY, bank TEXT NOT NULL, from_id TEXT, to_id TEXT,
    link_type TEXT, weight REAL, created_at_ms INTEGER, metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_links_bank_from ON memory_links (bank, from_id);

CREATE TABLE IF NOT EXISTS mental_models (
    id TEXT PRIMARY KEY, bank TEXT NOT NULL, topic TEXT, summary TEXT,
    supporting_units TEXT, confidence REAL, updated_at_ms INTEGER, metadata TEXT
);
"""


class SqliteStorage:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for stmt in _DDL.split(";"):
            s = stmt.strip()
            if s:
                self._conn.execute(s)
        self._conn.commit()

    # ---- units ----
    def put_unit(self, unit: MemoryUnit) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO memory_units VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                unit.id, unit.bank, unit.fact_type.value, unit.text,
                json.dumps(unit.embedding) if unit.embedding else None,
                json.dumps(unit.tags), json.dumps(unit.entities), unit.confidence,
                unit.created_at_ms, unit.last_accessed_ms, unit.consolidated_at_ms,
                json.dumps(unit.metadata),
            ),
        )
        self._conn.commit()

    def get_unit(self, unit_id: str) -> MemoryUnit | None:
        row = self._conn.execute(
            "SELECT * FROM memory_units WHERE id = ?", (unit_id,)
        ).fetchone()
        return self._row_to_unit(row) if row else None

    def list_units(self, bank: str, *, limit: int | None = None) -> list[MemoryUnit]:
        sql = "SELECT * FROM memory_units WHERE bank = ? ORDER BY created_at_ms DESC"
        params: tuple = (bank,)
        if limit:
            sql += " LIMIT ?"
            params = (bank, int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_unit(r) for r in rows]

    def remove_unit(self, unit_id: str) -> None:
        self._conn.execute("DELETE FROM memory_units WHERE id = ?", (unit_id,))
        self._conn.commit()

    @staticmethod
    def _row_to_unit(row: sqlite3.Row) -> MemoryUnit:
        return MemoryUnit(
            id=row["id"], bank=row["bank"], fact_type=FactType(row["fact_type"]),
            text=row["text"] or "",
            embedding=json.loads(row["embedding"]) if row["embedding"] else None,
            tags=json.loads(row["tags"] or "[]"),
            entities=json.loads(row["entities"] or "[]"),
            confidence=row["confidence"] or 0.0,
            created_at_ms=row["created_at_ms"] or 0,
            last_accessed_ms=row["last_accessed_ms"] or 0,
            consolidated_at_ms=row["consolidated_at_ms"],
            metadata=json.loads(row["metadata"] or "{}"),
        )

    # ---- entities ----
    def put_entity(self, ent: Entity) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?)",
            (ent.id, ent.bank, ent.canonical_name, ent.mention_count,
             ent.first_seen_ms, ent.last_seen_ms,
             json.dumps(ent.aliases), json.dumps(ent.metadata)),
        )
        self._conn.commit()

    def list_entities(self, bank: str) -> list[Entity]:
        rows = self._conn.execute(
            "SELECT * FROM entities WHERE bank = ?", (bank,)
        ).fetchall()
        return [
            Entity(
                id=r["id"], bank=r["bank"], canonical_name=r["canonical_name"],
                mention_count=r["mention_count"] or 0,
                first_seen_ms=r["first_seen_ms"] or 0,
                last_seen_ms=r["last_seen_ms"] or 0,
                aliases=json.loads(r["aliases"] or "[]"),
                metadata=json.loads(r["metadata"] or "{}"),
            ) for r in rows
        ]

    # ---- links ----
    def put_link(self, link: MemoryLink) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO memory_links VALUES (?,?,?,?,?,?,?,?)",
            (link.id, link.bank, link.from_id, link.to_id, link.link_type.value,
             link.weight, link.created_at_ms, json.dumps(link.metadata)),
        )
        self._conn.commit()

    def list_links(self, bank: str, *, from_id: str | None = None) -> list[MemoryLink]:
        if from_id is None:
            rows = self._conn.execute(
                "SELECT * FROM memory_links WHERE bank = ?", (bank,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memory_links WHERE bank = ? AND from_id = ?", (bank, from_id)
            ).fetchall()
        return [
            MemoryLink(
                id=r["id"], bank=r["bank"], from_id=r["from_id"], to_id=r["to_id"],
                link_type=LinkType(r["link_type"]), weight=r["weight"] or 0.0,
                created_at_ms=r["created_at_ms"] or 0,
                metadata=json.loads(r["metadata"] or "{}"),
            ) for r in rows
        ]

    # ---- mental_models ----
    def put_mental_model(self, mm: MentalModel) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO mental_models VALUES (?,?,?,?,?,?,?,?)",
            (mm.id, mm.bank, mm.topic, mm.summary,
             json.dumps(mm.supporting_units), mm.confidence, mm.updated_at_ms,
             json.dumps(mm.metadata)),
        )
        self._conn.commit()

    def list_mental_models(self, bank: str) -> list[MentalModel]:
        rows = self._conn.execute(
            "SELECT * FROM mental_models WHERE bank = ?", (bank,)
        ).fetchall()
        return [
            MentalModel(
                id=r["id"], bank=r["bank"], topic=r["topic"], summary=r["summary"],
                supporting_units=json.loads(r["supporting_units"] or "[]"),
                confidence=r["confidence"] or 0.0,
                updated_at_ms=r["updated_at_ms"] or 0,
                metadata=json.loads(r["metadata"] or "{}"),
            ) for r in rows
        ]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


__all__ = ["IStorage", "InMemoryStorage", "SqliteStorage"]
