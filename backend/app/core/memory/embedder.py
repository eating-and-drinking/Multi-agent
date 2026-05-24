"""Embedder 接口 + 内置实现。

接口设计参考 AgentCpp::IEmbedder (Null / Http / Heuristic), AgentRust 同。
默认提供两种零依赖实现:
  - NullEmbedder: 永远返回 None (走纯 BM25 路径)
  - HashEmbedder: 确定性哈希向量 (Bag-of-tokens 散列到 128 维), 完全离线可用
                  质量不如 LLM 向量但足以做检索 fallback
另留 HttpEmbedder 占位 (OpenAI 兼容 /v1/embeddings), 用户接入真实服务时实例化。
"""
from __future__ import annotations

import hashlib
import math
from typing import Protocol

from app.core.memory.bm25 import tokenize


class IEmbedder(Protocol):
    """向量化接口 — 返回 None 表示当前条目不带 embedding。"""

    dim: int

    def embed(self, text: str) -> list[float] | None: ...
    def embed_batch(self, texts: list[str]) -> list[list[float] | None]: ...


class NullEmbedder:
    dim = 0

    def embed(self, text: str) -> list[float] | None:
        return None

    def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        return [None] * len(texts)


class HashEmbedder:
    """确定性 hash 向量 — 完全离线, 仅用于无 LLM 时让 cosine 检索能跑。

    思路: 每个 token md5 → 取前 dim 字节散列到 [-1, 1] → bag 求和 → L2 归一化。
    """

    def __init__(self, *, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def embed(self, text: str) -> list[float] | None:
        tokens = tokenize(text)
        if not tokens:
            return None
        vec = [0.0] * self.dim
        for tok in tokens:
            h = hashlib.md5(tok.encode("utf-8")).digest()
            for i in range(self.dim):
                # 取 byte (循环复用) → [-1,1]
                byte = h[i % len(h)]
                # 加入位扰动避免 dim>16 时重复
                byte ^= (i * 13) & 0xFF
                vec[i] += (byte - 127.5) / 127.5
        # L2 归一化
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        return [self.embed(t) for t in texts]


class HttpEmbedder:
    """OpenAI 兼容 embeddings 接口占位 (默认禁用, 需要用户注入 httpx)。"""

    def __init__(self, *, endpoint: str, api_key: str, model: str, dim: int = 1536) -> None:
        self.endpoint = endpoint.rstrip("/") + "/embeddings"
        self.api_key = api_key
        self.model = model
        self.dim = dim

    def embed(self, text: str) -> list[float] | None:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        try:
            import httpx
        except ImportError:
            return [None] * len(texts)
        if not self.api_key:
            return [None] * len(texts)
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json()
                return [item["embedding"] for item in data.get("data", [])]
        except Exception:
            return [None] * len(texts)


# ---------- 工具函数: cosine ----------


def cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return num / (na * nb)


__all__ = ["IEmbedder", "NullEmbedder", "HashEmbedder", "HttpEmbedder", "cosine"]
