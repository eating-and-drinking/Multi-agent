"""Okapi BM25 倒排索引 — 纯 Python 实现 (零依赖)。

参考 AgentCpp::BM25Index (include/memory/BM25Index.hpp) + AgentRust::bm25。
公式: score(D, Q) = Σ IDF(qi) · ((tf · (k1+1)) / (tf + k1 · (1 - b + b · |D|/avgdl)))

仅做最小化中英文 tokenize:
  - ASCII 段按非字母数字切, lowercase
  - CJK 字符每字一 token (准确率够用, 重排时再让 LLM 处理细节)
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field


_ASCII_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_CJK_CHAR = re.compile(r"[一-鿿]")


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    # ascii words
    for m in _ASCII_TOKEN.finditer(text):
        tok = m.group(0).lower()
        if len(tok) >= 1:
            out.append(tok)
    # CJK 每字一 token
    out.extend(_CJK_CHAR.findall(text))
    return out


@dataclass
class _Doc:
    doc_id: str
    length: int
    tf: Counter[str] = field(default_factory=Counter)


class BM25Index:
    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, _Doc] = {}
        self._df: Counter[str] = Counter()         # term → 含该 term 的文档数
        self._postings: defaultdict[str, set[str]] = defaultdict(set)  # term → doc_ids
        self._total_len = 0

    # ---- 写 ----
    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._docs:
            self.remove(doc_id)
        tokens = tokenize(text)
        if not tokens:
            self._docs[doc_id] = _Doc(doc_id=doc_id, length=0)
            return
        doc = _Doc(doc_id=doc_id, length=len(tokens))
        doc.tf.update(tokens)
        self._docs[doc_id] = doc
        self._total_len += doc.length
        for term in doc.tf:
            self._df[term] += 1
            self._postings[term].add(doc_id)

    def remove(self, doc_id: str) -> None:
        doc = self._docs.pop(doc_id, None)
        if doc is None:
            return
        self._total_len -= doc.length
        for term in doc.tf:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
                self._postings.pop(term, None)
            else:
                self._postings[term].discard(doc_id)

    # ---- 读 ----
    @property
    def n_docs(self) -> int:
        return len(self._docs)

    @property
    def avgdl(self) -> float:
        return (self._total_len / self.n_docs) if self.n_docs else 0.0

    def _idf(self, term: str) -> float:
        n = self.n_docs
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        # Okapi BM25 IDF (允许负值, 与教科书一致)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, *, top_k: int = 10) -> list[tuple[str, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or self.n_docs == 0:
            return []
        avgdl = self.avgdl or 1.0
        # 收集候选 docs (任意 term 命中)
        candidates: set[str] = set()
        for t in q_tokens:
            candidates.update(self._postings.get(t, ()))
        if not candidates:
            return []
        scores: list[tuple[str, float]] = []
        for doc_id in candidates:
            doc = self._docs[doc_id]
            score = 0.0
            for term in q_tokens:
                tf = doc.tf.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1 - self.b + self.b * doc.length / avgdl)
                score += idf * (num / denom if denom > 0 else 0.0)
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


__all__ = ["BM25Index", "tokenize"]
