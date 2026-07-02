"""
长期记忆存储 —— 基于 JSON 文件的简单实现，后续可替换为向量数据库。
"""

from __future__ import annotations
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent.parent / "data" / "long_term_memory.json"


class LongTermMemoryStore:
    def __init__(self, path: Path | str = DEFAULT_MEMORY_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write([])

    def _read(self) -> list[dict]:
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def _write(self, records: list[dict]) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    def save(
        self,
        content: str,
        category: str = "general",
        metadata: dict | None = None,
    ) -> str:
        records = self._read()
        record = {
            "id": str(uuid.uuid4()),
            "content": content,
            "category": category,
            "metadata": metadata or {},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        records.append(record)
        self._write(records)
        return record["id"]

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """关键词检索（简单实现，后续可换 embedding 检索）。"""
        query_lower = query.lower()
        keywords = [w for w in query_lower.split() if len(w) > 1]

        scored: list[tuple[int, dict]] = []
        for record in self._read():
            text = f"{record['content']} {record.get('category', '')}".lower()
            score = sum(1 for kw in keywords if kw in text)
            if score > 0 or not keywords:
                scored.append((score, record))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:limit]]

    def list_recent(self, limit: int = 10) -> list[dict]:
        records = self._read()
        return list(reversed(records[-limit:]))


# 全局单例，工具和行动节点共用
memory_store = LongTermMemoryStore()
