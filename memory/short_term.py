"""
短期工作记忆 —— 在当前任务周期内读写的临时信息。
"""

from __future__ import annotations
from typing import Any


def init_working_memory() -> dict[str, Any]:
    return {
        "notes": [],
        "observations": [],
        "intermediate_results": {},
    }


def add_note(working_memory: dict, note: str) -> dict:
    notes = list(working_memory.get("notes", []))
    notes.append(note)
    return {**working_memory, "notes": notes}


def add_observation(working_memory: dict, observation: str) -> dict:
    observations = list(working_memory.get("observations", []))
    observations.append(observation)
    return {**working_memory, "observations": observations}


def format_working_memory(working_memory: dict) -> str:
    if not working_memory:
        return "（空）"
    parts = []
    if working_memory.get("notes"):
        parts.append("笔记：" + "；".join(working_memory["notes"]))
    if working_memory.get("observations"):
        parts.append("观察：" + "；".join(working_memory["observations"]))
    if working_memory.get("intermediate_results"):
        parts.append(f"中间结果：{working_memory['intermediate_results']}")
    return "\n".join(parts) if parts else "（空）"
