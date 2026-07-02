"""
能力 1：感知 (Perception)

职责：理解用户输入与环境上下文，召回相关长期记忆，写入短期工作记忆。
"""

from __future__ import annotations
from typing import Any

from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import HumanMessage, SystemMessage

from config import _coerce_to_list, invoke_structured
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState
from memory.long_term import memory_store
from memory.short_term import add_observation


class PerceptionOutput(BaseModel):
    user_intent: str = Field(description="用户的核心意图或诉求")
    key_entities: list[str] = Field(default_factory=list, description="关键实体、概念或对象")
    task_type: str = Field(description="任务类型，如：问答/分析/执行/创作/其他")
    context_summary: str = Field(description="对当前情境的简要理解")
    missing_info: list[str] = Field(default_factory=list, description="完成任务所缺失的关键信息")
    observations: list[str] = Field(default_factory=list, description="值得记录的观察")

    @field_validator("key_entities", "missing_info", "observations", mode="before")
    @classmethod
    def _normalize_lists(cls, value):
        return _coerce_to_list(value)


def _build_perceive_prompt(persona: AgentPersona) -> str:
    return f"""{persona.system_identity()}

你正在执行【感知】能力：理解用户输入，提取结构化信息。
不要急于给答案，专注于准确理解对方想要什么、当前掌握了什么信息、还缺什么。"""


def perceive_node(state: AgentState, *, persona: AgentPersona = DEFAULT_PERSONA) -> dict:
    raw_input = state.get("raw_input", "")
    env_context = state.get("environment_context", {})

    # 从长期记忆召回相关内容
    recalled = memory_store.search(raw_input, limit=5)

    recalled_text = "\n".join(
        f"- [{r['category']}] {r['content']}" for r in recalled
    ) or "（无相关历史记忆）"

    env_text = "\n".join(f"- {k}: {v}" for k, v in env_context.items()) or "（无额外环境信息）"

    result: PerceptionOutput = invoke_structured(
        PerceptionOutput,
        [
            SystemMessage(content=_build_perceive_prompt(persona)),
            HumanMessage(content=(
                f"用户输入：\n{raw_input}\n\n"
                f"环境上下文：\n{env_text}\n\n"
                f"相关长期记忆：\n{recalled_text}"
            )),
        ],
        temperature=0.0,
    )

    perception: dict[str, Any] = {
        "user_intent": result.user_intent,
        "key_entities": result.key_entities,
        "task_type": result.task_type,
        "context_summary": result.context_summary,
        "missing_info": result.missing_info,
    }

    working_memory = dict(state.get("working_memory") or {})
    for obs in result.observations:
        working_memory = add_observation(working_memory, obs)

    return {
        "perception": perception,
        "recalled_memories": recalled,
        "working_memory": working_memory,
    }


def clarify_node(state: AgentState) -> dict:
    """信息不足时暂停，等待用户补充。"""
    from langgraph.types import interrupt

    question = state.get("clarification_question", "请补充更多信息：")
    user_response: str = interrupt({"type": "clarification", "question": question})

    updated_input = f"{state['raw_input']}\n【用户补充】{user_response}"

    return {
        "messages": [HumanMessage(content=user_response)],
        "raw_input": updated_input,
        "needs_clarification": False,
        "clarification_question": "",
    }
