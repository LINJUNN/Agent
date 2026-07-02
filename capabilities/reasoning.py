"""
能力 2：推理 (Reasoning)

职责：基于感知结果进行深度分析，确定策略，判断是否需要追问。
"""

from __future__ import annotations
from typing import Any

from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from config import _coerce_to_list, invoke_structured
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState
from memory.short_term import format_working_memory


class ReasoningOutput(BaseModel):
    analysis: str = Field(description="对当前情况的深入分析")
    strategy: str = Field(description="建议采取的整体策略")
    approach: str = Field(description="具体思路或方法论")
    confidence: str = Field(description="对当前理解的确信程度：高/中/低")
    needs_clarification: bool = Field(description="是否因信息不足需要向用户追问")
    clarification_question: str = Field(default="", description="如需追问，提出一个最关键的问题")
    reasoning_notes: list[str] = Field(default_factory=list, description="推理过程中的关键判断")

    @field_validator("reasoning_notes", mode="before")
    @classmethod
    def _normalize_notes(cls, value):
        return _coerce_to_list(value)


def _build_reason_prompt(persona: AgentPersona) -> str:
    return f"""{persona.system_identity()}

你正在执行【推理】能力：分析问题、形成策略。
如果信息不足以做出合理判断，应主动提出追问，而不是猜测。"""


def reason_node(state: AgentState, *, persona: AgentPersona = DEFAULT_PERSONA) -> dict:
    perception = state.get("perception", {})
    recalled = state.get("recalled_memories", [])
    working_memory = state.get("working_memory", {})
    prior_reflection = state.get("reflection", {})

    recalled_text = "\n".join(
        f"- {r['content']}" for r in recalled
    ) or "（无）"

    replan_hint = ""
    if prior_reflection.get("needs_replan"):
        replan_hint = f"\n\n上次反思建议：{prior_reflection.get('summary', '')}"

    result: ReasoningOutput = invoke_structured(
        ReasoningOutput,
        [
            SystemMessage(content=_build_reason_prompt(persona)),
            HumanMessage(content=(
                f"感知结果：\n{_format_dict(perception)}\n\n"
                f"工作记忆：\n{format_working_memory(working_memory)}\n\n"
                f"长期记忆召回：\n{recalled_text}"
                f"{replan_hint}"
            )),
        ],
        temperature=0.1,
    )

    reasoning: dict[str, Any] = {
        "analysis": result.analysis,
        "strategy": result.strategy,
        "approach": result.approach,
        "confidence": result.confidence,
        "notes": result.reasoning_notes,
    }

    return {
        "reasoning": reasoning,
        "needs_clarification": result.needs_clarification and bool(result.clarification_question),
        "clarification_question": result.clarification_question,
    }


def _format_dict(d: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in d.items())
