"""
能力 5 & 6 的桥梁：反思 (Reflection)

职责：评估行动结果，判断是否需要重新推理/规划。
"""

from __future__ import annotations
from typing import Any

from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from config import _coerce_to_list, invoke_structured, MAX_ITERATIONS
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState


class ReflectionOutput(BaseModel):
    outcome_assessment: str = Field(description="对行动结果的整体评估")
    goal_achieved: bool = Field(description="任务目标是否已达成")
    needs_replan: bool = Field(description="是否需要重新推理和规划")
    replan_reason: str = Field(default="", description="需要重规划的原因")
    lessons: list[str] = Field(default_factory=list, description="本轮可总结的经验教训")

    @field_validator("lessons", mode="before")
    @classmethod
    def _normalize_lessons(cls, value):
        return _coerce_to_list(value)


def _build_reflect_prompt(persona: AgentPersona) -> str:
    return f"""{persona.system_identity()}

你正在执行【反思】能力：客观评估行动效果，判断是否需要调整策略。
避免不必要的重规划；只有在明显未完成或方案存在重大问题时才建议重规划。"""


def reflect_node(state: AgentState, *, persona: AgentPersona = DEFAULT_PERSONA) -> dict:
    perception = state.get("perception", {})
    plan = state.get("plan", [])
    final_response = state.get("final_response", "")
    working_memory = state.get("working_memory", {})
    iteration_count = state.get("iteration_count", 0)

    force_no_replan = iteration_count >= MAX_ITERATIONS
    extra = (
        f"\n注意：已迭代 {iteration_count} 次（上限 {MAX_ITERATIONS}），除非极必要时不要重规划。"
        if force_no_replan else ""
    )

    result: ReflectionOutput = invoke_structured(
        ReflectionOutput,
        [
            SystemMessage(content=_build_reflect_prompt(persona)),
            HumanMessage(content=(
                f"任务目标：{working_memory.get('goal', perception.get('user_intent', ''))}\n"
                f"成功标准：{working_memory.get('success_criteria', '')}\n\n"
                f"规划步骤数：{len(plan)}\n\n"
                f"行动结果：\n{final_response}\n"
                f"{extra}"
            )),
        ],
        temperature=0.1,
    )

    needs_replan = result.needs_replan and not force_no_replan and not result.goal_achieved

    reflection: dict[str, Any] = {
        "outcome_assessment": result.outcome_assessment,
        "goal_achieved": result.goal_achieved,
        "needs_replan": needs_replan,
        "summary": result.replan_reason or result.outcome_assessment,
        "lessons": result.lessons,
    }

    return {
        "reflection": reflection,
        "needs_replan": needs_replan,
        "evolution_insights": result.lessons,
        "iteration_count": iteration_count + (1 if needs_replan else 0),
    }


def route_after_reflect(state: AgentState) -> str:
    if state.get("needs_replan", False):
        return "reason"
    return "evolve"
