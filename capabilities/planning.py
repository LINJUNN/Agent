"""
能力 3：规划 (Planning)

职责：将推理策略拆解为可执行的行动步骤。
"""

from __future__ import annotations
from typing import Any

from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from config import _coerce_to_list, invoke_structured
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState


class PlanStep(BaseModel):
    step_id: int = Field(default=0, description="步骤编号")
    description: str = Field(default="", description="步骤描述")
    expected_outcome: str = Field(default="", description="预期结果")
    tools_needed: list[str] = Field(default_factory=list, description="可能需要的工具名称")

    @field_validator("tools_needed", mode="before")
    @classmethod
    def _normalize_tools(cls, value):
        return _coerce_to_list(value)


class PlanningOutput(BaseModel):
    goal: str = Field(description="本轮任务的明确目标")
    steps: list[PlanStep] = Field(description="有序的行动步骤列表")
    success_criteria: str = Field(description="任务完成的判断标准")


def _build_plan_prompt(persona: AgentPersona) -> str:
    return f"""{persona.system_identity()}

你正在执行【规划】能力：将策略拆解为清晰、可执行的步骤。
步骤应具体可操作；如需工具，在 tools_needed 中注明工具名（如 search_memory、calculator）。"""


def plan_node(state: AgentState, *, persona: AgentPersona = DEFAULT_PERSONA) -> dict:
    perception = state.get("perception", {})
    reasoning = state.get("reasoning", {})

    result: PlanningOutput = invoke_structured(
        PlanningOutput,
        [
            SystemMessage(content=_build_plan_prompt(persona)),
            HumanMessage(content=(
                f"用户意图：{perception.get('user_intent', '')}\n\n"
                f"分析：{reasoning.get('analysis', '')}\n\n"
                f"策略：{reasoning.get('strategy', '')}\n\n"
                f"思路：{reasoning.get('approach', '')}\n\n"
                "请制定行动规划。"
            )),
        ],
        temperature=0.2,
    )

    plan: list[dict[str, Any]] = []
    for index, step in enumerate(result.steps, start=1):
        data = step.model_dump()
        data["step_id"] = data.get("step_id") or index
        plan.append(data)

    working_memory = dict(state.get("working_memory") or {})
    working_memory["goal"] = result.goal
    working_memory["success_criteria"] = result.success_criteria

    return {
        "plan": plan,
        "current_step_index": 0,
        "working_memory": working_memory,
    }
