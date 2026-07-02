"""
能力 6：自进化 (Evolution)

职责：从本轮经验中提炼知识，写入长期记忆，实现跨任务的持续成长。
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from config import _coerce_to_list, invoke_structured
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState
from memory.long_term import memory_store


class EvolutionOutput(BaseModel):
    insights: list[str] = Field(description="值得长期保留的经验或知识")
    categories: list[str] = Field(
        default_factory=list,
        description="每条 insight 对应的分类标签，与 insights 一一对应",
    )
    self_assessment: str = Field(description="对自己本轮表现的简要自评")

    @field_validator("insights", "categories", mode="before")
    @classmethod
    def _normalize_lists(cls, value):
        return _coerce_to_list(value)


def _build_evolve_prompt(persona: AgentPersona) -> str:
    return f"""{persona.system_identity()}

你正在执行【自进化】能力：从本轮交互中提炼可复用的经验，用于未来的任务。
只保留真正有价值、可泛化的知识，不要记录琐碎细节。"""


def evolve_node(state: AgentState, *, persona: AgentPersona = DEFAULT_PERSONA) -> dict:
    reflection = state.get("reflection", {})
    perception = state.get("perception", {})
    reasoning = state.get("reasoning", {})
    final_response = state.get("final_response", "")
    prior_insights = state.get("evolution_insights", [])

    result: EvolutionOutput = invoke_structured(
        EvolutionOutput,
        [
            SystemMessage(content=_build_evolve_prompt(persona)),
            HumanMessage(content=(
                f"任务类型：{perception.get('task_type', '')}\n"
                f"用户意图：{perception.get('user_intent', '')}\n"
                f"策略：{reasoning.get('strategy', '')}\n"
                f"结果评估：{reflection.get('outcome_assessment', '')}\n"
                f"最终回应摘要：{final_response[:600]}\n"
                f"反思中的经验：{'; '.join(prior_insights)}"
            )),
        ],
        temperature=0.2,
    )

    # 写入长期记忆
    saved_ids = []
    categories = result.categories or ["experience"] * len(result.insights)
    for insight, category in zip(result.insights, categories):
        if insight.strip():
            record_id = memory_store.save(
                content=insight,
                category=category or "experience",
                metadata={
                    "task_type": perception.get("task_type", ""),
                    "self_assessment": result.self_assessment,
                },
            )
            saved_ids.append(record_id)

    summary = final_response or result.self_assessment

    return {
        "evolution_insights": result.insights,
        "working_memory": {
            **state.get("working_memory", {}),
            "last_evolution": {
                "saved_count": len(saved_ids),
                "self_assessment": result.self_assessment,
            },
        },
        "messages": [AIMessage(content=summary)],
        "final_response": summary,
    }
