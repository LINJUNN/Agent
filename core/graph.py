"""
通用 Agent 图编排 —— 六大能力的工作流。

  START
    └→ perceive（感知 + 记忆召回）
         └→ reason（推理）
              ├→ [信息不足] clarify → perceive
              └→ plan（规划）
                   └→ act（行动 / 工具调用）
                        ├→ [有 tool_calls] tools → act
                        └→ reflect（反思）
                             ├→ [需重规划] reason
                             └→ evolve（自进化 / 写入长期记忆）→ END
"""

from __future__ import annotations
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from capabilities.acting import make_act_node, make_tool_node, route_after_act
from capabilities.evolution import evolve_node
from capabilities.perception import clarify_node, perceive_node
from capabilities.planning import plan_node
from capabilities.reasoning import reason_node
from capabilities.reflection import reflect_node, route_after_reflect
from core.persona import DEFAULT_PERSONA, AgentPersona
from core.state import AgentState
from langchain_core.tools import BaseTool


def _bind(fn: Callable, persona: AgentPersona) -> Callable[[AgentState], dict]:
    return lambda state: fn(state, persona=persona)


def route_after_reason(state: AgentState) -> str:
    if state.get("needs_clarification", False):
        return "clarify"
    return "plan"


def build_graph(persona: AgentPersona = DEFAULT_PERSONA) -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("perceive", _bind(perceive_node, persona))
    graph.add_node("clarify", clarify_node)
    graph.add_node("reason", _bind(reason_node, persona))
    graph.add_node("plan", _bind(plan_node, persona))
    graph.add_node("act", make_act_node(persona))
    graph.add_node("tools", make_tool_node(persona))
    graph.add_node("reflect", _bind(reflect_node, persona))
    graph.add_node("evolve", _bind(evolve_node, persona))

    graph.add_edge(START, "perceive")
    graph.add_edge("perceive", "reason")

    graph.add_conditional_edges(
        "reason",
        route_after_reason,
        {"clarify": "clarify", "plan": "plan"},
    )
    graph.add_edge("clarify", "perceive")

    graph.add_edge("plan", "act")

    graph.add_conditional_edges(
        "act",
        route_after_act,
        {"tools": "tools", "reflect": "reflect"},
    )
    graph.add_edge("tools", "act")

    graph.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"reason": "reason", "evolve": "evolve"},
    )
    graph.add_edge("evolve", END)

    return graph


def compile_agent(
    persona: AgentPersona = DEFAULT_PERSONA,
    extra_tools: list[BaseTool] | None = None,
):
    """
    编译 Agent 图。

    Args:
        persona: Agent 身份，后续改造成各类专用 Agent 时替换此参数
        extra_tools: 额外注入的业务工具
    """
    if extra_tools:
        persona = AgentPersona(
            name=persona.name,
            role=persona.role,
            traits=list(persona.traits),
            custom_instructions=persona.custom_instructions,
            extra_tools=list(persona.extra_tools) + list(extra_tools),
        )

    graph = build_graph(persona)
    return graph.compile(checkpointer=MemorySaver())


# 默认实例
app = compile_agent()
