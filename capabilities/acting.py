"""
能力 4：行动 / 工具调用 (Acting)

职责：按计划执行，调用工具完成任务，生成面向用户的回应。
"""

from __future__ import annotations
import json

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.prebuilt import ToolNode

from config import get_llm
from core.persona import AgentPersona, DEFAULT_PERSONA
from core.state import AgentState
from memory.short_term import format_working_memory
from tools.registry import get_tools


def _build_act_prompt(persona: AgentPersona) -> str:
    tool_names = [t.name for t in get_tools(persona)]
    return f"""{persona.system_identity()}

你正在执行【行动】能力：按照规划步骤完成任务。
可用工具：{', '.join(tool_names)}

规则：
1. 需要外部信息或计算时，主动调用工具
2. 工具调用完成后，整合结果给出清晰回应
3. 如果任务已完成，直接给出最终回答，不要再调用工具"""


def _format_plan(plan: list[dict]) -> str:
    if not plan:
        return "（无具体步骤，请根据推理结果直接回应用户）"
    lines = []
    for step in plan:
        tools = ", ".join(step.get("tools_needed", [])) or "无"
        lines.append(
            f"步骤{step.get('step_id')}: {step.get('description')} "
            f"| 预期: {step.get('expected_outcome')} | 工具: {tools}"
        )
    return "\n".join(lines)


def make_act_node(persona: AgentPersona = DEFAULT_PERSONA):
    """工厂函数：绑定 persona 和 tools，生成 act 节点。"""

    tools = get_tools(persona)
    llm_with_tools = get_llm(temperature=0.2).bind_tools(tools)

    def act_node(state: AgentState) -> dict:
        messages = list(state.get("messages", []))

        # 首次进入 act 时注入系统提示与任务上下文；工具循环中沿用已有 messages
        has_system = any(isinstance(m, SystemMessage) for m in messages)
        if not has_system:
            perception = state.get("perception", {})
            reasoning = state.get("reasoning", {})
            plan = state.get("plan", [])
            working_memory = state.get("working_memory", {})

            context_msg = HumanMessage(content=(
                f"用户原始输入：{state.get('raw_input', '')}\n\n"
                f"用户意图：{perception.get('user_intent', '')}\n\n"
                f"策略：{reasoning.get('strategy', '')}\n\n"
                f"行动规划：\n{_format_plan(plan)}\n\n"
                f"工作记忆：\n{format_working_memory(working_memory)}\n\n"
                "请执行规划并回应用户。完成后给出完整、清晰的最终回答。"
            ))
            messages = [SystemMessage(content=_build_act_prompt(persona)), context_msg, *messages]

        response = llm_with_tools.invoke(messages)

        updates: dict = {"messages": [response]}

        if response.content and not getattr(response, "tool_calls", None):
            updates["final_response"] = response.content
            updates["action_summary"] = response.content[:500]

        return updates

    return act_node


def make_tool_node(persona: AgentPersona = DEFAULT_PERSONA) -> ToolNode:
    return ToolNode(get_tools(persona))


def route_after_act(state: AgentState) -> str:
    """有 tool_calls 则执行工具，否则进入反思。"""
    messages = state.get("messages", [])
    if not messages:
        return "reflect"
    last = messages[-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "reflect"
