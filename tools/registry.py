"""
工具注册表 —— 统一管理 Agent 可用工具，方便后续扩展。
"""

from __future__ import annotations
from langchain_core.tools import BaseTool

from core.persona import AgentPersona
from tools.builtin import BUILTIN_TOOLS


def get_tools(persona: AgentPersona | None = None, extra_tools: list[BaseTool] | None = None) -> list[BaseTool]:
    """
    获取 Agent 可用的全部工具。
    - BUILTIN_TOOLS：通用内置工具
    - extra_tools：调用方注入的额外工具（业务专用）
    - persona.extra_tools：若 Persona 上挂载了 extra_tools 属性也会合并
    """
    tools: list[BaseTool] = list(BUILTIN_TOOLS)

    if persona and persona.extra_tools:
        tools.extend(persona.extra_tools)

    if extra_tools:
        tools.extend(extra_tools)

    return tools
