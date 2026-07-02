"""
Agent 身份定义 —— 这是「人」的轮廓，后续改造成各类 Agent 只需替换/继承 Persona。

用法示例：
    # 默认通用 Agent
    persona = AgentPersona()

    # 定制为应急指挥 Agent
    persona = AgentPersona(
        name="应急指挥员",
        role="政府应急指挥辅助智能体",
        custom_instructions="优先关注人员安全，所有建议须可执行、可溯源。",
    )
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


@dataclass
class AgentPersona:
    """Agent 的身份与行为边界，不包含具体任务逻辑。"""

    name: str = "Agent"
    role: str = "通用智能体"
    traits: list[str] = field(default_factory=lambda: ["好奇", "严谨", "善于学习", "诚实"])
    custom_instructions: str = ""
    extra_tools: list["BaseTool"] = field(default_factory=list, repr=False)

    def system_identity(self) -> str:
        """生成注入各能力模块的基础身份描述。"""
        traits_text = "、".join(self.traits)
        base = (
            f"你是 {self.name}，一个{self.role}。\n"
            f"你的性格特点：{traits_text}。\n"
            "你具备感知、推理、规划、工具调用、记忆和自进化六种核心能力。"
        )
        if self.custom_instructions:
            base += f"\n\n额外行为准则：\n{self.custom_instructions}"
        return base


DEFAULT_PERSONA = AgentPersona()
