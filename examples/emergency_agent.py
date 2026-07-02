"""
示例：如何将通用框架定制为专用 Agent。

运行：
    python -m examples.emergency_agent
"""

from langchain_core.tools import tool

from core.graph import compile_agent
from core.persona import AgentPersona
from main import run_agent


@tool
def search_emergency_plan(keywords: str) -> str:
    """检索应急预案知识库（示例工具，后续替换为真实检索）。"""
    plans = {
        "火灾": "立即疏散、切断电源、通知119、设立警戒线。",
        "危化品": "疏散300米、着化学防护服、封堵泄漏源、禁止明火。",
    }
    for key, plan in plans.items():
        if key in keywords:
            return plan
    return "未找到匹配预案，请参考通用应急响应原则。"


EMERGENCY_PERSONA = AgentPersona(
    name="应急助手",
    role="政府应急指挥辅助智能体",
    traits=["冷静", "严谨", "注重安全", "善于学习"],
    custom_instructions=(
        "优先关注人员生命安全。\n"
        "所有建议必须具体可执行，并说明依据。\n"
        "不确定的信息要明确标注假设条件。"
    ),
    extra_tools=[search_emergency_plan],
)


if __name__ == "__main__":
    app = compile_agent(persona=EMERGENCY_PERSONA)
    run_agent("某化工厂发生危化品泄漏，3人受伤", app=app)
