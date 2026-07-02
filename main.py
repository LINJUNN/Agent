"""
通用 Agent CLI 入口

运行：
    python main.py
"""

from __future__ import annotations
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from core.graph import compile_agent
from core.persona import DEFAULT_PERSONA
from core.state import AgentState
from memory.short_term import init_working_memory


NODE_LABELS = {
    "perceive": "👁  Perceive  │ 感知：理解输入 + 召回记忆",
    "clarify":  "💬 Clarify   │ 追问补全信息",
    "reason":   "🧠 Reason    │ 推理：分析 + 定策略",
    "plan":     "📋 Plan      │ 规划：拆解行动步骤",
    "act":      "⚡ Act       │ 行动：执行 + 工具调用",
    "tools":    "🔧 Tools     │ 工具执行",
    "reflect":  "🔍 Reflect   │ 反思：评估结果",
    "evolve":   "🌱 Evolve    │ 自进化：经验写入长期记忆",
}

DIVIDER = "─" * 60


def make_initial_state(user_input: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=user_input)],
        "raw_input": user_input,
        "perception": {},
        "environment_context": {},
        "reasoning": {},
        "needs_clarification": False,
        "clarification_question": "",
        "plan": [],
        "current_step_index": 0,
        "tool_results": [],
        "action_summary": "",
        "working_memory": init_working_memory(),
        "recalled_memories": [],
        "reflection": {},
        "evolution_insights": [],
        "needs_replan": False,
        "final_response": "",
        "iteration_count": 0,
    }


def print_node_header(name: str) -> None:
    print(f"\n{DIVIDER}\n  {NODE_LABELS.get(name, name)}\n{DIVIDER}")


def print_node_summary(name: str, state: dict) -> None:
    if name == "perceive":
        p = state.get("perception", {})
        print(f"  意图：{p.get('user_intent', '-')}")
        print(f"  任务类型：{p.get('task_type', '-')}")
        print(f"  召回记忆：{len(state.get('recalled_memories', []))} 条")
    elif name == "reason":
        r = state.get("reasoning", {})
        print(f"  策略：{r.get('strategy', '-')[:120]}")
        if state.get("needs_clarification"):
            print(f"  ⚠️  需追问：{state.get('clarification_question', '')}")
    elif name == "plan":
        print(f"  步骤数：{len(state.get('plan', []))}")
        for step in state.get("plan", [])[:3]:
            print(f"    - {step.get('description', '')[:80]}")
    elif name == "act":
        resp = state.get("final_response", "")
        if resp:
            print(f"  回应：{resp[:200]}{'...' if len(resp) > 200 else ''}")
    elif name == "reflect":
        ref = state.get("reflection", {})
        print(f"  目标达成：{ref.get('goal_achieved', '-')}")
        print(f"  需重规划：{state.get('needs_replan', False)}")
    elif name == "evolve":
        insights = state.get("evolution_insights", [])
        print(f"  沉淀经验：{len(insights)} 条")
        for ins in insights[:2]:
            print(f"    - {ins[:80]}")


def run_agent(user_input: str, app=None) -> None:
    if app is None:
        app = compile_agent(DEFAULT_PERSONA)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'═' * 60}")
    print(f"  🤖 {DEFAULT_PERSONA.name} 启动")
    print(f"{'═' * 60}")
    print(f"  输入：{user_input}")

    interrupted = False

    for event in app.stream(make_initial_state(user_input), config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if node_name == "__interrupt__":
                interrupted = True
                question = node_output[0].value.get("question", "请补充更多信息：")
                print_node_header("clarify")
                print(f"\n  ❓ {question}")
                break
            print_node_header(node_name)
            print_node_summary(node_name, app.get_state(config).values)
        if interrupted:
            break

    while interrupted:
        supplement = input("\n  请输入补充信息：").strip() or "暂无补充"
        interrupted = False
        for event in app.stream(Command(resume=supplement), config, stream_mode="updates"):
            for node_name, node_output in event.items():
                if node_name == "__interrupt__":
                    interrupted = True
                    question = node_output[0].value.get("question", "请补充更多信息：")
                    print_node_header("clarify")
                    print(f"\n  ❓ {question}")
                    break
                print_node_header(node_name)
                print_node_summary(node_name, app.get_state(config).values)
            if interrupted:
                break

    final = app.get_state(config).values
    print(f"\n{'═' * 60}")
    print("  📤 最终回应")
    print(f"{'═' * 60}")
    print(final.get("final_response", "（无回应）"))
    print(f"{'═' * 60}\n")


def main() -> None:
    app = compile_agent(DEFAULT_PERSONA)
    print(f"\n欢迎使用通用 Agent 框架 —— {DEFAULT_PERSONA.name}")
    print("输入 'exit' 退出\n")

    while True:
        try:
            user_input = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if user_input.lower() in ("exit", "quit", "退出"):
            print("再见。")
            break
        if not user_input:
            continue

        try:
            run_agent(user_input, app=app)
        except ValueError as e:
            print(f"\n❌ 配置错误：{e}\n")
        except Exception as e:
            print(f"\n❌ 运行出错：{e}")
            raise


if __name__ == "__main__":
    main()
