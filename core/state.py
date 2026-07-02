from __future__ import annotations
from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    通用 Agent 共享状态。
    按六大能力组织字段，具体 Agent 可在子类或扩展字段中追加业务数据。
    """

    # ── 对话通道 ─────────────────────────────────────────
    messages: Annotated[list, add_messages]

    # ── 1. 感知 (Perception) ─────────────────────────────
    raw_input: str
    perception: dict[str, Any]          # 结构化感知结果
    environment_context: dict[str, Any]  # 外部环境/上下文

    # ── 2. 推理 (Reasoning) ──────────────────────────────
    reasoning: dict[str, Any]            # 分析、意图、策略
    needs_clarification: bool
    clarification_question: str

    # ── 3. 规划 (Planning) ───────────────────────────────
    plan: list[dict[str, Any]]           # 行动步骤列表
    current_step_index: int

    # ── 4. 行动 / 工具调用 (Acting) ──────────────────────
    tool_results: list[dict[str, Any]]
    action_summary: str

    # ── 5. 记忆 (Memory) ─────────────────────────────────
    working_memory: dict[str, Any]       # 短期工作记忆（本轮任务）
    recalled_memories: list[dict[str, Any]]  # 从长期记忆召回的内容

    # ── 6. 反思 & 自进化 (Reflection & Evolution) ────────
    reflection: dict[str, Any]
    evolution_insights: list[str]        # 本轮提炼的经验
    needs_replan: bool

    # ── 输出 & 控制流 ────────────────────────────────────
    final_response: str
    iteration_count: int
