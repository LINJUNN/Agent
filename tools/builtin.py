"""
内置通用工具 —— 与具体业务无关，任何 Agent 都可直接使用。
"""

from __future__ import annotations
import ast
import operator
from datetime import datetime, timezone

from langchain_core.tools import tool

from memory.long_term import memory_store

# 安全计算器支持的运算符
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(expr: str) -> float:
    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"不支持的表达式：{expr}")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree.body)


@tool
def search_memory(query: str) -> str:
    """从长期记忆中检索与查询相关的历史经验和知识。"""
    results = memory_store.search(query, limit=5)
    if not results:
        return "未找到相关记忆。"
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] ({r['category']}) {r['content']}")
    return "\n".join(lines)


@tool
def save_memory(content: str, category: str = "general") -> str:
    """将重要信息保存到长期记忆，供未来任务参考。"""
    record_id = memory_store.save(content=content, category=category)
    return f"已保存到长期记忆，ID: {record_id}"


@tool
def get_current_time() -> str:
    """获取当前 UTC 时间。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@tool
def calculator(expression: str) -> str:
    """计算数学表达式，支持 +、-、*、/、** 运算。"""
    try:
        result = _safe_eval(expression)
        return str(result)
    except Exception as e:
        return f"计算失败：{e}"


BUILTIN_TOOLS = [search_memory, save_memory, get_current_time, calculator]
