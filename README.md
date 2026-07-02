# General Agent

基于 [LangGraph](https://github.com/langchain-ai/langgraph) 的**通用 Agent 框架**。先实现一个具备完整认知能力的「人」，再通过替换身份（Persona）和注入工具（Tools），快速定制为各类专用 Agent。

## 核心设计

本框架不绑定任何具体业务场景，围绕六大能力组织：

| 能力 | 模块 | 职责 |
|------|------|------|
| **感知** | `capabilities/perception.py` | 理解用户输入与环境，召回长期记忆 |
| **推理** | `capabilities/reasoning.py` | 分析问题、制定策略、判断是否需要追问 |
| **规划** | `capabilities/planning.py` | 将策略拆解为可执行步骤 |
| **行动** | `capabilities/acting.py` | 执行计划，调用工具完成任务 |
| **记忆** | `memory/` | 短期工作记忆 + 长期持久化记忆 |
| **自进化** | `capabilities/evolution.py` | 从经验中提炼知识，写入长期记忆 |

## 工作流

```
START
  └→ perceive（感知 + 记忆召回）
       └→ reason（推理）
            ├→ [信息不足] clarify → perceive
            └→ plan（规划）
                 └→ act（行动 / 工具调用）
                      ├→ [有 tool_calls] tools → act
                      └→ reflect（反思）
                           ├→ [需重规划] reason
                           └→ evolve（自进化）→ END
```

## 项目结构

```
├── core/
│   ├── persona.py      # Agent 身份定义（名字、角色、行为准则）
│   ├── state.py        # 通用状态黑板
│   └── graph.py        # 图编排与编译入口
├── capabilities/       # 六大能力模块
├── memory/
│   ├── short_term.py   # 短期工作记忆
│   └── long_term.py    # 长期记忆（JSON，可替换为向量库）
├── tools/
│   ├── builtin.py      # 内置通用工具
│   └── registry.py     # 工具注册表
├── examples/
│   └── emergency_agent.py  # 定制示例：应急 Agent
├── config.py           # LLM 配置与结构化输出封装
├── main.py             # CLI 入口
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 LLM

```bash
cp .env.example .env
```

编辑 `.env`，填入 API Key 和模型信息。已验证可用的配置示例（智谱 GLM）：

```env
LLM_API_KEY=your-api-key
LLM_MODEL=glm-4-flash
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
```

也支持 OpenAI、DeepSeek 等 OpenAI 兼容接口，修改 `LLM_MODEL` 和 `LLM_BASE_URL` 即可。

### 3. 运行

```bash
# 默认通用 Agent
python main.py

# 应急 Agent 定制示例
python -m examples.emergency_agent
```

## 定制你自己的 Agent

只需修改 **Persona**（身份）和 **Tools**（工具），六大能力逻辑无需改动：

```python
from langchain_core.tools import tool
from core.graph import compile_agent
from core.persona import AgentPersona
from main import run_agent


@tool
def my_custom_tool(query: str) -> str:
    """你的业务工具描述。"""
    return "..."


my_agent = compile_agent(
    persona=AgentPersona(
        name="我的助手",
        role="某某领域专家",
        traits=["专业", "严谨"],
        custom_instructions="你的行为准则...",
        extra_tools=[my_custom_tool],
    )
)

run_agent("用户输入", app=my_agent)
```

完整示例见 [`examples/emergency_agent.py`](examples/emergency_agent.py)。

## 内置工具

| 工具 | 说明 |
|------|------|
| `search_memory` | 从长期记忆检索历史经验 |
| `save_memory` | 保存信息到长期记忆 |
| `get_current_time` | 获取当前 UTC 时间 |
| `calculator` | 安全数学计算 |

通过 `tools/registry.py` 或 `AgentPersona.extra_tools` 扩展更多工具。

## 扩展指南

| 目标 | 修改位置 |
|------|----------|
| 换身份 / 变专用 Agent | `core/persona.py` 或实例化时传入 |
| 加业务工具 | `tools/` + `AgentPersona.extra_tools` |
| 换长期记忆为向量库 | 替换 `memory/long_term.py` |
| 加新能力模块 | `capabilities/` + `core/graph.py` |
| 调整工作流 | `core/graph.py` 的节点与边 |
| 换 LLM 提供商 | `.env` 中的 `LLM_*` 变量 |

## 技术栈

- **LangGraph** — 有状态 Agent 图编排
- **LangChain** — LLM 调用、工具绑定、结构化输出
- **Pydantic** — 状态与结构化数据校验
- 任意 OpenAI 兼容 API（GLM / GPT / DeepSeek 等）

## License

MIT
