import json
import os
import re
from typing import TypeVar

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

load_dotenv()

# DeepSeek-R1 系列是推理模型，官方建议 temperature=0.6
# 且不支持在 with_structured_output 场景下乱设 temperature
_IS_REASONING_MODEL = "R1" in os.getenv("LLM_MODEL", "")
_DEFAULT_TEMPERATURE = 0.6 if _IS_REASONING_MODEL else 0.0


def get_llm(temperature: float | None = None) -> ChatOpenAI:
    """
    统一的 LLM 工厂函数，通过环境变量切换模型。
    支持 OpenAI / DeepSeek / 通义千问 等 OpenAI 兼容接口。

    DeepSeek-R1 注意事项：
    - 官方推荐 temperature=0.6，此处自动适配
    - 响应中包含 <think>...</think> 推理链，LangChain 会自动将其放入
      AIMessage.additional_kwargs["reasoning_content"]，不影响 .content 解析
    """
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError(
            "未找到 LLM_API_KEY 环境变量，请复制 .env.example 为 .env 并填入配置。"
        )

    base_url = os.getenv("LLM_BASE_URL") or None

    # 推理模型忽略外部传入的 temperature，统一使用官方推荐值
    actual_temp = _DEFAULT_TEMPERATURE if _IS_REASONING_MODEL else (
        temperature if temperature is not None else 0.0
    )

    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "gpt-4o"),
        base_url=base_url,
        api_key=api_key,
        temperature=actual_temp,
    )


def get_structured_llm(schema: type[T], temperature: float | None = None):
    """
    结构化输出封装。GLM 对 json_schema 支持不稳定，统一走 function_calling。
    """
    llm = get_llm(temperature=temperature)
    model = os.getenv("LLM_MODEL", "").lower()

    if "glm" in model:
        return llm.with_structured_output(schema, method="function_calling")

    return llm.with_structured_output(schema)


def _coerce_to_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        parts = re.split(r"[\n;；]+", value)
        return [part.strip(" \t-—•123456789.") for part in parts if part.strip()]
    return [str(value)]


def _extract_json(text: str) -> str:
    """从模型回复中提取 JSON 字符串。"""
    text = text.strip()
    if text.startswith("```"):
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            return match.group(1).strip()
    return text


def _schema_field_hints(schema: type[BaseModel]) -> str:
  return "\n".join(
    f'- "{name}": {field.description or field.annotation}'
    for name, field in schema.model_fields.items()
  )


def invoke_structured(
    schema: type[T],
    messages: list[BaseMessage],
    temperature: float | None = None,
) -> T:
    """
    调用结构化输出，并在 GLM function_calling 失败时回退到 JSON 解析。
    """
    structured_llm = get_structured_llm(schema, temperature=temperature)
    try:
        result = structured_llm.invoke(messages)
        if result is not None:
            return result
    except Exception:
        pass

    llm = get_llm(temperature=temperature)
    fallback_messages = messages + [
        HumanMessage(
            content=(
                "请将你的分析结果整理为一个 JSON 对象，只输出 JSON，不要输出其他文字。\n"
                "字段要求如下：\n"
                f"{_schema_field_hints(schema)}"
            )
        )
    ]
    response = llm.invoke(fallback_messages)
    data = json.loads(_extract_json(response.content))
    if isinstance(data, dict) and "properties" in data and "type" in data:
        raise ValueError("模型返回了 JSON Schema 而非数据对象")
    return schema.model_validate(data)


# 最大迭代次数（重规划上限），防止死循环
MAX_ITERATIONS = 2
