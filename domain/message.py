from typing import Any, Literal
from pydantic import BaseModel, field_validator

from .session import MessageMeta  # 导入统一的 Meta

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """与 LLM API 交互的通用消息模型"""
    model_config = {"extra": "ignore"}

    role: Role
    content: str | list[Any] | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    # 🌟 修改：统一使用 MessageMeta，兼容纯 dict 输入
    meta: MessageMeta | dict | None = None

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, v):
        if v == "human":
            return "user"
        if v == "ai":
            return "assistant"
        return v

    @field_validator("meta", mode="before")
    @classmethod
    def parse_meta(cls, v):
        """自动将字典转换为 MessageMeta，保证类型统一"""
        if isinstance(v, dict):
            return MessageMeta.model_validate(v)
        return v

    def to_api_dict(self) -> dict:
        """发给 LLM API 的字典（剔除 meta，API 不需要）"""
        import copy
        import json

        result: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            result["content"] = self.content
        if self.reasoning_content is not None:
            result["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            # API 要求 tool_calls.function.arguments 必须是 JSON 字符串，
            # 但内部处理时可能已解析为 dict，此处序列化后再发送。
            # 同时补全 "type": "function"（部分 provider 如 DeepSeek 强制校验此字段）。
            tool_calls = copy.deepcopy(self.tool_calls)
            for tc in tool_calls:
                if "type" not in tc:
                    tc["type"] = "function"
                args = tc.get("function", {}).get("arguments")
                if isinstance(args, dict):
                    tc["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
            result["tool_calls"] = tool_calls
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        return result

    @property
    def is_assistant_with_tools(self) -> bool:
        return self.role == "assistant" and bool(self.tool_calls)

    @property
    def is_observation(self) -> bool:
        if isinstance(self.meta, MessageMeta):
            return self.meta.is_observation
        return False