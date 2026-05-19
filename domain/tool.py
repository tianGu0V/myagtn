import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[str] | str] | None = None
    active: bool = True

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


class ToolSet:
    """工具集"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.handler and not inspect.iscoroutinefunction(tool.handler):
            original_handler = tool.handler
            async def async_wrapper(*args, **kwargs) -> str:
                return original_handler(*args, **kwargs)
            tool.handler = async_wrapper
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_active(self) -> list[Tool]:
        return [t for t in self._tools.values() if t.active]

    def to_openai_schema(self) -> list[dict]:
        return [t.to_openai_schema() for t in self.list_active()]

    def __len__(self) -> int:
        return len(self._tools)

    def __bool__(self) -> bool:
        return len(self._tools) > 0

    def __iter__(self):
        return iter(self._tools.values())