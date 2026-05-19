from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .message import Message


class Action(ABC):
    """Action 基类 - LLM 输出意图的显式建模。"""

    @abstractmethod
    def to_message(self, step_id: int | None = None) -> "Message":
        """将 Action 转换为 Message，并注入 step_id 形成追踪链路"""
        raise NotImplementedError


@dataclass
class FinalAnswer(Action):
    """意图：LLM 得出了最终结论"""
    text: str

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta
        return Message(
            role="assistant",
            content=self.text,
            meta=MessageMeta(step_id=step_id, action_type="final_answer")
        )


@dataclass
class ToolCalls(Action):
    """意图：LLM 需要调用外部工具"""
    tool_calls: list[dict]

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta
        return Message(
            role="assistant",
            content=None,
            tool_calls=self.tool_calls,
            meta=MessageMeta(step_id=step_id, action_type="tool_call")
        )


@dataclass
class Plan(Action):
    """意图：Plan-and-Execute 模式下，LLM 一次性生成了完整的执行计划。"""
    description: str
    """人类可读的计划摘要（如 "Step 1: 搜索信息 → Step 2: 汇总结果"）"""
    steps: list[dict]
    """计划中的工具调用列表，每个元素为 tool_call dict"""
    completed_steps: int = 0
    """已完成的步骤数（从 0 开始，恢复执行时跳过已完成的）"""

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta
        plan_text = self.description
        if self.steps:
            steps_text = "\n".join(
                f"{i+1}. {tc.get('function', {}).get('name', '?')}"
                for i, tc in enumerate(self.steps)
            )
            plan_text = f"Plan:\n{steps_text}\n\nSummary: {self.description}"
        return Message(
            role="assistant",
            content=plan_text,
            meta=MessageMeta(step_id=step_id, action_type="plan")
        )


@dataclass
class ThoughtAction(Action):
    """意图：ReAct 模式下仅有 Thought，没有后续 Action。"""
    thought: str

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta
        return Message(
            role="assistant",
            content=f"Thought: {self.thought}",
            meta=MessageMeta(step_id=step_id, action_type="thought")
        )


@dataclass
class RetryAction(Action):
    """意图：需要重试当前步骤（如工具执行失败）"""
    reason: str
    tool_call_id: str | None = None
    tool_name: str | None = None

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta

        # 工具执行失败：必须以 tool 角色回复，否则 API 报 400
        if self.tool_call_id:
            return Message(
                role="tool",
                content=f"Tool execution failed, please retry or try another tool. Reason: {self.reason}",
                tool_call_id=self.tool_call_id,
                meta=MessageMeta(
                    step_id=step_id,
                    action_type="retry",
                    source="observation",
                    tool_name=self.tool_name
                )
            )

        # 兜底：非工具相关的重试，用 system 角色提示
        return Message(
            role="system",
            content=f"Previous step failed ({self.reason}). Please retry.",
            meta=MessageMeta(step_id=step_id, action_type="retry")
        )


@dataclass
class ErrorReply(Action):
    """意图：LLM 输出解析失败或发生错误"""
    error: str
    tool_call_id: str | None = None
    tool_name: str | None = None

    def to_message(self, step_id: int | None = None) -> "Message":
        from .message import Message, MessageMeta

        # 残缺 tool_calls：API 依然在等 tool 消息，必须补位
        if self.tool_call_id:
            return Message(
                role="tool",
                content=f"Error parsing your tool call arguments: {self.error}. Please check your output format.",
                tool_call_id=self.tool_call_id,
                meta=MessageMeta(
                    step_id=step_id,
                    action_type="error",
                    source="observation",
                    tool_name=self.tool_name
                )
            )

        # 普通解析错误：用 user 角色作为错误反馈消息
        # 不使用 system 角色，因为在 tool_calls 模式下 system 消息出现在当前轮最前面，
        # 会打断 assistant → tool 的交替节奏，LLM 容易困惑
        return Message(
            role="user",
            content=f"Error: {self.error}. Please correct your response and try again.",
            meta=MessageMeta(step_id=step_id, action_type="error")
        )