import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict

from .state import State


class MessageMeta(BaseModel):
    """消息元数据容器：统一标签，打通 UI Timeline、Debug 和训练数据提取。"""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    step_id: int | None = None
    action_type: str | None = None
    source: str | None = None
    tool_name: str | None = None
    observation_type: str | None = None

    @property
    def is_observation(self) -> bool:
        return self.source == "observation"

    def to_dict(self) -> dict:
        d = self.model_dump(exclude_none=True)
        d.pop("extra", None)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "MessageMeta":
        if d is None:
            return cls()
        return cls(**d)


class ActionType(str, Enum):
    TOOL_CALL = "tool_call"
    PLAN = "plan"
    THOUGHT = "thought"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"
    MAX_STEPS = "max_steps"


@dataclass
class StepRecord:
    """单步执行记录"""
    step: int
    action_type: str
    thought: str | None = None
    tool_name: str | None = None
    tool_result: str | None = None
    duration_ms: float = 0.0
    error: str | None = None
    metadata: dict = field(default_factory=dict)
    trace_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "action_type": self.action_type,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_result": self.tool_result,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "metadata": self.metadata,
            "trace_id": self.trace_id,
        }


class Session:
    """会话状态管理器"""

    def __init__(self):
        self.state: State = State.IDLE
        self.messages: list = []
        self.step_count: int = 0
        self.start_time: float = 0.0

        # Trace ID：贯穿整个请求生命周期的唯一标识
        self.trace_id: str = ""
        # Runner 类型：用于 metrics 标签，由 Runner 在 reset 时注入
        self.runner_type: str = "unknown"

        # 错误熔断
        self.consecutive_errors: int = 0
        self.max_consecutive_errors: int = 3

        # 思考死循环熔断
        self.consecutive_thoughts: int = 0
        self.max_consecutive_thoughts: int = 3

        # 同工具重复调用检测
        self.consecutive_same_tool: int = 0
        self.max_consecutive_same_tool: int = 3
        self._last_tool_name: str | None = None

        self.step_records: list[StepRecord] = []
        self._last_step_start: float = 0.0

    def start(self) -> None:
        self.state = State.RUNNING
        self.start_time = time.time()
        self._last_step_start = time.time()
        self.trace_id = uuid.uuid4().hex[:8]

    def step(self) -> None:
        self.step_count += 1
        self._last_step_start = time.time()

    def done(self) -> None:
        self.state = State.DONE

    def error(self) -> None:
        self.state = State.ERROR

    def add_message(self, message) -> None:
        self.messages.append(message)

    def get_messages(self) -> list:
        return self.messages

    def record_tool_error(self) -> None:
        self.consecutive_errors += 1
        self.reset_thought_counter()

    def record_tool_success(self) -> None:
        self.consecutive_errors = 0
        self.reset_thought_counter()
        self.consecutive_same_tool = 0

    def record_llm_error(self) -> None:
        self.consecutive_errors += 1
        self.reset_thought_counter()
        self._last_tool_name = None

    def record_tool_call(self, tool_name: str) -> None:
        if tool_name == self._last_tool_name:
            self.consecutive_same_tool += 1
        else:
            self.consecutive_same_tool = 1
            self._last_tool_name = tool_name

    def record_thought(self) -> None:
        self.consecutive_thoughts += 1

    def reset_thought_counter(self) -> None:
        self.consecutive_thoughts = 0

    @property
    def is_stuck(self) -> bool:
        return (
                self.consecutive_errors >= self.max_consecutive_errors or
                self.consecutive_thoughts >= self.max_consecutive_thoughts or
                self.consecutive_same_tool >= self.max_consecutive_same_tool
        )

    @property
    def is_done(self) -> bool:
        return self.state in {State.DONE, State.ERROR}

    @property
    def elapsed_ms(self) -> float:
        if self.start_time == 0.0:
            return 0.0
        return (time.time() - self.start_time) * 1000

    @property
    def current_step_elapsed_ms(self) -> float:
        if self._last_step_start == 0.0:
            return 0.0
        return (time.time() - self._last_step_start) * 1000

    def record_step(self, record: StepRecord) -> None:
        if record.trace_id is None:
            record.trace_id = self.trace_id
        if record.duration_ms == 0.0 and self._last_step_start > 0:
            record.duration_ms = round(self.current_step_elapsed_ms, 1)
        self.step_records.append(record)

    def get_step_records(self) -> list[StepRecord]:
        return list(self.step_records)

    def build_audit_summary(self) -> dict:
        total_ms = (time.time() - self.start_time) * 1000 if self.start_time else 0
        tool_calls = [r for r in self.step_records if r.action_type == ActionType.TOOL_CALL]
        return {
            "trace_id": self.trace_id,
            "total_steps": self.step_count,
            "total_duration_ms": round(total_ms, 1),
            "tool_call_count": len(tool_calls),
            "tools_used": [r.tool_name for r in tool_calls if r.tool_name],
            "has_error": self.state == State.ERROR,
            "final_state": self.state.value,
        }

    def export_metrics(self) -> dict:
        """
        导出 Prometheus metrics 格式数据（字典形式，可直接被 metrics 收集器消费）。

        指标说明：
        - agent_steps_total: 每步执行计数（标签：runner_type, action_type）
        - agent_step_duration_ms: 每步耗时（标签：runner_type）
        - agent_tool_calls_total: 工具调用计数（标签：tool_name）
        - agent_errors_total: 错误计数
        """
        total_ms = (time.time() - self.start_time) * 1000 if self.start_time else 0
        tool_calls = [r for r in self.step_records if r.action_type == ActionType.TOOL_CALL]
        errors = [r for r in self.step_records if r.action_type == ActionType.ERROR]

        return {
            "agent_steps_total": {
                "labels": {
                    "runner_type": getattr(self, "runner_type", "unknown"),
                    "action_type": ",".join(
                        r.action_type for r in self.step_records
                    ) or "none",
                },
                "value": self.step_count,
            },
            "agent_total_duration_ms": {
                "labels": {
                    "runner_type": getattr(self, "runner_type", "unknown"),
                    "final_state": self.state.value,
                },
                "value": round(total_ms, 1),
            },
            "agent_tool_calls_total": {
                "labels": {
                    "tool_name": ",".join(
                        r.tool_name or "unknown" for r in tool_calls
                    ) or "none",
                },
                "value": len(tool_calls),
            },
            "agent_errors_total": {
                "labels": {
                    "error_type": ",".join(
                        r.action_type for r in errors
                    ) or "none",
                },
                "value": len(errors),
            },
        }