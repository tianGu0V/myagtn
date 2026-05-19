"""
Agent 事件协议

统一框架输出的所有事件类型，供前端 SSE 消费者 / 调试工具 / 监控面板解析使用。
每个事件都是带类型的 dataclass，而非裸 dict。

使用方式：
    async for event in runner.step_until_done():
        match event:
            case StreamEvent() as e:
                print(e.content, end="", flush=True)
            case DoneEvent() as e:
                print(f"\n答案: {e.answer}")
            case ToolResultEvent() as e:
                print(f"  工具 {e.tool_name} → {'成功' if not e.has_error else '失败'}")
"""

from dataclasses import dataclass, field
from enum import Enum
import time


class EventType(str, Enum):
    """事件类型枚举，对应每个 yield 点"""

    # ── LLM 响应 ────────────────────────────────────────────────────────────
    STREAM = "stream"           # 流式文本增量
    THOUGHT = "thought"         # ReAct Thought 内容

    # ── 工具执行 ────────────────────────────────────────────────────────────
    TOOL_RESULT = "tool_result"  # 工具执行结果（批量）
    PLAN_STEP = "plan_step_done" # Plan 步骤完成（Plan-and-Execute）

    # ── Agent 决策 ─────────────────────────────────────────────────────────
    PLAN = "plan"               # Plan 动作（Plan-and-Execute 模式）
    PLAN_COMPLETE = "plan_complete"  # 计划执行完毕
    PLAN_CONTINUE = "plan_continue"  # 继续执行下一计划步骤
    PLAN_LIMITED = "plan_limited"    # 计划中多工具被限制为单工具

    # ── 反思与重试 ──────────────────────────────────────────────────────────
    REFLECTION = "reflection"    # 反思触发（工具失败 / 熔断）
    RETRY = "retry"             # 需要重试
    THOUGHT_INCOMPLETE = "thought_incomplete"  # 仅有 Thought，无 Action

    # ── 终止状态 ───────────────────────────────────────────────────────────
    DONE = "done"               # 最终答案
    ERROR = "error"             # 不可恢复错误
    MAX_STEPS = "max_steps"     # 达到最大步数

    # ── 重规划 ──────────────────────────────────────────────────────────────
    REPLAN = "replan"           # Plan-and-Execute 重新规划

    # ── 元事件 ─────────────────────────────────────────────────────────────
    UNKNOWN = "unknown"         # 未知类型（fallback）


# ── 事件类定义 ────────────────────────────────────────────────────────────────


@dataclass
class AgentEvent:
    """所有事件的基类，携带通用元数据"""
    event_type: EventType = EventType.UNKNOWN
    timestamp: float = field(default_factory=time.time)
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """序列化为 dict，兼容旧代码的 dict yield 方式"""
        result = {"type": self.event_type.value, **self.data}
        return result


# ── LLM 响应事件 ─────────────────────────────────────────────────────────────


@dataclass
class StreamEvent(AgentEvent):
    """流式文本增量（用于打字机效果）"""
    content: str = ""

    def __post_init__(self):
        self.event_type = EventType.STREAM
        self.data = {"content": self.content}


@dataclass
class ThoughtEvent(AgentEvent):
    """ReAct Thought 内容"""
    content: str = ""

    def __post_init__(self):
        self.event_type = EventType.THOUGHT
        self.data = {"content": self.content}


@dataclass
class ThoughtIncompleteEvent(AgentEvent):
    """仅有 Thought 无 Action（ReAct 模式）"""
    thought: str = ""

    def __post_init__(self):
        self.event_type = EventType.THOUGHT_INCOMPLETE
        self.data = {"thought": self.thought}


# ── 工具执行事件 ──────────────────────────────────────────────────────────────


@dataclass
class ToolResultEvent(AgentEvent):
    """工具批量执行结果"""
    has_error: bool = False

    def __post_init__(self):
        self.event_type = EventType.TOOL_RESULT
        self.data = {"has_error": self.has_error}


@dataclass
class PlanStepEvent(AgentEvent):
    """计划步骤完成"""
    step: int = 0

    def __post_init__(self):
        self.event_type = EventType.PLAN_STEP
        self.data = {"step": self.step}


# ── Plan-and-Execute 事件 ─────────────────────────────────────────────────────


@dataclass
class PlanEvent(AgentEvent):
    """LLM 生成了执行计划"""
    description: str = ""
    total_steps: int = 0

    def __post_init__(self):
        self.event_type = EventType.PLAN
        self.data = {"description": self.description, "total_steps": self.total_steps}


@dataclass
class PlanCompleteEvent(AgentEvent):
    """计划所有步骤执行完毕"""
    def __post_init__(self):
        self.event_type = EventType.PLAN_COMPLETE
        self.data = {}


@dataclass
class PlanContinueEvent(AgentEvent):
    """继续执行下一计划步骤"""
    next_step: int = 0

    def __post_init__(self):
        self.event_type = EventType.PLAN_CONTINUE
        self.data = {"next_step": self.next_step}


@dataclass
class PlanLimitedEvent(AgentEvent):
    """计划中多工具被限制为单工具"""
    tool: str = ""

    def __post_init__(self):
        self.event_type = EventType.PLAN_LIMITED
        self.data = {"tool": self.tool}


@dataclass
class ReplanEvent(AgentEvent):
    """需要重新规划"""
    reason: str = ""

    def __post_init__(self):
        self.event_type = EventType.REPLAN
        self.data = {"reason": self.reason}


# ── 反思与终止事件 ────────────────────────────────────────────────────────────


@dataclass
class ReflectionEvent(AgentEvent):
    """反思触发"""
    reason: str = ""

    def __post_init__(self):
        self.event_type = EventType.REFLECTION
        self.data = {"reason": self.reason}


@dataclass
class RetryEvent(AgentEvent):
    """需要重试"""
    reason: str = ""

    def __post_init__(self):
        self.event_type = EventType.RETRY
        self.data = {"reason": self.reason}


@dataclass
class DoneEvent(AgentEvent):
    """最终答案"""
    answer: str = ""

    def __post_init__(self):
        self.event_type = EventType.DONE
        self.data = {"answer": self.answer}


@dataclass
class ErrorEvent(AgentEvent):
    """错误"""
    error: str = ""

    def __post_init__(self):
        self.event_type = EventType.ERROR
        self.data = {"error": self.error}


@dataclass
class MaxStepsEvent(AgentEvent):
    """达到最大步数"""
    steps: int = 0

    def __post_init__(self):
        self.event_type = EventType.MAX_STEPS
        self.data = {"steps": self.steps}


# ── 工厂函数（兼容旧 dict yield）──────────────────────────────────────────────


def parse_event_dict(event: dict) -> AgentEvent:
    """
    将旧代码 yield 的 dict 事件解析为 AgentEvent。

    调用方可以在迁移期间用此函数兼容旧事件格式：
        async for raw_event in runner.step_until_done():
            event = parse_event_dict(raw_event)
            # 使用 event.event_type 或 isinstance 检查类型
    """
    event_type = event.get("type", "unknown")
    try:
        et = EventType(event_type)
    except ValueError:
        et = EventType.UNKNOWN

    match et:
        case EventType.STREAM:
            return StreamEvent(content=event.get("content", ""))
        case EventType.THOUGHT:
            return ThoughtEvent(content=event.get("content", ""))
        case EventType.THOUGHT_INCOMPLETE:
            return ThoughtIncompleteEvent(thought=event.get("thought", ""))
        case EventType.TOOL_RESULT:
            return ToolResultEvent(has_error=event.get("has_error", False))
        case EventType.PLAN_STEP:
            return PlanStepEvent(step=event.get("step", 0))
        case EventType.PLAN:
            return PlanEvent(
                description=event.get("description", ""),
                total_steps=event.get("total_steps", 0),
            )
        case EventType.PLAN_COMPLETE:
            return PlanCompleteEvent()
        case EventType.PLAN_CONTINUE:
            return PlanContinueEvent(next_step=event.get("next_step", 0))
        case EventType.PLAN_LIMITED:
            return PlanLimitedEvent(tool=event.get("tool", ""))
        case EventType.REPLAN:
            return ReplanEvent(reason=event.get("reason", ""))
        case EventType.REFLECTION:
            return ReflectionEvent(reason=event.get("reason", ""))
        case EventType.RETRY:
            return RetryEvent(reason=event.get("reason", ""))
        case EventType.DONE:
            return DoneEvent(answer=event.get("answer", ""))
        case EventType.ERROR:
            return ErrorEvent(error=event.get("error", ""))
        case EventType.MAX_STEPS:
            return MaxStepsEvent(steps=event.get("steps", 0))
        case _:
            return AgentEvent(event_type=et, data=event)
