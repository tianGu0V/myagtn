from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .token_counter import TokenCounter


@dataclass
class ContextConfig:
    """上下文配置"""

    # 最大上下文 token 数，0 = 无限制
    max_tokens: int = 0

    # 最大保留对话轮数，-1 = 无限制（在 token 压缩前执行）
    max_turns: int = -1

    # 每次触发截断时丢弃的轮数（用于制造余量，避免反复触发）
    truncate_turns: int = 1

    # token 压缩阈值（0.0-1.0），超过此比例开始触发第 2 级
    compress_threshold: float = 0.85

    # 第 2 级最多循环执行的次数（防止极端消息无法收敛时死循环）
    max_compress_iterations: int = 10

    # Token 计数器，默认使用 EstimateTokenCounter（字符估算）
    # 可传入 TiktokenTokenCounter() 实现精确计数（需安装 tiktoken）
    token_counter: "TokenCounter | None" = None

    def __post_init__(self) -> None:
        if not (0.0 < self.compress_threshold <= 1.0):
            raise ValueError(f"compress_threshold 必须在 (0, 1] 之间，当前值：{self.compress_threshold}")
        if self.truncate_turns < 1:
            raise ValueError(f"truncate_turns 必须 >= 1，当前值：{self.truncate_turns}")