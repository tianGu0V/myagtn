import logging

from .config import ContextConfig
from .token_counter import EstimateTokenCounter, TokenCounter
from .truncator import ContextTruncator

logger = logging.getLogger(__name__)


class ContextManager:
    def __init__(
        self,
        config: ContextConfig,
        token_counter: TokenCounter | None = None,
    ):
        self.config = config
        self.token_counter = (
            token_counter
            or config.token_counter
            or EstimateTokenCounter()
        )
        self.truncator = ContextTruncator()

    async def process(self, messages: list) -> list:
        result = list(messages)

        # ── 第 1 级：按对话轮数截断 ──────────────────────────────────────────
        if self.config.max_turns > 0:
            before = len(result)
            result = self.truncator.truncate_by_turns(
                result,
                keep_most_recent_turns=self.config.max_turns,
                drop_turns=self.config.truncate_turns,
            )
            if len(result) < before:
                logger.debug("第 1 级截断：%d → %d 条消息", before, len(result))

        # ── 第 2 级 & 第 3 级：按 token 数量截断 ─────────────────────────────
        if self.config.max_tokens <= 0:
            return result

        total = self.token_counter.count_tokens(result)
        threshold = int(self.config.max_tokens * self.config.compress_threshold)

        if total <= threshold:
            return result

        logger.debug(
            "token 超阈值（%d / %d，阈值 %d），开始第 2 级截断",
            total, self.config.max_tokens, threshold,
        )

        # 第 2 级：循环丢弃最旧轮次
        for iteration in range(1, self.config.max_compress_iterations + 1):
            prev_len = len(result)
            result = self.truncator.truncate_by_dropping_oldest_turns(
                result,
                drop_turns=self.config.truncate_turns,
            )
            total = self.token_counter.count_tokens(result)

            logger.debug("第 2 级第 %d 次：%d 条消息，%d tokens", iteration, len(result), total)

            if total <= threshold:
                break

            if len(result) == prev_len:
                logger.warning("第 2 级截断无法继续收缩，提前退出")
                break
        else:
            logger.warning("第 2 级截断达到最大迭代次数（%d）仍未收敛", self.config.max_compress_iterations)

        # 第 3 级：兜底对半截断
        if total > self.config.max_tokens:
            logger.warning("第 3 级截断触发：当前 %d tokens 超过硬上限 %d", total, self.config.max_tokens)
            result = self.truncator.truncate_by_halving(result)

        return result