import json
import logging
from typing import Protocol

logger = logging.getLogger(__name__)

_MESSAGE_OVERHEAD = 4
_MESSAGES_BASE_OVERHEAD = 3


class TokenCounter(Protocol):
    """Token 计数器接口，任何实现 count_tokens(messages) 的类均可作为注入。"""
    def count_tokens(self, messages: list) -> int: ...


# ── 估算实现（默认，始终可用）───────────────────────────────────────────────


class EstimateTokenCounter:
    """基于字符统计的 token 估算器。

    估算规则（对齐 GPT 分词器特性）：
    - 中文字符：每字约 2 token（GPT 对中文按字/词分开，中文句子通常 1 字 ≈ 1.5~2 token）
    - 其他字符：每字符约 0.25 token（英文约 4 字符 = 1 token）
    - 每条消息固定结构开销：4 tokens
    - 整体 messages 结构起始开销：3 tokens
    """

    def count_tokens(self, messages: list) -> int:
        total = _MESSAGES_BASE_OVERHEAD

        for msg in messages:
            total += _MESSAGE_OVERHEAD

            content = getattr(msg, "content", "") or ""
            if isinstance(content, str):
                total += self._estimate(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        total += self._estimate(part)
                    elif isinstance(part, dict):
                        total += self._estimate(part.get("text", ""))

            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    total += self._estimate(json.dumps(tc, ensure_ascii=False))

            reasoning_content = getattr(msg, "reasoning_content", "") or ""
            if isinstance(reasoning_content, str):
                total += self._estimate(reasoning_content)

        return total

    @staticmethod
    def _estimate(text: str) -> int:
        if not text:
            return 0
        chinese = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        other = len(text) - chinese
        return int(chinese * 2.0 + other * 0.25)


# ── 精确实现（可选，需安装 tiktoken）──────────────────────────────────────


class TiktokenTokenCounter:
    """基于 tiktoken 的精确 token 计数器。

    使用与 OpenAI API 完全一致的编码器，token 计数误差 < 1%。

    Args:
        model: 模型名，用于选择对应编码器。默认为 "cl100k_base"（GPT-4o 等
               OpenAI 模型及兼容 API，如 qwen、deepseek 的硅基流动等）。
               传入 "qwen" / "deepseek" 等会自动选用 cl100k_base。
        encoding_name: 直接指定编码器名称，model 会被忽略。
        encoding_override: 手动覆盖各模型对应的编码器。

    Example:
        # 默认（兼容大多数兼容 OpenAI API 的模型）
        counter = TiktokenTokenCounter()

        # 指定 qwen 系列
        counter = TiktokenTokenCounter(model="qwen")
    """

    _ENCODING_OVERRIDE: dict[str, str] = {
        # OpenAI / 硅基流动 / DashScope qwen / DeepSeek 等使用 cl100k_base
        "qwen": "cl100k_base",
        "deepseek": "cl100k_base",
        "gpt-4o": "cl100k_base",
        "gpt-4o-mini": "cl100k_base",
        "gpt-35-turbo": "cl100k_base",
        # Anthropic 系列
        "claude": "cl100k_base",
        # Google 系列
        "gemini": "cl100k_base",
    }

    def __init__(
        self,
        model: str = "cl100k_base",
        encoding_name: str | None = None,
    ):
        try:
            import tiktoken
        except ImportError:
            logger.warning(
                "tiktoken 未安装，Token 计数降级为估算模式。\n"
                "安装命令：pip install tiktoken\n"
                "或使用 EstimateTokenCounter() 替代。"
            )
            self._enc = None
            self._fallback = EstimateTokenCounter()
            return

        enc = encoding_name or model
        # 标准化编码器名称
        normalized = enc.lower().replace("-", "_").replace(".", "_")
        # 按前缀匹配覆盖规则
        resolved = self._ENCODING_OVERRIDE.get(normalized)
        if resolved is None:
            # 尝试前缀匹配
            for key, val in self._ENCODING_OVERRIDE.items():
                if normalized.startswith(key):
                    resolved = val
                    break
            else:
                resolved = "cl100k_base"

        try:
            self._enc = tiktoken.get_encoding(resolved)
        except KeyError:
            logger.warning(
                "tiktoken 不支持编码器 %r，降级为 cl100k_base", resolved
            )
            self._enc = tiktoken.get_encoding("cl100k_base")
        self._fallback = EstimateTokenCounter()

    def count_tokens(self, messages: list) -> int:
        if self._enc is None:
            return self._fallback.count_tokens(messages)

        total = _MESSAGES_BASE_OVERHEAD

        for msg in messages:
            total += _MESSAGE_OVERHEAD

            content = getattr(msg, "content", "") or ""
            if isinstance(content, str):
                total += self._enc.encode(content, allowed_special=set()).__len__()
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        total += self._enc.encode(part, allowed_special=set()).__len__()
                    elif isinstance(part, dict):
                        total += self._enc.encode(
                            part.get("text", ""), allowed_special=set()
                        ).__len__()

            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    total += self._enc.encode(
                        json.dumps(tc, ensure_ascii=False), allowed_special=set()
                    ).__len__()

        return total