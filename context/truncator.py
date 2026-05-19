import copy
import logging
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..domain.message import Message


class ContextTruncator:
    """上下文截断器：提供具体的截断算法，并确保截断后的消息符合 LLM API 的格式要求。"""

    @staticmethod
    def _split_system_rest(messages: list) -> tuple[list, list]:
        for i, msg in enumerate(messages):
            if msg.role != "system":
                return messages[:i], messages[i:]
        return messages, []

    @staticmethod
    def _count_turns(non_system_messages: list) -> int:
        return sum(1 for m in non_system_messages if m.role == "user")

    def fix_messages(self, messages: list) -> list:
        """修复截断后可能产生的非法消息序列。

        核心规则：
        1. assistant(tool_calls) 必须紧接其对应的所有 tool 消息，缺一不可，否则整组丢弃！
        2. 没有配套 assistant 的孤立 tool 消息丢弃。
        3. 无需强行确保 user 开头，system 后直接接 assistant 是合法的。
        """
        if not messages:
            return messages

        fixed: list = []
        i = 0
        while i < len(messages):
            msg = messages[i]

            # 孤立的 tool 消息（前面没有对应的 assistant tool_calls）
            if msg.role == "tool":
                logger.debug("丢弃孤儿 tool 消息")
                i += 1
                continue

            # 遇到带有 tool_calls 的 assistant
            if msg.role == "assistant" and getattr(msg, "tool_calls", None):
                tool_calls = msg.tool_calls
                expected_ids = {tc.id if hasattr(tc, "id") else tc.get("id") for tc in tool_calls}

                # 收集紧随其后的 tool 消息
                collected_tools = []
                j = i + 1
                while j < len(messages) and messages[j].role == "tool":
                    collected_tools.append(messages[j])
                    j += 1

                # 校验 ID 是否完全匹配
                found_ids = {m.tool_call_id if hasattr(m, "tool_call_id") else m.get("tool_call_id") for m in
                             collected_tools}

                if expected_ids == found_ids and found_ids:
                    # 配对成功，保留整组
                    fixed.append(msg)
                    fixed.extend(collected_tools)
                    i = j  # 跳过已处理的 tool 消息
                else:
                    # 配对失败（截断导致部分 tool 丢失），保留 assistant 但清除 tool_calls，丢弃孤儿 tool
                    logger.debug(
                        "tool call ID 不匹配：期望 IDs %s，实际 IDs %s，保留 assistant 但清除 tool_calls",
                        expected_ids, found_ids,
                    )
                    clean_msg = copy.copy(msg)
                    clean_msg.tool_calls = None
                    fixed.append(clean_msg)
                    i = j  # 跳过已处理的 tool 消息，避免死循环
                continue

            # 普通消息（user, assistant无tool_calls, system）
            fixed.append(msg)
            i += 1

        return fixed

    def truncate_by_turns(
            self,
            messages: list,
            keep_most_recent_turns: int,
            drop_turns: int = 1,
    ) -> list:
        if keep_most_recent_turns == -1:
            return messages

        system, non_system = self._split_system_rest(messages)
        total_turns = self._count_turns(non_system)

        if total_turns <= keep_most_recent_turns:
            return messages

        num_to_keep = max(1, keep_most_recent_turns - drop_turns + 1)
        turns_seen = 0
        keep_from = len(non_system)

        for i in range(len(non_system) - 1, -1, -1):
            if non_system[i].role == "user":
                turns_seen += 1
                if turns_seen >= num_to_keep:
                    keep_from = i
                    break

        truncated = non_system[keep_from:]
        result = system + truncated  # 移除了 _ensure_starts_with_user
        return self.fix_messages(result)

    def truncate_by_dropping_oldest_turns(
            self,
            messages: list,
            drop_turns: int = 1,
    ) -> list:
        if drop_turns <= 0:
            return messages

        system, non_system = self._split_system_rest(messages)
        total_turns = self._count_turns(non_system)

        # 关键修复：只剩当前轮次时，不要清空 non_system。
        # 否则当前 user 消息会被丢弃，只剩 system message。
        if total_turns <= drop_turns:
            return messages

        turns_dropped = 0
        drop_until = 0
        for i, msg in enumerate(non_system):
            if msg.role == "user":
                turns_dropped += 1
                if turns_dropped >= drop_turns:
                    drop_until = i + 1
                    break
        truncated = non_system[drop_until:]

        result = system + truncated
        return self.fix_messages(result)

    def truncate_by_halving(self, messages: list) -> list:
        if len(messages) <= 2:
            return messages

        system, non_system = self._split_system_rest(messages)
        delete_count = len(non_system) // 2
        if delete_count == 0:
            return messages

        # 关键修复：确保最新的 user 消息一定在保留范围内。
        # 从后往前找到最后一个 user 消息，如果它在前一半，缩小删除量。
        last_user_idx = -1
        for i in range(len(non_system) - 1, -1, -1):
            if non_system[i].role == "user":
                last_user_idx = i
                break

        if last_user_idx >= 0 and last_user_idx < delete_count:
            delete_count = last_user_idx

        truncated = non_system[delete_count:]
        result = system + truncated
        return self.fix_messages(result)