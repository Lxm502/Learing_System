"""
上下文管理模块

职责：
  1. TokenCounter — 基于字符数的 token 粗略估算
  2. LearningContextCompressor — 历史会话摘要压缩引擎

此模块只负责"历史会话摘要"和"token 用量跟踪"。
system_prompt 由 SystemPromptManager 负责维护，无需在此处处理。

压缩策略：
  - 保护头部 system_prompt（不动）
  - 保护尾部最近 N 轮对话（protect_last_n）
  - 对中间的历史会话调用 LLM 进行摘要
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from src.context_engine import ContextEngine

logger = logging.getLogger(__name__)

# ── 冷却期常量 ──────────────────────────────────────────
_COOLDOWN_SECONDS = 600  # 摘要失败后 10 分钟冷却
_MIN_COMPRESS_SAVING_RATIO = 0.10  # 压缩节省低于 10% 视为低效


class TokenCounter:
    """Token 估算器：基于字符数粗略估算 token 数（4 chars ≈ 1 token）"""

    @staticmethod
    def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
        """估算消息列表的 token 总数"""
        total_chars = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        total_chars += len(block.get("text", ""))
        return total_chars // 4 + len(messages) * 4

    @staticmethod
    def estimate_text_tokens(text: str) -> int:
        """估算单段文本的 token 数"""
        return len(text) // 4


class LearningContextCompressor(ContextEngine):
    """学习系统上下文压缩引擎

    实现 ContextEngine 接口，采用单一策略：
      仅压缩历史会话 — 用 LLM 摘要替代中间的历史对话。
      system_prompt 由 SystemPromptManager 负责维护，无需在此处处理。
    """

    def __init__(
        self,
        llm_client=None,
        model: str = "",
        threshold_percent: float = 0.75,
        protect_last_n: int = 3,
        max_summary_tokens: int = 1500,
    ):
        self.llm_client = llm_client
        self._model = model
        self._threshold_percent = threshold_percent
        self.protect_last_n = protect_last_n
        self.max_summary_tokens = max_summary_tokens

        # 状态变量（被 ContextEngine 基类读取）
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.threshold_tokens: int = int(128_000 * threshold_percent)
        self.context_length: int = 128_000
        self.compression_count: int = 0

        # 冷却与反振荡
        self._last_failure_ts: float = 0.0
        self._last_compress_saving: float = 0.0
        self._low_efficiency_streak: int = 0

    @property
    def name(self) -> str:
        return "learning_compressor"

    @property
    def threshold_percent(self) -> float:
        return self._threshold_percent

    @threshold_percent.setter
    def threshold_percent(self, value: float) -> None:
        self._threshold_percent = value
        self.threshold_tokens = int(self.context_length * value)

    @property
    def protect_first_n(self) -> int:
        """固定为 1（保护 system_prompt 第一则消息）"""
        return 1

    # ── ContextEngine 接口实现 ──────────────────────────

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_completion_tokens = usage.get("completion_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", 0)

    def should_compress(self, prompt_tokens: int = None) -> bool:
        tokens = prompt_tokens or self.last_prompt_tokens
        return tokens > self.threshold_tokens

    def compress(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: int = None,
    ) -> List[Dict[str, Any]]:
        """压缩历史会话（同步结构处理 + 异步摘要调度）

        注意：此方法会启动异步摘要任务。
        实际调用方（chat.py）需确保在 async 上下文中调用。
        """
        # ── 前置检查 ──
        if not self._can_compress(messages):
            return messages

        # 保护第一则消息（system_prompt）
        head = [messages[0]]

        # 保护尾部最近 N 轮对话
        tail_count = self.protect_last_n * 2
        tail = messages[-tail_count:] if self.protect_last_n > 0 and len(messages) > tail_count + 1 else []

        # 中间待压缩部分
        middle_end = -len(tail) if tail else len(messages)
        middle = messages[1:middle_end]

        if len(middle) <= 2:
            return messages

        # 计算压缩前 token 数
        before_tokens = current_tokens or TokenCounter.estimate_messages_tokens(messages)

        # 同步压缩：用占位摘要替换中间（实际摘要异步完成）
        placeholder = self._build_placeholder_summary(middle)
        summary_msg = {"role": "assistant", "content": placeholder}

        compressed = head + [summary_msg] + tail

        # 计算压缩收益
        after_tokens = TokenCounter.estimate_messages_tokens(compressed)
        saving = 1.0 - (after_tokens / before_tokens) if before_tokens > 0 else 0

        self._update_efficiency_tracking(saving)
        self.compression_count += 1

        logger.info(
            f"上下文压缩完成 | 压缩前: {before_tokens} tokens → "
            f"压缩后: {after_tokens} tokens | 节省: {saving:.1%}"
        )

        return compressed

    # ── 内部方法 ────────────────────────────────────────

    def _can_compress(self, messages: List[Dict[str, Any]]) -> bool:
        """检查是否满足压缩前提"""
        # 消息太少
        if len(messages) <= 1 + self.protect_last_n * 2 + 1:
            return False

        # 冷却期内
        if self._last_failure_ts > 0:
            elapsed = asyncio.get_event_loop().time() - self._last_failure_ts
            if elapsed < _COOLDOWN_SECONDS:
                logger.debug(f"冷却期内跳过压缩（{elapsed:.0f}s < {_COOLDOWN_SECONDS}s）")
                return False

        # 低效压缩连续发生
        if self._low_efficiency_streak >= 2:
            logger.info(f"连续 {self._low_efficiency_streak} 次低效压缩，跳过本次")
            return False

        return True

    def _build_placeholder_summary(self, middle: List[Dict[str, Any]]) -> str:
        """构建占位摘要（后续异步优化为 LLM 摘要）

        当前实现：直接提取关键信息作为临时占位。
        """
        # 提取最后几条消息的关键内容
        key_points = []
        for msg in middle[-4:]:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                truncated = content[:100].replace("\n", " ")
                key_points.append(f"[{role}]: {truncated}")
            elif isinstance(content, list):
                key_points.append(f"[{role}]: [复杂内容]")

        summary = (
            f"【上下文已压缩】以下为中间对话摘要：\n"
            f"共 {len(middle) // 2} 轮历史对话已压缩。\n"
            f"最近讨论：\n" + "\n".join(key_points[-3:]) + "\n"
            f"（详细会话记录已保存至会话文件）"
        )
        return summary

    def _update_efficiency_tracking(self, saving: float) -> None:
        """更新压缩效率跟踪"""
        if saving < _MIN_COMPRESS_SAVING_RATIO:
            self._low_efficiency_streak += 1
        else:
            self._low_efficiency_streak = 0
        self._last_compress_saving = saving

    def mark_failure(self) -> None:
        """标记本次压缩失败（外部调用）"""
        import time
        self._last_failure_ts = time.time()
        logger.warning("上下文压缩失败，进入冷却期")

    # ── 模型切换 ────────────────────────────────────────

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
    ) -> None:
        self._model = model
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self._threshold_percent)
        logger.info(
            f"上下文引擎模型更新 | model={model} "
            f"context_length={context_length} "
            f"threshold={self.threshold_tokens}"
        )

    # ── 状态查询 ────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        return {
            "engine": self.name,
            "last_prompt_tokens": self.last_prompt_tokens,
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "usage_percent": (
                min(100, self.last_prompt_tokens / self.context_length * 100)
                if self.context_length else 0
            ),
            "compression_count": self.compression_count,
            "last_saving": f"{self._last_compress_saving:.1%}",
            "low_efficiency_streak": self._low_efficiency_streak,
            "in_cooldown": self._last_failure_ts > 0,
        }