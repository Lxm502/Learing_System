"""
上下文管理模块测试

覆盖范围：
  1. TokenCounter — 消息列表/文本的 token 估算
  2. LearningContextCompressor — 上下文压缩引擎核心逻辑
     - 初始化与状态
     - should_compress 决策
     - compress 压缩执行
     - 冷却机制与低效压缩跟踪
     - 模型更新与状态查询

对应模块：src/context_manager.py, src/context_engine.py
"""
import json
import pytest
import time
from unittest.mock import MagicMock, patch
from pathlib import Path


# =====================================================================
# TokenCounter 测试
# =====================================================================

class TestTokenCounter:
    """TokenCounter 估算器测试"""

    def test_estimate_messages_tokens_empty(self):
        """测试空消息列表"""
        from src.context_manager import TokenCounter
        tokens = TokenCounter.estimate_messages_tokens([])
        assert tokens == 0

    def test_estimate_messages_tokens_simple(self):
        """测试简单消息列表"""
        from src.context_manager import TokenCounter
        messages = [
            {"role": "system", "content": "You are a tutor"},
            {"role": "user", "content": "Hello"},
        ]
        tokens = TokenCounter.estimate_messages_tokens(messages)
        # "You are a tutor" = 15 chars, "Hello" = 5 chars, 2 msgs * 4 overhead = 8
        # total_chars = 20, tokens = 20//4 + 8 = 13
        assert tokens == 13

    def test_estimate_messages_tokens_list_content(self):
        """测试 content 为列表的消息"""
        from src.context_manager import TokenCounter
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "describe this image"}]},
        ]
        tokens = TokenCounter.estimate_messages_tokens(messages)
        # total_chars = 18, tokens = 18//4 + 4 = 8
        assert tokens == 8

    def test_estimate_messages_tokens_mixed_content(self):
        """测试混合 content 类型的消息"""
        from src.context_manager import TokenCounter
        messages = [
            {"role": "user", "content": "plain text"},
            {"role": "assistant", "content": [{"type": "text", "text": "rich content"}]},
        ]
        tokens = TokenCounter.estimate_messages_tokens(messages)
        # "plain text" = 10 chars, "rich content" = 12 chars, total = 22, 22//4=5, + 2*4=8 => 13
        assert tokens == 13

    def test_estimate_messages_tokens_none_content(self):
        """测试 content 为 None 的消息应安全处理"""
        from src.context_manager import TokenCounter
        messages = [
            {"role": "user", "content": None},
            {"role": "assistant", "content": "valid"},
        ]
        tokens = TokenCounter.estimate_messages_tokens(messages)
        # None is not str or list, skipped. "valid" = 5 chars. tokens = 5//4 + 8 = 9
        assert tokens == 9

    def test_estimate_text_tokens(self):
        """测试单段文本 token 估算"""
        from src.context_manager import TokenCounter
        text = "Hello, world! This is a test."
        tokens = TokenCounter.estimate_text_tokens(text)
        # 29 chars // 4 = 7
        assert tokens == 7

    def test_estimate_text_tokens_empty(self):
        """测试空文本"""
        from src.context_manager import TokenCounter
        assert TokenCounter.estimate_text_tokens("") == 0

    def test_estimate_text_tokens_cyrillic(self):
        """测试非ASCII文本（中文字符）"""
        from src.context_manager import TokenCounter
        text = "Python变量用于存储数据"
        tokens = TokenCounter.estimate_text_tokens(text)
        # 12 chars // 4 = 3
        assert tokens == 3

    def test_estimate_large_message_list(self):
        """测试大量消息的估算性能与正确性"""
        from src.context_manager import TokenCounter
        messages = []
        for i in range(100):
            messages.append({"role": "user", "content": f"This is message number {i}"})
            messages.append({"role": "assistant", "content": f"Response to message {i}"})

        tokens = TokenCounter.estimate_messages_tokens(messages)
        # 200 messages, each with ~20-25 chars
        assert tokens > 0
        assert tokens < 5000  # 合理范围


# =====================================================================
# LearningContextCompressor 测试
# =====================================================================

class TestLearningContextCompressorInit:
    """压缩引擎初始化测试"""

    def test_default_init(self):
        """测试默认初始化参数"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        assert compressor.name == "learning_compressor"
        assert compressor.last_prompt_tokens == 0
        assert compressor.last_completion_tokens == 0
        assert compressor.last_total_tokens == 0
        assert compressor.threshold_tokens == int(128_000 * 0.75)
        assert compressor.context_length == 128_000
        assert compressor.compression_count == 0
        assert compressor.protect_last_n == 3
        assert compressor.max_summary_tokens == 1500
        assert compressor.threshold_percent == 0.75

    def test_custom_init(self):
        """测试自定义初始化参数"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(
            llm_client="mock_client",
            model="custom-model",
            threshold_percent=0.85,
            protect_last_n=5,
            max_summary_tokens=2000,
        )

        assert compressor.llm_client == "mock_client"
        assert compressor._model == "custom-model"
        assert compressor.threshold_percent == 0.85
        assert compressor.threshold_tokens == int(128_000 * 0.85)
        assert compressor.protect_last_n == 5
        assert compressor.max_summary_tokens == 2000

    def test_threshold_percent_setter(self):
        """测试 threshold_percent setter"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        compressor.threshold_percent = 0.50
        assert compressor.threshold_percent == 0.50
        assert compressor.threshold_tokens == int(128_000 * 0.50)

    def test_protect_first_n_is_one(self):
        """测试 protect_first_n 固定为 1"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        assert compressor.protect_first_n == 1


class TestLearningContextCompressorUpdate:
    """update_from_response 测试"""

    def test_update_from_response(self):
        """测试正常更新 token 用量"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        compressor.update_from_response({
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700,
        })

        assert compressor.last_prompt_tokens == 500
        assert compressor.last_completion_tokens == 200
        assert compressor.last_total_tokens == 700

    def test_update_from_response_partial(self):
        """测试部分更新"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        compressor.update_from_response({"prompt_tokens": 100})
        assert compressor.last_prompt_tokens == 100
        assert compressor.last_completion_tokens == 0
        assert compressor.last_total_tokens == 0

    def test_update_from_response_empty(self):
        """测试空字典更新"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        compressor.update_from_response({})

        assert compressor.last_prompt_tokens == 0
        assert compressor.last_completion_tokens == 0
        assert compressor.last_total_tokens == 0


class TestLearningContextCompressorShouldCompress:
    """should_compress 测试"""

    def test_should_compress_under_threshold(self):
        """测试低于阈值不应压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        # 默认 context_length=128000, threshold=96000
        assert compressor.should_compress(prompt_tokens=50000) is False

    def test_should_compress_over_threshold(self):
        """测试超过阈值应压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        # 96001 > 96000
        assert compressor.should_compress(prompt_tokens=96001) is True

    def test_should_compress_at_threshold_boundary(self):
        """测试在阈值边界的行为"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        threshold = compressor.threshold_tokens
        # 正好等于阈值，不压缩
        assert compressor.should_compress(prompt_tokens=threshold) is False
        # 超过 1 个 token，压缩
        assert compressor.should_compress(prompt_tokens=threshold + 1) is True

    def test_should_compress_uses_last_prompt_tokens(self):
        """测试不传参时使用 last_prompt_tokens"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        compressor.update_from_response({"prompt_tokens": 50000})
        assert compressor.should_compress() is False

        compressor.update_from_response({"prompt_tokens": 97000})
        assert compressor.should_compress() is True

    def test_should_compress_preflight_default_false(self):
        """测试默认 preflight 返回 False"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        assert compressor.should_compress_preflight([]) is False


class TestLearningContextCompress:
    """compress 核心逻辑测试"""

    def _make_messages(self, n_rounds: int) -> list:
        """生成 N 轮对话消息"""
        messages = [{"role": "system", "content": "You are a tutor."}]
        for i in range(n_rounds):
            messages.append({"role": "user", "content": f"Question {i+1}"})
            messages.append({"role": "assistant", "content": f"Answer {i+1}"})
        return messages

    def test_compress_skipped_too_few_messages(self):
        """测试消息太少时跳过压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = self._make_messages(3)  # 1 system + 3 user + 3 assistant = 7
        result = compressor.compress(messages)
        assert result == messages  # 原样返回

    def test_compress_basic(self):
        """测试基本的压缩流程"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = self._make_messages(6)  # 1 + 12 = 13 条

        result = compressor.compress(messages)

        # 压缩后应包含: system + 1 summary + tail (2*2=4条)
        assert len(result) < len(messages)
        assert result[0]["role"] == "system"  # 头部保护
        # 检查尾部对话被保护（最近 2 轮 = 4 条）
        assert result[-1]["role"] == "assistant"
        assert result[-2]["role"] == "user"
        # 中间应有一个 summary 消息
        summary_roles = [m for m in result if "上下文已压缩" in (m.get("content", "") or "")]
        assert len(summary_roles) >= 1

    def test_compress_protects_last_n_rounds(self):
        """测试尾部 N 轮对话被保护"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=3)
        messages = self._make_messages(10)  # 1 + 20 = 21 条

        result = compressor.compress(messages)

        # 尾部 3 轮 = 6 条消息应被完全保留
        expected_tail = messages[-6:]
        actual_tail = result[-6:]
        assert actual_tail == expected_tail

    def test_compress_preserves_system_prompt(self):
        """测试 system prompt 始终被保护"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = self._make_messages(8)

        result = compressor.compress(messages)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are a tutor."

    def test_compress_increments_counter(self):
        """测试压缩计数器递增"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = self._make_messages(8)

        assert compressor.compression_count == 0
        compressor.compress(messages)
        assert compressor.compression_count == 1
        compressor.compress(messages)
        assert compressor.compression_count == 2

    def test_compress_zero_protect_last_n(self):
        """测试 protect_last_n=0 时只保护 system prompt"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=0)
        messages = self._make_messages(6)  # 13 条

        result = compressor.compress(messages)
        # 应该只保留 system + summary
        assert len(result) >= 2
        assert result[0]["role"] == "system"

    def test_compress_summary_contains_key_info(self):
        """测试占位摘要包含关键对话信息"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = self._make_messages(6)

        result = compressor.compress(messages)
        summary_msg = [m for m in result if m["role"] == "assistant" and "上下文已压缩" in m["content"]]
        assert len(summary_msg) == 1
        content = summary_msg[0]["content"]
        assert "共" in content
        assert "历史对话已压缩" in content
        assert "最近讨论" in content

    def test_compress_no_middle_messages(self):
        """测试中间没有可压缩消息时返回原列表"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=1)
        # 1 system + 2 user + 2 assistant = 5, 中间只有 1 user+1 assistant=2条, 不够
        messages = self._make_messages(2)
        result = compressor.compress(messages)
        assert result == messages

    def test_compress_with_estimated_tokens(self):
        """测试传入 current_tokens 时保存收益计算"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = self._make_messages(8)

        result = compressor.compress(messages, current_tokens=5000)
        # 确保至少产生了压缩
        assert len(result) < len(messages)
        assert compressor._last_compress_saving > 0

    def test_compress_low_efficiency_tracking(self):
        """测试低效压缩跟踪"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = self._make_messages(8)

        # 多次压缩应跟踪效率
        for _ in range(5):
            compressor.compress(messages)

        # 效率跟踪变量存在且合理
        assert hasattr(compressor, '_low_efficiency_streak')
        assert hasattr(compressor, '_last_compress_saving')

    def test_compress_realistic_scenario(self):
        """模拟真实场景：大量历史消息"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=3)
        messages = self._make_messages(20)  # 1 + 40 = 41 条消息

        result = compressor.compress(messages)

        # system 1 + summary 1 + tail 6 = 8 条
        assert len(result) <= 10
        assert result[0]["role"] == "system"

        # 验证最后 6 条与原始一致
        assert result[-6:] == messages[-6:]


def _make_messages_list(compressor, rounds: int) -> list:
    """模块级辅助方法：生成消息列表"""
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(rounds):
        msgs.append({"role": "user", "content": f"q{i+1}"})
        msgs.append({"role": "assistant", "content": f"a{i+1}"})
    return msgs


class TestLearningContextCompressorCanCompress:
    """_can_compress 前置检查测试"""

    def test_can_compress_true(self):
        """测试满足压缩条件"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "q4"}, {"role": "assistant", "content": "a4"},
        ]
        assert compressor._can_compress(messages) is True

    def test_can_compress_false_too_few(self):
        """测试消息太少不能压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"},
        ]
        assert compressor._can_compress(messages) is False

    def test_can_compress_false_cooldown(self):
        """测试冷却期内不能压缩"""
        import time as time_module
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = _make_messages_list(compressor, rounds=6)

        # 标记失败进入冷却
        compressor.mark_failure()
        assert compressor._can_compress(messages) is False

    def test_can_compress_false_low_efficiency(self):
        """测试连续低效压缩后跳过"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = _make_messages_list(compressor, rounds=6)

        # 模拟多次低效压缩
        compressor._low_efficiency_streak = 2
        assert compressor._can_compress(messages) is False

    def test_can_compress_recovers_after_streak_reset(self):
        """测试低效计数重置后恢复压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = _make_messages_list(compressor, rounds=6)

        compressor._low_efficiency_streak = 2
        assert compressor._can_compress(messages) is False

        # 重置后可以压缩
        compressor._low_efficiency_streak = 0
        assert compressor._can_compress(messages) is True


class TestLearningContextCompressorCooldown:
    """冷却和失败处理测试"""

    def test_mark_failure_sets_timestamp(self):
        """测试 mark_failure 设置时间戳"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        before = time.time()
        compressor.mark_failure()
        assert compressor._last_failure_ts >= before

    def test_mark_failure_multiple_calls(self):
        """测试多次标记失败更新时间戳"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        compressor.mark_failure()
        ts1 = compressor._last_failure_ts
        time.sleep(0.001)
        compressor.mark_failure()
        ts2 = compressor._last_failure_ts
        assert ts2 > ts1

    def test_cooldown_prevents_compress(self):
        """测试冷却期内 compress 返回原列表"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = _make_messages_list(compressor, rounds=8)

        # 标记失败，使 _last_failure_ts > 0
        compressor.mark_failure()
        # 设置一个很大的 _last_failure_ts（未来的时间戳），确保冷却期内
        import time
        compressor._last_failure_ts = time.time() + 3600  # 1小时后
        result = compressor.compress(messages)
        assert result == messages  # 冷却期内不压缩


class TestLearningContextCompressorEfficiency:
    """压缩效率跟踪测试"""

    def test_low_efficiency_streak_increments(self):
        """测试低效压缩连续计数"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        compressor._low_efficiency_streak = 0

        compressor._update_efficiency_tracking(0.05)  # < 10%
        assert compressor._low_efficiency_streak == 1

        compressor._update_efficiency_tracking(0.03)
        assert compressor._low_efficiency_streak == 2

    def test_efficient_compress_resets_streak(self):
        """测试高效压缩重置低效计数"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        compressor._low_efficiency_streak = 2

        compressor._update_efficiency_tracking(0.30)  # > 10%
        assert compressor._low_efficiency_streak == 0

    def test_saving_at_threshold(self):
        """测试刚好在阈值边界的行为"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        compressor._low_efficiency_streak = 1

        compressor._update_efficiency_tracking(0.10)  # = 10%, 不低于阈值
        assert compressor._low_efficiency_streak == 0

    def test_low_efficiency_tracking_saving_value(self):
        """测试跟踪的 saving 值正确"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()

        compressor._update_efficiency_tracking(0.50)
        assert compressor._last_compress_saving == 0.50


class TestLearningContextCompressorModel:
    """模型更新测试"""

    def test_update_model(self):
        """测试更新模型配置"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)

        compressor.update_model(
            model="new-model",
            context_length=32000,
            base_url="https://new.api.com",
            api_key="new-key",
            provider="new-provider",
        )

        assert compressor._model == "new-model"
        assert compressor.context_length == 32000
        assert compressor.threshold_tokens == int(32000 * 0.75)

    def test_update_model_threshold_percent_preserved(self):
        """测试更新模型时 threshold_percent 保持不变"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.50)

        compressor.update_model("new-model", context_length=64000)
        assert compressor.threshold_percent == 0.50
        assert compressor.threshold_tokens == int(64000 * 0.50)


class TestLearningContextCompressorStatus:
    """状态查询测试"""

    def test_get_status_default(self):
        """测试默认状态"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        status = compressor.get_status()

        assert status["engine"] == "learning_compressor"
        assert status["last_prompt_tokens"] == 0
        assert status["compression_count"] == 0
        assert status["last_saving"] == "0.0%"
        assert status["in_cooldown"] is False

    def test_get_status_after_compression(self):
        """测试压缩后的状态"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = [
            {"role": "system", "content": "sys"},
        ]
        for i in range(6):
            messages.append({"role": "user", "content": f"q{i+1}"})
            messages.append({"role": "assistant", "content": f"a{i+1}"})

        compressor.compress(messages, current_tokens=2000)

        status = compressor.get_status()
        assert status["compression_count"] == 1
        assert status["last_saving"] != "0.0%"

    def test_get_status_usage_percent(self):
        """测试 usage_percent 计算"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(threshold_percent=0.75)
        compressor.update_from_response({
            "prompt_tokens": 64000,  # 50% of 128000
            "completion_tokens": 1000,
            "total_tokens": 65000,
        })

        status = compressor.get_status()
        assert status["usage_percent"] == 50.0

    def test_get_status_zero_context_length(self):
        """测试 context_length 为 0 时 usage_percent 为 0"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        compressor.context_length = 0
        compressor.update_from_response({"prompt_tokens": 1000})

        status = compressor.get_status()
        assert status["usage_percent"] == 0


class TestLearningContextCompressorFailureHandling:
    """压缩失败场景测试"""

    def test_compress_empty_messages(self):
        """测试空消息列表"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        result = compressor.compress([])
        assert result == []

    def test_compress_only_system(self):
        """测试只有 system 消息"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor()
        messages = [{"role": "system", "content": "sys"}]
        result = compressor.compress(messages)
        assert result == messages

    def test_compress_system_and_one_round(self):
        """测试只有 system + 一轮对话"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=1)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = compressor.compress(messages)
        assert result == messages

    def test_multiple_compressions_same_messages(self):
        """测试对相同消息多次压缩"""
        from src.context_manager import LearningContextCompressor
        compressor = LearningContextCompressor(protect_last_n=2)
        messages = [
            {"role": "system", "content": "sys"},
        ]
        for i in range(8):
            messages.append({"role": "user", "content": f"q{i+1}"})
            messages.append({"role": "assistant", "content": f"a{i+1}"})

        r1 = compressor.compress(messages)
        r2 = compressor.compress(messages)

        # 两次压缩结果结构一致
        assert len(r1) == len(r2)
        assert r1[0] == r2[0]  # system 相同


class TestChatFlowIntegration:
    """聊天流程中上下文管理的集成测试

    模拟 chat.py 中消息组装 → 压缩检测 → 压缩执行 → 状态更新的完整链路
    """

    def test_full_context_flow_without_compression(self):
        """测试完整流程但无需压缩"""
        from src.context_manager import LearningContextCompressor, TokenCounter

        compressor = LearningContextCompressor(threshold_percent=0.75)

        # 模拟消息组装（少量消息）
        messages = [
            {"role": "system", "content": "You are a Python tutor."},
            {"role": "user", "content": "What is a variable?"},
            {"role": "assistant", "content": "A variable stores data."},
            {"role": "user", "content": "Give an example"},
        ]

        prompt_tokens = TokenCounter.estimate_messages_tokens(messages)
        compressor.update_from_response({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 50,
            "total_tokens": prompt_tokens + 50,
        })

        assert compressor.should_compress(prompt_tokens) is False
        status = compressor.get_status()
        assert status["compression_count"] == 0

    def test_full_context_flow_with_compression(self):
        """测试完整流程且触发压缩"""
        from src.context_manager import LearningContextCompressor, TokenCounter

        compressor = LearningContextCompressor(threshold_percent=0.50, protect_last_n=2)
        # 确保无冷却/低效限制干扰
        compressor._last_failure_ts = 0
        compressor._low_efficiency_streak = 0

        # 模拟大量长消息触发压缩
        messages = [{"role": "system", "content": "You are a Python tutor. You help students learn programming concepts."}]
        for i in range(25):
            messages.append({"role": "user", "content": f"Question {i+1}: Can you explain how Python handles memory management, garbage collection, and reference counting in detail?"})
            messages.append({
                "role": "assistant",
                "content": f"Answer {i+1}: Python uses automatic memory management with reference counting. Each object has a reference count that tracks how many references point to it. When the count reaches zero, the memory is deallocated. This is different from languages like C++ where you must manually manage memory."
            })

        prompt_tokens = TokenCounter.estimate_messages_tokens(messages)

        # 缩小 context_length 使阈值更容易触发
        compressor.context_length = 1000
        compressor.threshold_tokens = int(1000 * 0.50)  # 500

        assert compressor.should_compress(prompt_tokens) is True

        # 执行压缩
        compressed = compressor.compress(messages, current_tokens=prompt_tokens)
        assert len(compressed) < len(messages)
        assert compressor.compression_count == 1

        # 更新状态
        compressed_tokens = TokenCounter.estimate_messages_tokens(compressed)
        compressor.update_from_response({
            "prompt_tokens": compressed_tokens,
            "completion_tokens": 200,
            "total_tokens": compressed_tokens + 200,
        })

        status = compressor.get_status()
        assert status["compression_count"] == 1
        assert status["last_prompt_tokens"] == compressed_tokens