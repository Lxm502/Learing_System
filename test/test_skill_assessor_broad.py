"""
SkillAssessor 主题粒度分流测试（分支A broad_domain + 分支B 回归保护）

覆盖设计稿 4.3 节改造：
- _compute_target_count 按 topic_type 选分支公式
- _clamp_questions 按 topic_type 选上下限
- _validate_subtopic_coverage 返回 topic_type 标注
- topic_type 缺失时默认走分支B（兼容旧 LLM 输出）

详见：主题粒度分流评估_设计稿.md 第七章
"""
import pytest
from src.skill_assessor import SkillAssessor


class TestComputeTargetCountBroad:
    """分支A（broad_domain）公式：N = 2K，受 BROAD_N_MAX(20) 约束"""

    def test_broad_k10_caps_at_20(self, skill_assessor):
        """K=10 → N=20（触上限）"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "complexity": "high",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(10)],
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 20

    def test_broad_k5(self, skill_assessor):
        """K=5 → N=10"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "complexity": "low",  # broad 分支不依赖 complexity
            "sub_topics": [{"name": f"sub_{i}"} for i in range(5)],
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 10

    def test_broad_k15_caps_k_at_10(self, skill_assessor):
        """K=15（超上限）→ K 截断为 10 → N=20"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "complexity": "high",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(15)],
        }
        # K 受 BROAD_K_MAX(10) 保护，N=2*10=20
        assert skill_assessor._compute_target_count(topic_analysis) == 20

    def test_broad_ignores_complexity(self, skill_assessor):
        """broad 分支不应用 α 难度系数：同 K 不同 complexity 应得相同 N"""
        base = {
            "topic_type": "broad_domain",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(4)],
        }
        n_low = skill_assessor._compute_target_count({**base, "complexity": "low"})
        n_high = skill_assessor._compute_target_count({**base, "complexity": "high"})
        assert n_low == n_high == 8  # K=4 → N=2*4=8


class TestComputeTargetCountFocusedRegression:
    """分支B 回归保护：原公式 N = max(5, ceil(K × 2 × α))，N ≤ 12"""

    def test_focused_high_k5_caps_at_12(self, skill_assessor):
        """focused + high + K=5 → ceil(5×2×1.5)=15 → 触上限 12"""
        topic_analysis = {
            "topic_type": "focused_topic",
            "complexity": "high",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(5)],
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 12

    def test_specific_concept_low_k3(self, skill_assessor):
        """specific_concept + low + K=3 → ceil(3×2×1.0)=6"""
        topic_analysis = {
            "topic_type": "specific_concept",
            "complexity": "low",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(3)],
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 6


class TestClampQuestionsBroad:
    """_clamp_questions 在 broad 分支的截断与告警行为"""

    def _make_questions(self, n):
        return [{"question_id": f"q{i}"} for i in range(n)]

    def test_broad_truncates_at_20(self, skill_assessor):
        """LLM 返回 25 题 + broad → 截断为 20"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "target_question_count": 20,
            "sub_topics": [{"name": f"sub_{i}"} for i in range(10)],
        }
        result = skill_assessor._clamp_questions(self._make_questions(25), topic_analysis)
        assert len(result) == 20

    def test_broad_below_target_returns_as_is(self, skill_assessor):
        """LLM 返回 15 题 + broad target=20 → 不补题，仅告警（不阻断）"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "target_question_count": 20,
            "sub_topics": [{"name": f"sub_{i}"} for i in range(10)],
        }
        result = skill_assessor._clamp_questions(self._make_questions(15), topic_analysis)
        assert len(result) == 15  # 不补题，保持原样

    def test_broad_target_missing_uses_formula(self, skill_assessor):
        """broad + target 缺失 → 按公式 N=2K 计算"""
        topic_analysis = {
            "topic_type": "broad_domain",
            "complexity": "high",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(6)],
            # 故意不提供 target_question_count
        }
        result = skill_assessor._clamp_questions(self._make_questions(20), topic_analysis)
        # K=6 → N=2*6=12，LLM 返回 20 题截断为 12
        assert len(result) == 12


class TestClampQuestionsFocusedRegression:
    """分支B 上限仍为 12（回归保护，防止 broad 改造污染 focused 路径）"""

    def _make_questions(self, n):
        return [{"question_id": f"q{i}"} for i in range(n)]

    def test_focused_still_caps_at_12(self, skill_assessor):
        """focused 路径上限仍为 12，不受 broad 上限 20 影响"""
        topic_analysis = {
            "topic_type": "focused_topic",
            "complexity": "high",
            "target_question_count": 15,  # LLM 错误地声明 15
            "sub_topics": [{"name": f"sub_{i}"} for i in range(5)],
        }
        result = skill_assessor._clamp_questions(self._make_questions(18), topic_analysis)
        # focused 上限 12，即使 LLM 声明 15 也会被压回 12
        assert len(result) == 12


class TestTopicTypeMissingDefaults:
    """topic_type 缺失时默认走分支B（兼容旧 LLM 输出与未改造前的行为）"""

    def test_missing_topic_type_uses_focused_formula(self, skill_assessor):
        """topic_type 缺失 → 走分支B 公式（兼容旧 LLM 输出）"""
        topic_analysis = {
            # 故意不提供 topic_type
            "complexity": "medium",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(4)],
            "target_question_count": 10,
        }
        # 不应抛异常，且按 focused 上限 12 处理
        result = skill_assessor._clamp_questions(
            [{"question_id": f"q{i}"} for i in range(15)], topic_analysis
        )
        assert len(result) == 10  # target=10，15 题截断为 10

    def test_missing_topic_type_compute_uses_focused(self, skill_assessor):
        """topic_type 缺失时 _compute_target_count 走分支B 公式"""
        topic_analysis = {
            "complexity": "medium",
            "sub_topics": [{"name": f"sub_{i}"} for i in range(4)],
        }
        # 分支B: ceil(4×2×1.2)=10
        assert skill_assessor._compute_target_count(topic_analysis) == 10


class TestValidateCoverageBroad:
    """_validate_subtopic_coverage 在 broad 场景的覆盖诊断"""

    def test_broad_full_coverage_ok(self, skill_assessor):
        """broad + 每子知识点 2 题 → status=ok，返回含 topic_type"""
        sub_topics = [{"name": f"sub_{i}"} for i in range(5)]
        questions = []
        for i, s in enumerate(sub_topics):
            for j in range(2):  # 每点 2 题
                questions.append({"question_id": f"q{i}_{j}", "assesses_skill": s["name"]})

        topic_analysis = {"topic_type": "broad_domain", "sub_topics": sub_topics}
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)

        assert result["status"] == "ok"
        assert result["topic_type"] == "broad_domain"
        assert result["uncovered_subtopics"] == []
        assert result["sparse_subtopics"] == []

    def test_broad_sparse_subtopic_warning(self, skill_assessor):
        """broad + 某子知识点仅 1 题 → status=warning，sparse 含该子知识点"""
        sub_topics = [{"name": "a"}, {"name": "b"}]
        questions = [
            {"question_id": "q1", "assesses_skill": "a"},
            {"question_id": "q2", "assesses_skill": "a"},
            {"question_id": "q3", "assesses_skill": "b"},  # b 仅 1 题
        ]
        topic_analysis = {"topic_type": "broad_domain", "sub_topics": sub_topics}
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)

        assert result["status"] == "warning"
        assert "b" in result["sparse_subtopics"]
        assert result["topic_type"] == "broad_domain"

    def test_validate_returns_topic_type_field(self, skill_assessor):
        """返回字典必须含 topic_type 字段（前端/排查依赖）"""
        topic_analysis = {"topic_type": "focused_topic", "sub_topics": []}
        result = skill_assessor._validate_subtopic_coverage([], topic_analysis)
        assert "topic_type" in result
        assert result["topic_type"] == "focused_topic"
