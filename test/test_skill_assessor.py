"""
SkillAssessor 测试
- 评估问卷生成
- 答案评估
- 起始阶段推荐
- 初始分数计算
- JSON解析
"""
import json
import pytest
from unittest.mock import AsyncMock
from src.skill_assessor import SkillAssessor


class TestSkillAssessor:
    def test_init(self, skill_assessor, mock_llm_client, prompt_loader, domain_manager):
        """测试初始化"""
        assert skill_assessor.llm_client == mock_llm_client
        assert skill_assessor.prompt_loader == prompt_loader
        assert skill_assessor.domain_manager == domain_manager

    @pytest.mark.asyncio
    async def test_generate_assessment(self, skill_assessor, mock_llm_client):
        """测试生成评估问卷"""
        # 模拟 LLM 返回 JSON
        questions_json = json.dumps([
            {
                "question_id": "q1",
                "question": "Python中变量的作用域是什么？",
                "options": ["A: 全局", "B: 局部", "C: 两者都有"],
                "correct_answer": 2,
                "assesses_skill": "syntax",
                "score_weight": 10,
                "explanation": "Python支持全局和局部作用域"
            }
        ])
        mock_llm_client.chat = AsyncMock(return_value=f"```json\n{questions_json}\n```")

        skill_list = [{"id": "syntax", "name": "语法基础"}]
        questions = await skill_assessor.generate_assessment(
            skill_list=skill_list,
            learning_mode="review",
            background_info="有1年编程经验",
            question_count=5
        )

        assert len(questions) == 1
        assert questions[0]["question_id"] == "q1"
        assert questions[0]["assesses_skill"] == "syntax"

    @pytest.mark.asyncio
    async def test_generate_assessment_empty_response(self, skill_assessor, mock_llm_client):
        """测试LLM返回空响应时返回空列表"""
        mock_llm_client.chat = AsyncMock(return_value="")

        questions = await skill_assessor.generate_assessment(
            skill_list=[{"id": "syntax", "name": "语法基础"}]
        )
        assert questions == []

    @pytest.mark.asyncio
    async def test_generate_assessment_invalid_json(self, skill_assessor, mock_llm_client):
        """测试LLM返回无效JSON时返回空列表"""
        mock_llm_client.chat = AsyncMock(return_value="这不是有效的JSON")

        questions = await skill_assessor.generate_assessment(
            skill_list=[{"id": "syntax", "name": "语法基础"}]
        )
        assert questions == []

    def test_evaluate_answers_all_correct(self, skill_assessor):
        """测试全部答对"""
        questions = [
            {
                "question_id": "q1",
                "question": "1+1=？",
                "correct_answer": 1,
                "assesses_skill": "syntax",
                "score_weight": 10
            },
            {
                "question_id": "q2",
                "question": "2+2=？",
                "correct_answer": 2,
                "assesses_skill": "syntax",
                "score_weight": 10
            }
        ]
        user_answers = [1, 2]
        result = skill_assessor.evaluate_answers(questions, user_answers)

        assert result["correct_count"] == 2
        assert result["total_questions"] == 2
        assert result["percentage"] == 100
        assert result["weak_areas"] == []

    def test_evaluate_answers_some_wrong(self, skill_assessor):
        """测试部分答错"""
        questions = [
            {
                "question_id": "q1",
                "question": "1+1=？",
                "correct_answer": 1,
                "assesses_skill": "syntax",
                "score_weight": 10
            },
            {
                "question_id": "q2",
                "question": "2+2=？",
                "correct_answer": 2,
                "assesses_skill": "oop",
                "score_weight": 10
            }
        ]
        user_answers = [0, 2]
        result = skill_assessor.evaluate_answers(questions, user_answers)

        assert result["correct_count"] == 1
        assert result["total_questions"] == 2
        assert result["percentage"] == 50
        assert "syntax" in result["skill_scores"]
        assert "oop" in result["skill_scores"]

    def test_evaluate_answers_answer_count_mismatch(self, skill_assessor):
        """测试答案数量不匹配"""
        questions = [{"question_id": "q1", "correct_answer": 1, "assesses_skill": "syntax", "score_weight": 10}]
        user_answers = [0, 1, 2]  # 多于题目数
        result = skill_assessor.evaluate_answers(questions, user_answers)
        assert "error" in result

    def test_evaluate_answers_empty(self, skill_assessor):
        """测试空题目列表"""
        result = skill_assessor.evaluate_answers([], [])
        assert "error" in result

    def test_recommend_start_phase_beginner(self, skill_assessor):
        """测试推荐起始阶段 - 完全新手"""
        phase_defs = [
            {"name": "完全新手", "range": [0, 30]},
            {"name": "入门", "range": [31, 60]},
            {"name": "进阶", "range": [61, 85]},
            {"name": "精通", "range": [86, 100]}
        ]
        result = {"percentage": 15}
        phase = skill_assessor.recommend_start_phase(result, phase_defs)
        assert phase == "完全新手"

    def test_recommend_start_phase_intermediate(self, skill_assessor):
        """测试推荐起始阶段 - 入门"""
        phase_defs = [
            {"name": "完全新手", "range": [0, 30]},
            {"name": "入门", "range": [31, 60]},
            {"name": "进阶", "range": [61, 85]},
            {"name": "精通", "range": [86, 100]}
        ]
        result = {"percentage": 55}
        phase = skill_assessor.recommend_start_phase(result, phase_defs)
        assert phase == "入门"

    def test_recommend_start_phase_empty_defs(self, skill_assessor):
        """测试阶段定义为空时返回默认值"""
        phase = skill_assessor.recommend_start_phase({"percentage": 50}, [])
        assert phase is not None

    def test_calculate_initial_scores(self, skill_assessor):
        """测试计算初始分数"""
        assessment_result = {
            "skill_scores": {"syntax": 80, "oop": 60},
            "percentage": 70
        }
        core_skills = [
            {"id": "syntax", "name": "语法基础"},
            {"id": "oop", "name": "面向对象"},
            {"id": "stdlib", "name": "标准库"}
        ]
        scores = skill_assessor.calculate_initial_scores(assessment_result, core_skills)

        assert scores["syntax"] == 80
        assert scores["oop"] == 60
        # stdlib 未评估，使用整体百分比
        assert scores["stdlib"] == 70

    def test_calculate_initial_scores_empty(self, skill_assessor):
        """测试空评估结果"""
        assessment_result = {"skill_scores": {}, "percentage": 0}
        core_skills = [{"id": "syntax", "name": "语法基础"}]
        scores = skill_assessor.calculate_initial_scores(assessment_result, core_skills)
        assert scores["syntax"] == 0

    def test_parse_assessment_json_with_code_block(self, skill_assessor):
        """测试解析带代码块的JSON"""
        response = '```json\n[{"question_id": "q1", "question": "test"}]\n```'
        questions = skill_assessor._parse_assessment_json(response)
        assert len(questions) == 1
        assert questions[0]["question_id"] == "q1"

    def test_parse_assessment_json_plain(self, skill_assessor):
        """测试解析纯JSON"""
        response = '[{"question_id": "q1", "question": "test"}]'
        questions = skill_assessor._parse_assessment_json(response)
        assert len(questions) == 1

    def test_parse_assessment_json_invalid(self, skill_assessor):
        """测试解析无效JSON"""
        questions = skill_assessor._parse_assessment_json("invalid")
        assert questions == []

    def test_parse_assessment_json_with_extra_text(self, skill_assessor):
        """测试解析带额外文本的JSON"""
        response = '一些文字[{"question_id": "q1"}]更多文字'
        questions = skill_assessor._parse_assessment_json(response)
        assert len(questions) == 1


# ============================================================
# 动态出题数公式测试（研究报告第六章）
# 公式：N = max(N_min, ceil(K × m × α))，受 N ≤ N_max 约束
# ============================================================

class TestDynamicQuestionCount:
    """测试动态出题数公式与裁剪逻辑"""

    def test_class_constants_exist(self, skill_assessor):
        """类常量已定义"""
        assert skill_assessor.N_MIN_QUESTIONS == 5
        assert skill_assessor.N_MAX_QUESTIONS == 12
        assert skill_assessor.M_PER_SUBTOPIC == 2
        assert skill_assessor.COMPLEXITY_ALPHA == {
            'low': 1.0, 'medium': 1.2, 'high': 1.5
        }

    # ── _compute_target_count 公式分支 ──

    def test_compute_target_low_complexity(self, skill_assessor):
        """K=2, low → N=max(5, ceil(2×2×1.0))=5（下限保护）"""
        topic_analysis = {
            'complexity': 'low',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}]
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 5

    def test_compute_target_low_k3(self, skill_assessor):
        """K=3, low → N=max(5, ceil(3×2×1.0))=6"""
        topic_analysis = {
            'complexity': 'low',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}]
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 6

    def test_compute_target_medium(self, skill_assessor):
        """K=4, medium → N=max(5, ceil(4×2×1.2))=10"""
        topic_analysis = {
            'complexity': 'medium',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}, {'name': 'd'}]
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 10

    def test_compute_target_high_capped(self, skill_assessor):
        """K=5, high → N=max(5, ceil(5×2×1.5))=15，触上限 12"""
        topic_analysis = {
            'complexity': 'high',
            'sub_topics': [{'name': f's{i}'} for i in range(5)]
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 12

    def test_compute_target_high_k6_capped(self, skill_assessor):
        """K=6, high → N=max(5, ceil(6×2×1.5))=18，触上限 12"""
        topic_analysis = {
            'complexity': 'high',
            'sub_topics': [{'name': f's{i}'} for i in range(6)]
        }
        assert skill_assessor._compute_target_count(topic_analysis) == 12

    def test_compute_target_empty_subtopics(self, skill_assessor):
        """无子知识点时 K=1（兜底），low → N=5"""
        topic_analysis = {'complexity': 'low', 'sub_topics': []}
        assert skill_assessor._compute_target_count(topic_analysis) == 5

    def test_compute_target_missing_subtopics(self, skill_assessor):
        """sub_topics 字段缺失时 K=1（兜底）"""
        topic_analysis = {'complexity': 'medium'}
        # K=1, medium → ceil(1×2×1.2)=3 → max(5,3)=5
        assert skill_assessor._compute_target_count(topic_analysis) == 5

    def test_compute_target_unknown_complexity(self, skill_assessor):
        """未知 complexity 退化为 medium"""
        topic_analysis = {
            'complexity': 'unknown',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}, {'name': 'd'}]
        }
        # K=4, medium → ceil(4×2×1.2)=10
        assert skill_assessor._compute_target_count(topic_analysis) == 10

    # ── _clamp_questions 裁剪逻辑 ──

    def test_clamp_with_llm_target_exact(self, skill_assessor):
        """LLM 声明 target=8，实际 8 题 → 不裁剪"""
        questions = [{'assesses_skill': 'a'} for _ in range(8)]
        topic_analysis = {'target_question_count': 8, 'complexity': 'medium'}
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 8

    def test_clamp_with_llm_target_truncate(self, skill_assessor):
        """LLM 声明 target=6，实际 10 题 → 截断到 6"""
        questions = [{'assesses_skill': 'a'} for _ in range(10)]
        topic_analysis = {'target_question_count': 6, 'complexity': 'low'}
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 6

    def test_clamp_with_llm_target_insufficient(self, skill_assessor):
        """LLM 声明 target=10，实际 5 题 → 保留 5 题（不补充）"""
        questions = [{'assesses_skill': 'a'} for _ in range(5)]
        topic_analysis = {'target_question_count': 10, 'complexity': 'high'}
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 5

    def test_clamp_target_below_min_capped(self, skill_assessor):
        """LLM 声明 target=2（低于下限）→ 强制 5，实际 3 题保留 3"""
        questions = [{'assesses_skill': 'a'} for _ in range(3)]
        topic_analysis = {'target_question_count': 2, 'complexity': 'low'}
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        # target 强制为 5，但实际只有 3 题，保留 3 题
        assert len(result) == 3

    def test_clamp_target_above_max_capped(self, skill_assessor):
        """LLM 声明 target=20（超过上限）→ 强制 12，实际 15 题截断到 12"""
        questions = [{'assesses_skill': 'a'} for _ in range(15)]
        topic_analysis = {'target_question_count': 20, 'complexity': 'high'}
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 12

    def test_clamp_missing_target_fallback_to_formula(self, skill_assessor):
        """LLM 未输出 target → 按公式计算，K=3/medium → N=8"""
        questions = [{'assesses_skill': 'a'} for _ in range(10)]
        topic_analysis = {
            'complexity': 'medium',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}]
        }
        # K=3, medium → ceil(3×2×1.2)=8
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 8

    def test_clamp_invalid_target_type_fallback(self, skill_assessor):
        """target 类型异常（字符串）→ 退化为公式"""
        questions = [{'assesses_skill': 'a'} for _ in range(10)]
        topic_analysis = {
            'target_question_count': 'invalid',
            'complexity': 'low',
            'sub_topics': [{'name': 'a'}, {'name': 'b'}]
        }
        # K=2, low → ceil(2×2×1.0)=4 → max(5,4)=5
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 5

    def test_clamp_zero_target_fallback(self, skill_assessor):
        """target=0 → 退化为公式，目标12但实际10题 → 保留10题（不补充）"""
        questions = [{'assesses_skill': 'a'} for _ in range(10)]
        topic_analysis = {
            'target_question_count': 0,
            'complexity': 'high',
            'sub_topics': [{'name': f's{i}'} for i in range(4)]
        }
        # K=4, high → ceil(4×2×1.5)=12，但实际只有 10 题，保留 10 题（不补充）
        result = skill_assessor._clamp_questions(questions, topic_analysis)
        assert len(result) == 10


# ============================================================
# 子知识点覆盖校验测试
# ============================================================

class TestSubtopicCoverage:
    """测试 _validate_subtopic_coverage 诊断逻辑"""

    def test_coverage_ok(self, skill_assessor):
        """每子知识点 2 题 → status=ok"""
        questions = [
            {'assesses_skill': 'A'}, {'assesses_skill': 'A'},
            {'assesses_skill': 'B'}, {'assesses_skill': 'B'},
        ]
        topic_analysis = {
            'sub_topics': [{'name': 'A'}, {'name': 'B'}]
        }
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)
        assert result['status'] == 'ok'
        assert result['coverage'] == {'A': 2, 'B': 2}
        assert result['uncovered_subtopics'] == []
        assert result['sparse_subtopics'] == []

    def test_coverage_sparse(self, skill_assessor):
        """某子知识点仅 1 题 → status=warning，列入 sparse"""
        questions = [
            {'assesses_skill': 'A'}, {'assesses_skill': 'A'},
            {'assesses_skill': 'B'},
        ]
        topic_analysis = {
            'sub_topics': [{'name': 'A'}, {'name': 'B'}]
        }
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)
        assert result['status'] == 'warning'
        assert result['sparse_subtopics'] == ['B']
        assert 'B' in result['suggestion']

    def test_coverage_uncovered(self, skill_assessor):
        """某子知识点 0 题 → status=warning，列入 uncovered"""
        questions = [
            {'assesses_skill': 'A'}, {'assesses_skill': 'A'},
        ]
        topic_analysis = {
            'sub_topics': [{'name': 'A'}, {'name': 'B'}]
        }
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)
        assert result['status'] == 'warning'
        assert result['uncovered_subtopics'] == ['B']
        assert 'B' in result['suggestion']

    def test_coverage_skip_no_subtopics(self, skill_assessor):
        """无 sub_topics 字段 → status=skip"""
        result = skill_assessor._validate_subtopic_coverage([], {})
        assert result['status'] == 'skip'
        assert 'reason' in result

    def test_coverage_skip_empty_subtopics(self, skill_assessor):
        """sub_topics 为空数组 → status=skip"""
        result = skill_assessor._validate_subtopic_coverage(
            [], {'sub_topics': []}
        )
        assert result['status'] == 'skip'

    def test_coverage_skip_empty_names(self, skill_assessor):
        """sub_topics 名称全为空 → status=skip"""
        result = skill_assessor._validate_subtopic_coverage(
            [], {'sub_topics': [{'name': ''}, {'foo': 'bar'}]}
        )
        assert result['status'] == 'skip'

    def test_coverage_unknown_skill_ignored(self, skill_assessor):
        """assesses_skill 不在 sub_topics 中 → 忽略，不影响覆盖统计"""
        questions = [
            {'assesses_skill': 'A'}, {'assesses_skill': 'A'},
            {'assesses_skill': 'X'}, {'assesses_skill': 'X'},
        ]
        topic_analysis = {'sub_topics': [{'name': 'A'}]}
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)
        assert result['status'] == 'ok'
        assert result['coverage'] == {'A': 2}

    def test_coverage_missing_assesses_skill(self, skill_assessor):
        """题目缺失 assesses_skill 字段 → 忽略"""
        questions = [
            {'assesses_skill': 'A'}, {'assesses_skill': 'A'},
            {'no_skill': True}, {'no_skill': True},
        ]
        topic_analysis = {'sub_topics': [{'name': 'A'}]}
        result = skill_assessor._validate_subtopic_coverage(questions, topic_analysis)
        assert result['status'] == 'ok'
        assert result['coverage'] == {'A': 2}


# ============================================================
# generate_topic_assessment 集成测试（动态出题数端到端）
# ============================================================

class TestGenerateTopicAssessmentDynamic:
    """测试 generate_topic_assessment 与动态出题数集成"""

    @pytest.mark.asyncio
    async def test_topic_assessment_injects_coverage_diagnosis(
        self, skill_assessor, mock_llm_client
    ):
        """generate_topic_assessment 应注入 coverage_diagnosis 字段"""
        llm_response = {
            "topic_analysis": {
                "topic_name": "测试主题",
                "complexity": "low",
                "sub_topics": [{"name": "A"}, {"name": "B"}],
                "target_question_count": 5,
                "count_reasoning": "K=2, m=2, α=1.0 → ceil(4)=5"
            },
            "questions": [
                {"question_id": f"q{i}", "assesses_skill": "A" if i < 3 else "B"}
                for i in range(5)
            ]
        }
        mock_llm_client.chat = AsyncMock(return_value=json.dumps(llm_response))

        result = await skill_assessor.generate_topic_assessment("测试主题")

        assert 'coverage_diagnosis' in result
        diag = result['coverage_diagnosis']
        # A:3题, B:2题，均≥2，应 ok
        assert diag['status'] == 'ok'
        assert diag['coverage'] == {'A': 3, 'B': 2}

    @pytest.mark.asyncio
    async def test_topic_assessment_truncates_to_target(
        self, skill_assessor, mock_llm_client
    ):
        """LLM 生成超过 target 的题数 → 截断到 target"""
        llm_response = {
            "topic_analysis": {
                "topic_name": "测试",
                "complexity": "low",
                "sub_topics": [{"name": "A"}],
                "target_question_count": 5
            },
            "questions": [
                {"question_id": f"q{i}", "assesses_skill": "A"}
                for i in range(10)
            ]
        }
        mock_llm_client.chat = AsyncMock(return_value=json.dumps(llm_response))

        result = await skill_assessor.generate_topic_assessment("测试")
        assert len(result['questions']) == 5

    @pytest.mark.asyncio
    async def test_topic_assessment_formula_fallback_when_no_target(
        self, skill_assessor, mock_llm_client
    ):
        """LLM 未输出 target_question_count → 按公式截断"""
        llm_response = {
            "topic_analysis": {
                "topic_name": "测试",
                "complexity": "medium",
                "sub_topics": [{"name": f"s{i}"} for i in range(4)]
                # 故意省略 target_question_count
            },
            "questions": [
                {"question_id": f"q{i}", "assesses_skill": f"s{i % 4}"}
                for i in range(10)
            ]
        }
        mock_llm_client.chat = AsyncMock(return_value=json.dumps(llm_response))

        result = await skill_assessor.generate_topic_assessment("测试")
        # K=4, medium → ceil(4×2×1.2)=10
        assert len(result['questions']) == 10
