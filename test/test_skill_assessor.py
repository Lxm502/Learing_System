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