"""
能力评估模块
- 生成能力自测问卷
- 评估用户答案
- 推荐起始学习阶段
"""
import json
import asyncio
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import httpx

from src.response_parser import ResponseParser

logger = logging.getLogger(__name__)


class SkillAssessor:
    # ── 动态出题数公式参数（研究报告第六章） ──
    # 公式：N = max(N_MIN, ceil(K × M × α))，受 N ≤ N_MAX 约束
    N_MIN_QUESTIONS = 5          # 总下限：Spearman-Brown 性价比拐点
    N_MAX_QUESTIONS = 12         # 总上限：用户体验上限
    M_PER_SUBTOPIC = 2           # 每子知识点最低题数（统计有效性下限）
    COMPLEXITY_ALPHA = {         # 难度系数 α
        'low': 1.0,
        'medium': 1.2,
        'high': 1.5,
    }
    # ── 分支A（broad_domain 宽泛领域）参数 ──
    # 详见：主题粒度分流评估_设计稿.md 4.3.2 节
    # broad 分支不适用 α 难度系数，固定每子知识点 2 题（统计有效性下限）
    BROAD_K_MAX = 10             # 大主题子知识点上限
    BROAD_N_MAX = 20             # 大主题总题数上限（= 2 × BROAD_K_MAX）
    BROAD_M_PER_SUBTOPIC = 2     # 大主题每子知识点题数（固定）

    def __init__(self, llm_client, prompt_loader, domain_manager=None):
        self.llm_client = llm_client
        self.prompt_loader = prompt_loader
        self.domain_manager = domain_manager
    
    async def generate_assessment(
        self,
        skill_list: List[Dict],
        learning_mode: str = "review",
        background_info: str = "",
        question_count: int = 10
    ) -> List[Dict]:
        """生成能力评估问卷
        
        Args:
            skill_list: 技能列表，每项包含 {"id": "skill_id", "name": "技能名称"}
            learning_mode: 学习模式 (beginner/review/focused)
            background_info: 用户背景信息
            question_count: 题目数量
            
        Returns:
            评估问卷列表
        """
        try:
            skill_names = [s.get('name', s.get('id', '')) for s in skill_list]
            skill_ids = [s.get('id', '') for s in skill_list]
            
            prompt = self.prompt_loader.load('skill_assessment', {
                'skill_list': ', '.join(skill_names),
                'learning_mode': learning_mode,
                'background_info': background_info,
                'question_count': str(question_count)
            })
            
            messages = [
                {"role": "system", "content": "你是一位专业的学习评估师。请严格按照要求的JSON格式输出，不要添加任何其他文字。"},
                {"role": "user", "content": prompt}
            ]
            
            response = await self.llm_client.chat(messages, temperature=0.5, timeout=180)
            
            questions = self._parse_assessment_json(response)
            
            if not questions:
                logger.warning("评估问卷解析失败，返回空列表")
                return []
            
            logger.info(f"成功生成 {len(questions)} 道评估题目")
            return questions
            
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"生成评估问卷失败: {e}", exc_info=True)
            return []
    
    def evaluate_answers(self, questions: List[Dict], user_answers: List[int]) -> Dict:
        """评估用户答案
        
        Args:
            questions: 评估问卷
            user_answers: 用户答案列表，每项为选择的选项索引
            
        Returns:
            评估结果，包含总分、各技能得分、薄弱环节等
        """
        if not questions or len(user_answers) != len(questions):
            return {"error": "题目与答案数量不匹配"}
        
        total_score = 0
        max_score = 0
        skill_scores = {}
        wrong_questions = []
        
        for i, question in enumerate(questions):
            skill_id = question.get('assesses_skill', 'unknown')
            weight = question.get('score_weight', 10)
            correct_answer = question.get('correct_answer', 0)
            user_answer = user_answers[i]
            
            max_score += weight
            
            if skill_id not in skill_scores:
                skill_scores[skill_id] = {"correct": 0, "total": 0}
            
            skill_scores[skill_id]["total"] += weight
            
            if user_answer == correct_answer:
                total_score += weight
                skill_scores[skill_id]["correct"] += weight
            else:
                wrong_questions.append({
                    "question_id": question.get('question_id', f'q{i+1}'),
                    "question": question.get('question', ''),
                    "your_answer": user_answer,
                    "correct_answer": correct_answer,
                    "explanation": question.get('explanation', '')
                })
        
        percentage = int((total_score / max_score * 100) if max_score > 0 else 0)
        
        skill_percentage = {}
        for skill_id, scores in skill_scores.items():
            skill_percentage[skill_id] = int(
                (scores["correct"] / scores["total"] * 100) if scores["total"] > 0 else 0
            )
        
        weak_areas = [
            skill_id for skill_id, score in skill_percentage.items() if score < 60
        ]
        
        return {
            "total_score": total_score,
            "max_score": max_score,
            "percentage": percentage,
            "skill_scores": skill_percentage,
            "weak_areas": weak_areas,
            "wrong_questions": wrong_questions,
            "correct_count": len(questions) - len(wrong_questions),
            "total_questions": len(questions)
        }
    
    def recommend_start_phase(self, assessment_result: Dict, phase_definitions: List[Dict]) -> str:
        """根据评估结果推荐起始学习阶段
        
        Args:
            assessment_result: 评估结果
            phase_definitions: 阶段定义列表
            
        Returns:
            推荐的阶段名称
        """
        percentage = assessment_result.get('percentage', 0)
        
        for phase in phase_definitions:
            range_start, range_end = phase.get('range', [0, 0])
            if range_start <= percentage <= range_end:
                phase_name = phase.get('name', '入门')
                logger.info(f"推荐起始阶段: {phase_name} (得分: {percentage}%)")
                return phase_name
        
        if percentage > 100:
            return phase_definitions[-1].get('name', '精通') if phase_definitions else '精通'
        
        return phase_definitions[0].get('name', '完全新手') if phase_definitions else '完全新手'
    
    def calculate_initial_scores(
        self,
        assessment_result: Dict,
        core_skills: List[Dict],
        overall_percentage: Optional[int] = None
    ) -> Dict:
        """根据评估结果计算各技能的初始分数
        
        Args:
            assessment_result: 评估结果
            core_skills: 核心技能列表
            overall_percentage: 整体百分比（可选，用于未评估的技能）
            
        Returns:
            技能初始分数字典
        """
        skill_scores = assessment_result.get('skill_scores', {})
        percentage = overall_percentage or assessment_result.get('percentage', 0)
        
        initial_scores = {}
        for skill in core_skills:
            skill_id = skill.get('id', '')
            if skill_id in skill_scores:
                initial_scores[skill_id] = skill_scores[skill_id]
            else:
                initial_scores[skill_id] = max(0, min(100, percentage))
        
        return initial_scores
    
    def _parse_assessment_json(self, response: str) -> List[Dict]:
        """解析评估问卷JSON

        使用 ResponseParser 统一提取JSON数组
        """
        from src.response_parser import ResponseParser

        parsed = ResponseParser.extract_json_from_response(response)
        if isinstance(parsed, list):
            return parsed

        logger.error(f"无法解析评估问卷JSON: {response[:200]}")
        return []

    async def generate_topic_assessment(self, user_input: str) -> Dict:
        """专题学习：单次LLM调用返回主题分析+评估题目

        Args:
            user_input: 用户输入的主题（例: "XGBoost 算法"）

        Returns:
            {
                "topic_analysis": {...},
                "questions": [...]
            }
            失败时返回空字典
        """
        try:
            prompt = self.prompt_loader.load('topic_assessment', {
                'user_input': user_input
            })

            messages = [
                {"role": "system", "content": "你是一位专业的学习评估师。请严格按照要求的JSON格式输出，不要添加任何其他文字。"},
                {"role": "user", "content": prompt}
            ]

            # 主题评估需生成最多 20 道题 JSON（broad 分支），16000 默认值不足；
            # qwen3.7-max 输出上限 65536，取 32000 留 50% 余量。
            # 切换低能力 provider 时此值可能被 API 拒绝，属已知限制（见设计稿 4.3.1）。
            response = await self.llm_client.chat(
                messages, temperature=0.5, timeout=180, max_tokens=32000
            )

            result = self._parse_topic_assessment_json(response)

            if not result or 'questions' not in result:
                logger.warning("主题评估解析失败，返回空结果")
                return {}

            questions = result.get('questions', [])
            topic_analysis = result.get('topic_analysis', {})
            questions = self._clamp_questions(questions, topic_analysis)
            result['questions'] = questions

            # 子知识点覆盖诊断（不阻断流程，仅记录日志与诊断信息）
            coverage = self._validate_subtopic_coverage(questions, topic_analysis)
            result['coverage_diagnosis'] = coverage
            if coverage['status'] == 'warning':
                logger.warning(f"子知识点覆盖不足: {coverage['suggestion']}")
            elif coverage['status'] == 'ok':
                logger.info(f"子知识点覆盖正常: {coverage['coverage']}")

            complexity = topic_analysis.get('complexity', 'unknown')
            target = topic_analysis.get('target_question_count', 'N/A')
            logger.info(
                f"主题评估生成: {len(questions)} 题, 复杂度: {complexity}, "
                f"目标题数: {target}"
            )
            return result

        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"生成主题评估失败: {e}", exc_info=True)
            return {}

    def _clamp_questions(self, questions: List[Dict], topic_analysis: Dict) -> List[Dict]:
        """根据 topic_type 与 LLM 声明的 target_question_count 校验题数

        分支逻辑：
        - broad_domain (分支A): N = 2K，上限 BROAD_N_MAX(20)，下限 BROAD_M_PER_SUBTOPIC*2=4
        - 其余 (分支B): N = max(5, ceil(K×2×α))，上限 N_MAX_QUESTIONS(12)，下限 N_MIN_QUESTIONS(5)

        兜底：LLM 未输出 target 时，按 topic_type 调用对应公式自行计算
        详见：主题粒度分流评估_设计稿.md 4.3.3 节
        """
        topic_type = topic_analysis.get('topic_type', 'focused_topic')
        is_broad = topic_type == 'broad_domain'

        target = topic_analysis.get('target_question_count')

        # 兜底：LLM 未输出 target 或类型异常时，按公式自行计算
        if not isinstance(target, int) or target <= 0:
            target = self._compute_target_count(topic_analysis)
            logger.info(
                f"LLM 未输出有效 target_question_count，按公式计算 N={target} "
                f"(topic_type={topic_type})"
            )

        # 硬性边界：按分支选上下限
        n_max = self.BROAD_N_MAX if is_broad else self.N_MAX_QUESTIONS
        n_min = self.BROAD_M_PER_SUBTOPIC * 2 if is_broad else self.N_MIN_QUESTIONS
        target = max(n_min, min(n_max, target))

        n = len(questions)
        if n < target:
            logger.warning(
                f"题目数量 {n} 低于目标 {target}，子知识点覆盖可能不足。"
                f"建议 LLM 补充生成 {target - n} 题 (topic_type={topic_type})"
            )
        elif n > target:
            logger.warning(f"题目数量 {n} 超过目标 {target}，截断 (topic_type={topic_type})")
            questions = questions[:target]

        return questions

    def _compute_target_count(self, topic_analysis: Dict) -> int:
        """按 topic_type 选择分支公式计算目标题数

        分支A（broad_domain）: N = 2K，K 受 BROAD_K_MAX(10) 约束，N 受 BROAD_N_MAX(20) 约束
        分支B（其余）: N = max(N_min, ceil(K × m × α))，受 N_MAX_QUESTIONS(12) 约束

        公式来源：自适应训练评估出题数量动态化研究报告 第六章 + 主题粒度分流评估_设计稿.md 4.3.4
        - K：子知识点数（sub_topics 数组长度）
        - m：每子知识点最低题数，固定为 2
        - α：难度系数 low=1.0 / medium=1.2 / high=1.5（仅分支B适用）
        """
        import math

        sub_topics = topic_analysis.get('sub_topics', [])
        k = len(sub_topics) if isinstance(sub_topics, list) else 1
        k = max(1, k)  # 至少 1 个子知识点

        topic_type = topic_analysis.get('topic_type', 'focused_topic')
        complexity = topic_analysis.get('complexity', 'medium')

        if topic_type == 'broad_domain':
            # 分支A：每子知识点固定 2 题，K 上限保护
            k = min(k, self.BROAD_K_MAX)
            raw = k * self.BROAD_M_PER_SUBTOPIC
            return min(self.BROAD_N_MAX, raw)

        # 分支B：原公式 N = max(N_min, ceil(K × m × α))
        alpha = self.COMPLEXITY_ALPHA.get(complexity, self.COMPLEXITY_ALPHA['medium'])
        raw = math.ceil(k * self.M_PER_SUBTOPIC * alpha)
        return max(self.N_MIN_QUESTIONS, min(self.N_MAX_QUESTIONS, raw))

    def _validate_subtopic_coverage(
        self, questions: List[Dict], topic_analysis: Dict
    ) -> Dict:
        """校验子知识点覆盖情况，返回诊断信息（不阻断流程）

        设计准则：每个子知识点至少 2 题，以保证统计有效性
        （2 题可区分 0%/50%/100% 三档，1 题只能区分 0%/100%）
        该准则对分支A（broad）与分支B（focused）均适用，统一用 M_PER_SUBTOPIC=2 校验。
        """
        topic_type = topic_analysis.get('topic_type', 'focused_topic')
        sub_topics_raw = topic_analysis.get('sub_topics', [])
        if not isinstance(sub_topics_raw, list) or not sub_topics_raw:
            return {'status': 'skip', 'reason': '无子知识点声明', 'topic_type': topic_type}

        sub_topics = [
            s.get('name', '') for s in sub_topics_raw
            if isinstance(s, dict) and s.get('name')
        ]
        if not sub_topics:
            return {'status': 'skip', 'reason': '子知识点声明为空', 'topic_type': topic_type}

        coverage = {s: 0 for s in sub_topics}
        for q in questions:
            skill = q.get('assesses_skill', '')
            if skill in coverage:
                coverage[skill] += 1

        uncovered = [s for s, c in coverage.items() if c == 0]
        sparse = [s for s, c in coverage.items() if c < self.M_PER_SUBTOPIC]

        status = 'ok' if not sparse and not uncovered else 'warning'
        suggestion = ''
        if uncovered:
            suggestion += f"未覆盖子知识点: {uncovered}; "
        if sparse:
            suggestion += f"题数不足 {self.M_PER_SUBTOPIC} 题的子知识点: {sparse}"

        return {
            'status': status,
            'topic_type': topic_type,  # 标注分支便于排查
            'coverage': coverage,
            'uncovered_subtopics': uncovered,
            'sparse_subtopics': sparse,
            'suggestion': suggestion.strip(),
        }

    def _parse_topic_assessment_json(self, response: str) -> Dict:
        """解析主题评估JSON（包含 analysis + questions）"""
        parsed = ResponseParser.extract_json_from_response(response)
        if isinstance(parsed, dict):
            return parsed

        logger.error(f"无法解析主题评估JSON: {response[:200]}")
        return {}
