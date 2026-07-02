"""
能力评估模块
- 生成能力自测问卷
- 评估用户答案
- 推荐起始学习阶段
"""
import json
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class SkillAssessor:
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
            
            response = await self.llm_client.chat(messages, temperature=0.5)
            
            questions = self._parse_assessment_json(response)
            
            if not questions:
                logger.warning("评估问卷解析失败，返回空列表")
                return []
            
            logger.info(f"成功生成 {len(questions)} 道评估题目")
            return questions
            
        except Exception as e:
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

        尝试从响应中提取JSON数组
        """
        response = response.strip()

        if response.startswith('```'):
            response = response.split('```', 2)[1]
            if response.startswith('json'):
                response = response[4:]
            response = response.strip()

        try:
            questions = json.loads(response)
            if isinstance(questions, list):
                return questions
        except json.JSONDecodeError:
            pass

        start = response.find('[')
        end = response.rfind(']')
        if start != -1 and end != -1 and end > start:
            try:
                questions = json.loads(response[start:end+1])
                if isinstance(questions, list):
                    return questions
            except json.JSONDecodeError:
                pass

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

            response = await self.llm_client.chat(messages, temperature=0.5)

            result = self._parse_topic_assessment_json(response)

            if not result or 'questions' not in result:
                logger.warning("主题评估解析失败，返回空结果")
                return {}

            questions = result.get('questions', [])
            questions = self._clamp_questions(questions, result.get('topic_analysis', {}))
            result['questions'] = questions

            complexity = result.get('topic_analysis', {}).get('complexity', 'unknown')
            logger.info(f"主题评估生成: {len(questions)} 题, 复杂度: {complexity}")
            return result

        except Exception as e:
            logger.error(f"生成主题评估失败: {e}", exc_info=True)
            return {}

    def _clamp_questions(self, questions: List[Dict], topic_analysis: Dict) -> List[Dict]:
        """根据复杂度裁剪题目数量到合理范围"""
        complexity = topic_analysis.get('complexity', 'medium')
        if complexity == 'low':
            lo, hi = 3, 4
        elif complexity == 'high':
            lo, hi = 8, 10
        else:
            lo, hi = 5, 7

        n = len(questions)
        if n < lo:
            logger.warning(f"题目数量 {n} 低于预期下限 {lo}，使用实际生成的 {n} 题")
        elif n > hi:
            logger.warning(f"题目数量 {n} 高于 {hi}，截断")
            questions = questions[:hi]

        return questions

    def _parse_topic_assessment_json(self, response: str) -> Dict:
        """解析主题评估JSON（包含 analysis + questions）"""
        response = response.strip()

        if response.startswith('```'):
            response = response.split('```', 2)[1]
            if response.startswith('json'):
                response = response[4:]
            response = response.strip()

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        start = response.find('{')
        end = response.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(response[start:end+1])
            except json.JSONDecodeError:
                pass

        logger.error(f"无法解析主题评估JSON: {response[:200]}")
        return {}
