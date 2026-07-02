"""
知识点学习API路由
- 列出知识点
- 开始学习某个知识点
- 对知识点进行能力评估
"""
import json
import logging
from fastapi import Request
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class KnowledgePointManager:
    """知识点管理器"""
    
    def __init__(self, domain_manager):
        self.domain_manager = domain_manager
    
    def get_knowledge_points_file(self, domain_id: Optional[str] = None) -> Path:
        """获取知识点配置文件路径"""
        target_domain = domain_id or self.domain_manager.current_domain_id
        return self.domain_manager.domains_dir / target_domain / 'knowledge_points.json'
    
    def load_knowledge_points(self, domain_id: Optional[str] = None) -> List[Dict]:
        """加载知识点列表"""
        kp_file = self.get_knowledge_points_file(domain_id)
        if not kp_file.exists():
            logger.info(f"知识点配置文件不存在: {kp_file}")
            return []
        
        try:
            data = json.loads(kp_file.read_text(encoding='utf-8'))
            return data.get('knowledge_points', [])
        except Exception as e:
            logger.error(f"加载知识点配置失败: {e}")
            return []
    
    def get_knowledge_point(self, kp_id: str, domain_id: Optional[str] = None) -> Optional[Dict]:
        """获取单个知识点"""
        points = self.load_knowledge_points(domain_id)
        for kp in points:
            if kp.get('id') == kp_id:
                return kp
        return None
    
    def check_prerequisites(self, kp_id: str, learning_profile, domain_id: Optional[str] = None) -> Dict:
        """检查前置知识是否满足"""
        kp = self.get_knowledge_point(kp_id, domain_id)
        if not kp:
            return {"exists": False, "error": "知识点不存在"}
        
        prerequisites = kp.get('prerequisites', [])
        if not prerequisites:
            return {"exists": True, "prerequisites_met": True, "missing": []}
        
        core_scores = learning_profile.learning_progress.get('skills', {}).get('core', {})
        
        missing = []
        satisfied = []
        for prereq in prerequisites:
            score = core_scores.get(prereq, 0)
            if score >= 50:
                satisfied.append({"id": prereq, "score": score, "met": True})
            else:
                missing.append({"id": prereq, "score": score, "met": False})
        
        return {
            "exists": True,
            "prerequisites_met": len(missing) == 0,
            "satisfied": satisfied,
            "missing": missing
        }


def register_knowledge_point_routes(app, domain_manager, learning_profile, llm_client=None, prompt_loader=None, assessor=None):
    """注册知识点相关路由"""
    
    kp_manager = KnowledgePointManager(domain_manager)
    
    @app.get("/api/knowledge-points")
    async def list_knowledge_points():
        """列出当前领域的所有知识点"""
        points = kp_manager.load_knowledge_points()
        return {
            "domain_id": domain_manager.domain_id,
            "knowledge_points": points
        }
    
    @app.get("/api/knowledge-points/{kp_id}")
    async def get_knowledge_point(kp_id: str):
        """获取单个知识点详情"""
        kp = kp_manager.get_knowledge_point(kp_id)
        if not kp:
            return {"error": "知识点不存在"}
        return kp
    
    @app.post("/api/knowledge-points/{kp_id}/check-prerequisites")
    async def check_prerequisites(kp_id: str):
        """检查知识点的前置知识是否满足"""
        result = kp_manager.check_prerequisites(kp_id, learning_profile)
        return result
    
    @app.post("/api/knowledge-points/{kp_id}/start")
    async def start_knowledge_point(kp_id: str, request: Request):
        """开始学习某个知识点"""
        kp = kp_manager.get_knowledge_point(kp_id)
        if not kp:
            return {"error": "知识点不存在"}
        
        data = await request.json()
        learning_mode = data.get('learning_mode', 'review')
        skip_assessment = data.get('skip_assessment', False)
        
        prereq_result = kp_manager.check_prerequisites(kp_id, learning_profile)
        
        if not prereq_result.get('prerequisites_met', True) and not skip_assessment:
            missing = prereq_result.get('missing', [])
            missing_ids = [m.get('id', '') for m in missing]
            return {
                "error": "前置知识不满足",
                "missing_prerequisites": missing_ids,
                "suggestion": "请先学习前置知识，或选择跳过评估直接开始"
            }
        
        core_scores = learning_profile.learning_progress.get('skills', {}).get('core', {})
        weak_areas = learning_profile.get_weak_areas()
        
        return {
            "success": True,
            "knowledge_point": kp,
            "learning_mode": learning_mode,
            "user_context": {
                "phase": learning_profile.learning_progress.get('user', {}).get('phase', ''),
                "skill_scores": core_scores,
                "weak_areas": weak_areas
            },
            "message": f"已准备开始学习: {kp.get('name', kp_id)}"
        }
    
    @app.post("/api/knowledge-points/{kp_id}/assess")
    async def assess_knowledge_point(kp_id: str, request: Request):
        """对知识点或领域进行能力评估"""
        if not assessor:
            return {"error": "评估功能未启用"}
        
        data = await request.json()
        learning_mode = data.get('learning_mode', 'review')
        question_count = data.get('question_count', 10)
        skill_list = data.get('skill_list', [])
        
        # 优先使用前端传来的skill_list，如果没有则从配置文件获取
        if not skill_list:
            kp = kp_manager.get_knowledge_point(kp_id)
            if kp:
                skill_list = [{"id": kp_id, "name": kp.get('name', kp_id)}]
                for p in kp.get('prerequisites', []):
                    skill_list.append({"id": p, "name": f"前置知识: {p}"})
            else:
                # 作为领域级别处理
                skill_list = [{"id": kp_id, "name": kp_id.replace('_', ' ').title()}]
        
        background = learning_profile.learning_progress.get('user', {}).get('background', {})
        background_str = ', '.join([f"{k}: {v}" for k, v in background.items() if v])
        
        questions = await assessor.generate_assessment(
            skill_list=skill_list,
            learning_mode=learning_mode,
            background_info=background_str,
            question_count=question_count
        )
        
        return {
            "knowledge_point_id": kp_id,
            "knowledge_point_name": skill_list[0].get('name', kp_id) if skill_list else kp_id,
            "learning_mode": learning_mode,
            "questions": questions,
            "total_questions": len(questions)
        }
    
    @app.post("/api/knowledge-points/{kp_id}/submit-assessment")
    async def submit_assessment(kp_id: str, request: Request):
        """提交知识点评估答案"""
        if not assessor:
            return {"error": "评估功能未启用"}
        
        data = await request.json()
        questions = data.get('questions', [])
        user_answers = data.get('answers', [])
        
        if not questions or not user_answers:
            return {"error": "缺少题目或答案"}
        
        assessment_result = assessor.evaluate_answers(questions, user_answers)
        
        phase_definitions = domain_manager.skills_config.get('phase_definitions', [
            {"name": "完全新手", "range": [0, 20]},
            {"name": "入门", "range": [21, 50]},
            {"name": "进阶", "range": [51, 80]},
            {"name": "精通", "range": [81, 100]}
        ])
        
        recommended_phase = assessor.recommend_start_phase(assessment_result, phase_definitions)
        
        initial_scores = assessor.calculate_initial_scores(
            assessment_result=assessment_result,
            core_skills=domain_manager.skills_config.get('skill_tree', {}).get('core_skills', []),
            overall_percentage=assessment_result.get('percentage')
        )
        
        learning_profile.set_initial_scores(initial_scores, mode="assessment")
        learning_profile.set_learning_mode("review")
        
        return {
            "assessment_result": assessment_result,
            "recommended_phase": recommended_phase,
            "initial_scores": initial_scores,
            "learning_mode": "review"
        }
