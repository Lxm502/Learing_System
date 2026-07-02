"""
进度API路由
"""
import logging
from fastapi import Request

logger = logging.getLogger(__name__)


def register_progress_routes(app, domain_manager, learning_profile):
    """注册进度相关路由"""
    
    @app.get("/api/progress")
    async def get_progress():
        skills_config = domain_manager.skills_config
        progress = learning_profile.learning_progress
        
        core_skills = progress.get('skills', {}).get('core', {})
        skill_keys = [
            {"id": skill['id'], "name": skill['name']} 
            for skill in skills_config.get('skill_tree', {}).get('core_skills', [])
        ]
        
        return {
            "domain_id": domain_manager.domain_id,
            "domain_name": skills_config.get('domain_name', ''),
            "domain_icon": skills_config.get('domain_icon', '📚'),
            "phase": progress.get('user', {}).get('phase', ''),
            "learning_mode": progress.get('user', {}).get('learning_mode', 'beginner'),
            "goal": skills_config.get('goal_template', ''),
            "history_count": len(learning_profile.get_history()),
            "progress": {
                "skills": {
                    "core": core_skills
                }
            },
            "skill_keys": skill_keys,
            "recommendations": learning_profile.get_learning_recommendations(),
            "weak_areas": learning_profile.get_weak_areas()
        }
    
    @app.post("/api/progress/learning-mode")
    async def set_learning_mode(request: Request):
        """设置学习模式"""
        data = await request.json()
        mode = data.get('mode', 'beginner')
        
        learning_profile.set_learning_mode(mode)
        
        return {
            "success": True,
            "learning_mode": mode,
            "message": f"学习模式已设置为: {mode}"
        }
    
    @app.post("/api/progress/set-scores")
    async def set_initial_scores(request: Request):
        """设置初始技能分数（用于评估后或手动设置）"""
        data = await request.json()
        skill_scores = data.get('skill_scores', {})
        mode = data.get('mode', 'manual')
        
        learning_profile.set_initial_scores(skill_scores, mode)
        
        return {
            "success": True,
            "scores": skill_scores,
            "message": "初始分数设置成功"
        }
    
    @app.get("/api/progress/skill-scores")
    async def get_skill_scores():
        """获取技能分数摘要"""
        return {
            "summary": learning_profile.get_skill_scores_summary(),
            "weak_areas": learning_profile.get_weak_areas()
        }
