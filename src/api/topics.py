"""
专题学习API路由
- /api/topics/assess: 专题学习第一步，单次LLM调用返回主题分析+评估题目
- /api/topics/generate-roadmap: 专题学习第二步，根据评估结果生成个性化路线图
"""
import json
import asyncio
import logging
from fastapi import Request
import httpx

logger = logging.getLogger(__name__)


def register_topic_routes(app, domain_manager, domain_generator, learning_profile, assessor):
    """注册专题学习相关路由"""

    @app.post("/api/topics/assess")
    async def assess_topic(request: Request):
        """专题学习第一步：单次LLM调用返回主题分析+评估题目

        请求体: {"user_input": "XGBoost 算法"}
        响应: {
            "success": true,
            "topic_analysis": {...},
            "questions": [...],
            "total_questions": 8
        }
        """
        data = await request.json()
        user_input = data.get('user_input', '').strip()
        if not user_input:
            return {"error": "输入不能为空"}

        if not assessor:
            return {"error": "评估功能未启用"}

        try:
            result = await assessor.generate_topic_assessment(user_input)
            if not result:
                return {"error": "主题评估生成失败，请重试"}

            questions = result.get('questions', [])
            if not questions:
                return {"error": "未生成任何评估题目"}

            return {
                "success": True,
                "topic_analysis": result.get('topic_analysis', {}),
                "questions": questions,
                "total_questions": len(questions)
            }
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"专题评估失败: {e}", exc_info=True)
            return {"error": f"生成失败: {str(e)}"}

    @app.post("/api/topics/generate-roadmap")
    async def generate_topic_roadmap(request: Request):
        """专题学习第二步：根据评估结果生成个性化学习路线图

        请求体: {
            "user_input": "XGBoost 算法",
            "topic_analysis": {...},
            "questions": [...],
            "answers": [...]
        }
        响应: {
            "success": true,
            "config": {...},  // 完整领域配置
            "assessment_result": {...}
        }
        """
        data = await request.json()
        user_input = data.get('user_input', '').strip()
        topic_analysis = data.get('topic_analysis', {})
        questions = data.get('questions', [])
        user_answers = data.get('answers', [])

        if not user_input:
            return {"error": "输入不能为空"}
        if not questions or not user_answers:
            return {"error": "缺少题目或答案"}

        if not assessor:
            return {"error": "评估功能未启用"}

        try:
            assessment_result = assessor.evaluate_answers(questions, user_answers)

            config = await domain_generator.generate_topic_roadmap(
                user_input=user_input,
                topic_analysis=topic_analysis,
                assessment_result=assessment_result
            )

            return {
                "success": True,
                "config": config,
                "assessment_result": assessment_result,
                "message": f"已为 '{user_input}' 生成个性化学习路线图"
            }
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"生成专题路线图失败: {e}", exc_info=True)
            return {"error": f"生成失败: {str(e)}"}
