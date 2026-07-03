"""
知识总结API路由
"""
import json
import asyncio
import logging
from fastapi import Request
import httpx

logger = logging.getLogger(__name__)


def register_summary_routes(app, summarizer):
    """注册知识总结相关路由"""
    
    @app.post("/api/summarize")
    async def trigger_summarize(request: Request):
        data = await request.json()
        domain_id = data.get("domain_id")
        session_count = data.get("session_count")
        
        if not domain_id:
            return {"success": False, "error": "缺少领域ID"}
        
        try:
            result = await summarizer.summarize_knowledge(domain_id, session_count)
            
            if "error" in result:
                return {"success": False, "error": result["error"], "total_count": result.get("total_count", 0)}
            
            return {
                "success": True,
                "summary": result["summary"],
                "period": result["period"],
                "session_count": result["session_count"],
                "last_updated": result["last_updated"],
                "total_count": result["total_count"],
                "submitted_count": result["submitted_count"]
            }
        except (OSError, ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError) as e:
            logger.error("知识总结失败: %s", e, exc_info=True)
            return {"success": False, "error": str(e)}
    
    @app.get("/api/summary/total-count")
    async def get_summary_total_count(domain: str = None):
        if not domain:
            return {"success": False, "error": "缺少领域参数"}
        
        try:
            total_count = summarizer.get_total_session_count(domain)
            return {"success": True, "total_count": total_count}
        except (OSError, ValueError) as e:
            logger.error("获取总会话数失败: %s", e, exc_info=True)
            return {"success": False, "error": str(e), "total_count": 0}
    
    @app.get("/api/summary")
    async def get_summary(domain: str = None):
        if not domain:
            return {"success": False, "error": "缺少领域参数"}
        
        try:
            result = summarizer.get_summary(domain)
            
            if result:
                return {"success": True, "data": result}
            
            return {"success": False, "error": "暂无知识总结"}
        except (OSError, ValueError, json.JSONDecodeError) as e:
            logger.error("获取知识总结失败: %s", e, exc_info=True)
            return {"success": False, "error": str(e)}
    
    @app.get("/api/domains/summaries")
    async def get_all_domain_summaries():
        try:
            summaries = summarizer.get_all_domain_summaries()
            return {"summaries": summaries}
        except (OSError, ValueError, json.JSONDecodeError) as e:
            logger.error("获取领域总结列表失败: %s", e, exc_info=True)
            return {"summaries": []}
