"""
设置API路由
"""
import logging
from fastapi import Request

logger = logging.getLogger(__name__)


def register_settings_routes(app, config_manager):
    """注册设置相关路由"""
    
    @app.get("/api/settings")
    async def get_settings():
        return {
            "HISTORY_LIMIT": config_manager.get("HISTORY_LIMIT", "2"),
            "LEARNING_TRAJECTORY_LIMIT": config_manager.get("LEARNING_TRAJECTORY_LIMIT", "30"),
            "MAX_RECORDS": config_manager.get("MAX_RECORDS", "30"),
            "LLM_TIMEOUT": config_manager.get("LLM_TIMEOUT", "60"),
            "LOG_LEVEL": config_manager.get("LOG_LEVEL", "INFO"),
            "DEBUG_MODE": config_manager.get("DEBUG_MODE", False)
        }
    
    @app.post("/api/settings")
    async def update_settings(request: Request):
        data = await request.json()
        config_manager.update_system(data)
        return {"success": True, "message": "系统配置已更新"}
    
    @app.get("/api/providers")
    async def get_providers():
        providers = config_manager.get_all_providers()
        active_provider = config_manager.get_active_provider_id()
        
        result = {}
        for pid, pconfig in providers.items():
            api_key = pconfig.get("api_key", "")
            masked_key = api_key[:8] + "****" if len(api_key) > 8 else ""
            result[pid] = {
                "name": pconfig.get("name", pid),
                "api_key": masked_key,
                "model_name": pconfig.get("model_name", ""),
                "base_url": pconfig.get("base_url", ""),
                "endpoint_path": pconfig.get("endpoint_path", ""),
                "custom_endpoint": pconfig.get("custom_endpoint", ""),
                "is_active": pid == active_provider
            }
        
        return {
            "providers": result,
            "active_provider": active_provider
        }
    
    @app.post("/api/providers")
    async def update_provider(request: Request):
        data = await request.json()
        provider_id = data.get("provider_id")
        updates = data.get("updates", {})
        
        if not provider_id:
            return {"success": False, "error": "缺少provider_id"}
        
        config_manager.update_provider(provider_id, updates)
        return {"success": True, "message": "提供商配置已更新"}
    
    @app.post("/api/providers/switch")
    async def switch_provider(request: Request):
        data = await request.json()
        provider_id = data.get("provider_id")
        
        if not provider_id:
            return {"success": False, "error": "缺少provider_id"}
        
        success = config_manager.switch_provider(provider_id)
        if not success:
            return {"success": False, "error": "提供商不存在"}
        
        provider_config = config_manager.get_active_provider_config()
        
        return {
            "success": True,
            "message": f"已切换到 {provider_config.get('name', provider_id)}",
            "provider": {
                "id": provider_id,
                "name": provider_config.get("name", ""),
                "model_name": provider_config.get("model_name", "")
            }
        }
