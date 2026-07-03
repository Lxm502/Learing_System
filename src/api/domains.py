"""
领域管理API路由
"""
import json
import asyncio
import logging
from fastapi import Request
import httpx

logger = logging.getLogger(__name__)


def register_domain_routes(app, domain_manager, domain_generator, learning_profile):
    """注册领域管理相关路由"""
    
    @app.get("/api/domains")
    async def list_domains():
        domains_dir = domain_manager.domains_dir
        domain_list = []
        for d in sorted(domains_dir.iterdir()):
            if d.is_dir():
                skills_file = d / 'skills.json'
                if skills_file.exists():
                    try:
                        config = json.loads(skills_file.read_text(encoding='utf-8'))
                        domain_list.append({
                            "id": d.name,
                            "name": config.get('domain_name', d.name),
                            "icon": config.get('domain_icon', '📚')
                        })
                    except (json.JSONDecodeError, OSError) as e:
                        logger.warning(f"读取领域配置失败 {d.name}: {e}")
                        domain_list.append({"id": d.name, "name": d.name, "icon": "📚"})
        return {"domains": domain_list, "active_domain": domain_manager.domain_id}
    
    @app.get("/api/domains/active")
    async def get_active_domain():
        skills_config = domain_manager.skills_config
        return {
            "id": domain_manager.domain_id,
            "name": skills_config.get('domain_name', domain_manager.domain_id),
            "icon": skills_config.get('domain_icon', '📚')
        }
    
    @app.post("/api/domains/switch")
    async def switch_domain(request: Request):
        data = await request.json()
        new_domain_id = data.get('domain_id', '')
        if not new_domain_id:
            return {"error": "领域ID不能为空"}

        success = domain_manager.switch_domain(new_domain_id)
        if not success:
            return {"error": "领域不存在"}

        learning_profile.learning_progress = learning_profile._load_learning_progress()

        skills_config = domain_manager.skills_config
        return {
            "success": True,
            "domain_id": domain_manager.domain_id,
            "domain_name": skills_config.get('domain_name', ''),
            "domain_icon": skills_config.get('domain_icon', '📚'),
            "phase": learning_profile.learning_progress.get('user', {}).get('phase', ''),
            "goal": skills_config.get('goal_template', '')
        }
    
    @app.post("/api/domains/generate")
    async def generate_domain(request: Request):
        data = await request.json()
        topic = data.get('topic', '').strip()
        if not topic:
            return {"error": "领域名称不能为空"}
        
        try:
            config = await domain_generator.generate_domain_config(topic)
            return {
                "success": True,
                "config": config,
                "message": f"已为 '{topic}' 生成领域配置"
            }
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"生成领域配置失败: {e}", exc_info=True)
            return {"error": f"生成失败: {str(e)}"}
    
    @app.post("/api/domains/create")
    async def create_domain(request: Request):
        data = await request.json()
        config = data.get('config', {})
        if not config or 'domain_id' not in config:
            return {"error": "配置不完整"}

        learning_mode = data.get('learning_mode', 'beginner')
        # 前端 "topic" 模式映射为后端 "review"
        if learning_mode == 'topic':
            learning_mode = 'review'
        if learning_mode not in ('beginner', 'review', 'focused'):
            learning_mode = 'beginner'
        skip_assessment = bool(data.get('skip_assessment', False))

        try:
            domain_id = await domain_generator.create_domain(
                config,
                learning_mode=learning_mode,
                skip_assessment=skip_assessment
            )
            domain_manager.switch_domain(domain_id)
            learning_profile.learning_progress = learning_profile._load_learning_progress()

            return {
                "success": True,
                "domain_id": domain_id,
                "domain_name": config.get('domain_name', ''),
                "learning_mode": learning_mode,
                "skip_assessment": skip_assessment,
                "message": "领域创建成功！"
            }
        except ValueError as e:
            if "领域已存在" in str(e):
                domain_id = config.get('domain_id')
                domain_manager.switch_domain(domain_id)
                learning_profile.learning_progress = learning_profile._load_learning_progress()
                return {
                    "success": True,
                    "domain_id": domain_id,
                    "domain_name": config.get('domain_name', ''),
                    "learning_mode": learning_mode,
                    "skip_assessment": skip_assessment,
                    "message": "领域已存在，已自动切换"
                }
            else:
                logger.error(f"创建领域失败: {e}", exc_info=True)
                return {"error": f"创建失败: {str(e)}"}
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, OSError) as e:
            logger.error(f"创建领域失败: {e}", exc_info=True)
            return {"error": f"创建失败: {str(e)}"}
    
    @app.delete("/api/domains/{domain_id}")
    async def delete_domain(domain_id: str):
        """删除领域及其所有相关数据"""
        if not domain_id:
            return {"error": "领域ID不能为空"}
        
        # 检查是否只剩一个领域
        all_domains = domain_manager.list_all_domains()
        if len(all_domains) <= 1:
            return {"error": "无法删除最后一个领域，系统至少需要保留一个领域"}
        
        result = domain_manager.delete_domain(domain_id)
        
        if result.get('success'):
            # 如果删除的是当前领域，自动切换到第一个可用领域
            all_domains = domain_manager.list_all_domains()
            if all_domains:
                first_domain = all_domains[0]['id']
                domain_manager.switch_domain(first_domain)
                learning_profile.learning_progress = learning_profile._load_learning_progress()
        
        return result
