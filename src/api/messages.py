"""
消息API路由
"""
import logging

logger = logging.getLogger(__name__)


def register_message_routes(app, session_loader, domain_manager):
    """注册消息相关路由"""

    @app.get("/api/messages/today")
    async def messages_today():
        try:
            messages = session_loader.get_today_messages(domain_id=domain_manager.domain_id)
            return {"messages": messages, "count": len(messages)}
        except (OSError, ValueError) as e:
            logger.error(f"获取今日消息失败: {e}")
            return {"messages": [], "count": 0}

    @app.get("/api/messages/last")
    async def messages_last():
        try:
            messages = session_loader.get_last_session_messages(domain_id=domain_manager.domain_id)
            return {"messages": messages, "count": len(messages)}
        except (OSError, ValueError) as e:
            logger.error(f"获取最近消息失败: {e}")
            return {"messages": [], "count": 0}

    @app.get("/api/messages/all")
    async def messages_all():
        try:
            messages = session_loader.get_all_session_messages(domain_id=domain_manager.domain_id)
            return {"messages": messages, "count": len(messages) // 2}
        except (OSError, ValueError) as e:
            logger.error(f"获取所有消息失败: {e}")
            return {"messages": [], "count": 0}
