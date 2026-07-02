"""
API路由注册辅助函数
"""
from src.api.chat import register_chat_routes
from src.api.domains import register_domain_routes
from src.api.messages import register_message_routes
from src.api.progress import register_progress_routes
from src.api.settings import register_settings_routes
from src.api.summary import register_summary_routes
from src.api.knowledge_points import register_knowledge_point_routes


def register_all_routes(
    app,
    llm_client,
    session_loader,
    prompt_builder,
    learning_profile,
    response_parser,
    domain_manager,
    domain_generator,
    config_manager,
    summarizer,
    assessor=None,
    prompt_loader=None,
    context_engine=None,
    prompt_manager=None,
):
    """注册所有路由"""
    register_chat_routes(
        app, llm_client, session_loader, prompt_builder, learning_profile,
        response_parser, context_engine=context_engine, prompt_manager=prompt_manager,
    )
    register_domain_routes(app, domain_manager, domain_generator, learning_profile)
    register_message_routes(app, session_loader, domain_manager)
    register_progress_routes(app, domain_manager, learning_profile)
    register_settings_routes(app, config_manager)
    register_summary_routes(app, summarizer)
    register_knowledge_point_routes(app, domain_manager, learning_profile, llm_client, prompt_loader, assessor)
