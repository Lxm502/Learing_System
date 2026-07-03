"""
聊天相关API路由
"""
import json
import datetime
import asyncio
import logging
from fastapi import Request
from fastapi.responses import StreamingResponse
import httpx

logger = logging.getLogger(__name__)


def register_chat_routes(
    app,
    llm_client,
    session_loader,
    prompt_builder,
    learning_profile,
    response_parser,
    context_engine=None,
    prompt_manager=None,
):
    """注册聊天相关路由

    Args:
        context_engine: LearningContextCompressor 实例（可选），负责 token 跟踪与历史压缩
        prompt_manager: SystemPromptManager 实例（可选），负责预生成 prompt 的读取与更新
    """

    @app.post("/api/chat")
    async def chat(request: Request):
        data = await request.json()
        user_question = data.get('message', data.get('question', '')).strip()
        history_count = int(data.get('history_count', 0))
        background = data.get('background', {})

        if not user_question:
            logger.warning("聊天请求 | 问题为空")
            return {"error": "问题不能为空"}

        if not llm_client.api_key:
            logger.warning("聊天请求 | API Key 未配置")
            return {"error": "API Key 未配置，请在设置中配置模型"}

        if background:
            learning_profile.learning_progress['user']['background'].update(background)

        learning_profile.learning_progress.setdefault('current_focus', {})['training_priorities'] = [user_question[:30]]
        learning_profile._save_learning_progress()

        # ── 1. 加载 system prompt（优先使用预生成文件，回退到实时组装） ──
        domain_id = learning_profile.domain_manager.domain_id
        system_prompt = ""
        if prompt_manager:
            system_prompt = prompt_manager.load_prompt(domain_id)
        if not system_prompt:
            system_prompt = prompt_builder._build_prompt()

        messages = [{"role": "system", "content": system_prompt}]

        # ── 2. 加载历史会话 ──
        if history_count > 0:
            history = session_loader.get_sessions_history(
                limit=history_count,
                domain_id=domain_id,
            )
            messages.extend(history)

        messages.append({"role": "user", "content": user_question})

        # ── 3. 上下文压缩检查（仅在超阈值时触发） ──
        if context_engine:
            prompt_tokens = llm_client.estimate_prompt_tokens(messages)
            if context_engine.should_compress(prompt_tokens):
                logger.info(
                    f"压缩触发 | prompt_tokens={prompt_tokens} "
                    f"threshold={context_engine.threshold_tokens}"
                )
                messages = context_engine.compress(
                    messages, current_tokens=prompt_tokens
                )

        # ── 4. 流式响应 ──
        full_content = ""
        lock = asyncio.Lock()
        stream_done = asyncio.Event()

        async def content_generator():
            nonlocal full_content
            try:
                async for chunk in llm_client.stream_chat(
                    messages,
                    yield_full_text=True,
                ):
                    async with lock:
                        full_content = chunk
                    yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.01)
            except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                error_msg = str(e)
                logger.error(f"聊天流错误: {error_msg}", exc_info=True)
                yield f"data: {json.dumps({'error': error_msg}, ensure_ascii=False)}\n\n"
                return

            stream_done.set()
            yield "data: [DONE]\n\n"

        async def save_session_after_stream():
            """等待流结束，保存会话并异步更新 prompt"""
            max_wait = 120
            waited = 0
            while waited < max_wait:
                try:
                    await asyncio.wait_for(stream_done.wait(), timeout=2)
                    break
                except asyncio.TimeoutError:
                    waited += 2
                    async with lock:
                        if not full_content:
                            continue

            if not full_content:
                logger.warning("聊天响应超时，跳过保存")
                return

            try:
                update_data = response_parser.extract_progress(
                    full_content,
                    learning_profile.domain_manager.skills_config,
                )

                # 保存会话文件
                session_date = datetime.datetime.now().strftime('%Y-%m-%d')
                session_time = datetime.datetime.now().strftime('%H-%M-%S')
                sessions_dir = learning_profile.domain_manager.sessions_dir / session_date
                sessions_dir.mkdir(parents=True, exist_ok=True)
                session_file = sessions_dir / f'{session_time}_session-notes.md'
                session_file.write_text(
                    f"## 用户问题\n{user_question}\n\n## AI回答\n{full_content}\n",
                    encoding='utf-8',
                )

                # 更新学习进度
                learning_profile.update_progress(update_data, user_question)

                # ── 5. 异步更新 system prompt 中的用户画像 ──
                if prompt_manager:
                    try:
                        prompt_manager.update_user_context(
                            domain_id=domain_id,
                            learning_progress=learning_profile.learning_progress,
                            skills_config=learning_profile.domain_manager.skills_config,
                        )
                    except (OSError, ValueError, TypeError) as e:
                        logger.warning(f"异步更新用户画像失败: {e}")

                logger.info("会话后台保存完成 | prompt 已更新")
            except (OSError, ValueError, TypeError) as e:
                logger.error(f"保存会话失败: {e}", exc_info=True)

        asyncio.create_task(save_session_after_stream())

        return StreamingResponse(content_generator(), media_type='text/event-stream')