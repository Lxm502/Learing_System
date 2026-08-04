"""
自适应习题训练 API 路由

端点：
  - POST /api/exercise/start   选题/出题，返回题面（支持 topic_focus 焦点出题）
  - POST /api/exercise/chat    SSE 流式引导（复用 chat.py SSE 管道模式）
  - POST /api/exercise/next    下一题
  - GET  /api/exercise/status  当前训练状态机快照（剔除 reference_answer）
  - POST /api/exercise/abandon 放弃当前训练，清理后端 training_state
  - POST /api/exercise/assess-topic          自由知识点评估出题
  - POST /api/exercise/submit-topic-assessment 提交评估并写入画像

复用：
  - LLMClient.stream_chat 流式
  - ResponseParser.extract_progress 解析训练 prompt 的 session_update（零改造）
  - LearningProfile.update_progress / add_topic_assessment 更新画像
  - ExerciseSession.build_messages / advance_round
  - SkillAssessor.generate_topic_assessment / evaluate_answers 自由知识点评估
"""
import asyncio
import datetime
import json
import logging

import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)


def register_exercise_routes(
    app,
    exercise_session,
    llm_client,
    learning_profile,
    response_parser,
    context_engine=None,
    assessor=None,
):
    """注册自适应习题训练相关路由

    Args:
        exercise_session: ExerciseSession 实例
        llm_client: LLMClient 实例
        learning_profile: LearningProfile 实例
        response_parser: ResponseParser 实例
        context_engine: 可选，LearningContextCompressor 实例
        assessor: 可选，SkillAssessor 实例（用于自由知识点评估）
    """

    @app.post("/api/exercise/start")
    async def exercise_start(request: Request):
        """开始训练：选题/出题，返回题面（不含 reference_answer）

        请求体可选 topic_focus（自由文本训练焦点），透传给 LLM 兜底出题。
        """
        data = await request.json()
        skill_ids = data.get("skill_ids")
        topic_focus = (data.get("topic_focus") or "").strip() or None

        try:
            result = await exercise_session.start_training(skill_ids, topic_focus=topic_focus)
            return result
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError) as e:
            # 兜底捕获 httpx 异常（ReadTimeout/NetworkError 等），避免 500
            logger.error(f"开始训练失败: {type(e).__name__}: {e}", exc_info=True)
            return {"success": False, "error": f"出题失败：{type(e).__name__}"}

    @app.post("/api/exercise/chat")
    async def exercise_chat(request: Request):
        """训练引导 SSE 流式端点

        请求体: {"answer": "用户作答"}
        响应: SSE 流式，格式同 /api/chat
        """
        data = await request.json()
        user_answer = (data.get("answer") or "").strip()

        if not exercise_session.get_training_state():
            return {"error": "无训练状态，请先调用 /api/exercise/start"}

        if not llm_client.api_key:
            return {"error": "API Key 未配置，请在设置中配置模型"}

        try:
            messages = exercise_session.build_messages(user_answer)
        except ValueError as e:
            return {"error": str(e)}

        # 上下文压缩（可选，超阈值时触发）
        if context_engine:
            prompt_tokens = llm_client.estimate_prompt_tokens(messages)
            if context_engine.should_compress(prompt_tokens):
                logger.info(f"训练上下文压缩触发 | tokens={prompt_tokens}")
                messages = context_engine.compress(messages, current_tokens=prompt_tokens)

        full_content = ""
        lock = asyncio.Lock()
        stream_done = asyncio.Event()

        async def content_generator():
            nonlocal full_content
            try:
                async for chunk in llm_client.stream_chat(messages, yield_full_text=True):
                    async with lock:
                        full_content = chunk
                    yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
            except (ValueError, RuntimeError, httpx.HTTPError,
                    asyncio.TimeoutError, json.JSONDecodeError) as e:
                logger.error(f"训练流错误: {e}", exc_info=True)
                yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
                return
            stream_done.set()
            yield "data: [DONE]\n\n"

        async def save_session_after_stream():
            """等待流结束，推进状态机 + 更新画像 + 保存会话

            单次 await 等待 stream_done 事件（120s 超时），避免原 2s 轮询空转。
            流异常时 content_generator 会 set 事件并 return，此时 full_content 为空 → 早退。
            """
            try:
                await asyncio.wait_for(stream_done.wait(), timeout=120)
            except asyncio.TimeoutError:
                logger.warning("训练响应超时(120s)，跳过保存")
                return

            if not full_content:
                # 流异常中断：content_generator 已 set 事件但未产出内容
                logger.warning("训练流未产出内容，跳过保存")
                return

            try:
                skills_config = learning_profile.domain_manager.skills_config
                update_data = response_parser.extract_progress(full_content, skills_config)

                # 提取 training_meta（零改造 ResponseParser，单独解析）
                parsed = response_parser.extract_json_from_response(full_content)
                training_meta = parsed.get("training_meta", {}) if isinstance(parsed, dict) else {}

                # 推进训练状态机（传 user_answer/assistant_reply 供 multi-turn 历史累积）
                exercise_session.advance_round(
                    training_meta,
                    user_answer=user_answer,
                    assistant_reply=full_content,
                )

                # 线索隔离审计（§12.2）：检测 LLM 回复是否泄漏未揭示线索
                audit = exercise_session.audit_reply_leak(full_content)
                if audit["leaked_indices"]:
                    logger.warning(
                        "线索隔离审计告警 | leaked=%s max_overlap=%.2f%%",
                        audit["leaked_indices"],
                        audit["max_overlap"] * 100,
                    )

                # 更新学习画像（复用 update_progress，取历史最低值兜底乐观偏差）
                learning_profile.update_progress(update_data, user_answer)

                # 保存训练会话文件
                _save_training_session_file(learning_profile, user_answer, full_content)

                logger.info("训练会话后台保存完成 | 状态机已推进")
            except (OSError, ValueError, TypeError) as e:
                logger.error(f"保存训练会话失败: {e}", exc_info=True)

        asyncio.create_task(save_session_after_stream())
        return StreamingResponse(content_generator(), media_type="text/event-stream")

    @app.post("/api/exercise/next")
    async def exercise_next(request: Request):
        """下一题"""
        try:
            return await exercise_session.next_exercise()
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError) as e:
            logger.error(f"下一题失败: {type(e).__name__}: {e}", exc_info=True)
            return {"success": False, "error": f"出题失败：{type(e).__name__}"}

    @app.get("/api/exercise/status")
    async def exercise_status():
        """当前训练状态机快照（已剔除 reference_answer）"""
        return exercise_session.get_public_training_state()

    @app.post("/api/exercise/abandon")
    async def exercise_abandon():
        """放弃当前训练，清理后端 training_state

        用户主动退出训练时调用，避免下次进入仍提示恢复一个用户已不想要的训练。
        与 COMPLETE 自动清理不同：abandon 是用户主动放弃，未完成的题目不计入 exercise_history。
        """
        try:
            exercise_session.clear_training_state()
            logger.info("用户放弃训练，已清理 training_state")
            return {"success": True}
        except (OSError, ValueError) as e:
            logger.error(f"放弃训练失败: {e}", exc_info=True)
            return {"success": False, "error": f"清理失败：{e}"}

    # ──────────────────────────────────────────────────────
    # 自由知识点评估（训练前可选环节）
    # ──────────────────────────────────────────────────────

    @app.post("/api/exercise/assess-topic")
    async def exercise_assess_topic(request: Request):
        """针对用户输入的自由知识点生成评估问卷

        请求体: {"topic": "窗口函数"}
        复用 SkillAssessor.generate_topic_assessment（支持自由文本主题）。
        """
        if not assessor:
            return {"success": False, "error": "评估功能未启用"}

        data = await request.json()
        topic = (data.get("topic") or "").strip()
        if not topic:
            return {"success": False, "error": "请输入要评估的知识点"}

        try:
            result = await assessor.generate_topic_assessment(topic)
            if not result or "questions" not in result:
                return {"success": False, "error": "评估问卷生成失败，请重试或跳过评估"}

            questions = result.get("questions", [])
            return {
                "success": True,
                "topic_analysis": result.get("topic_analysis", {}),
                "questions": questions,
                "total_questions": len(questions),
            }
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError) as e:
            logger.error(f"自由知识点评估生成失败: {type(e).__name__}: {e}", exc_info=True)
            return {"success": False, "error": f"评估生成失败：{type(e).__name__}"}

    @app.post("/api/exercise/submit-topic-assessment")
    async def exercise_submit_topic_assessment(request: Request):
        """提交自由知识点评估答案，写入画像 topic_assessments

        请求体: {"topic": "...", "topic_analysis": {...}, "questions": [...], "answers": [0,2,1,...]}
        复用 SkillAssessor.evaluate_answers + LearningProfile.add_topic_assessment。
        """
        if not assessor:
            return {"success": False, "error": "评估功能未启用"}

        data = await request.json()
        topic = (data.get("topic") or "").strip()
        topic_analysis = data.get("topic_analysis", {}) or {}
        questions = data.get("questions", [])
        answers = data.get("answers", [])

        if not questions or not answers:
            return {"success": False, "error": "缺少题目或答案"}

        try:
            assessment_result = assessor.evaluate_answers(questions, answers)
            # 写入画像 topic_assessments（不入 skills.core，避免污染固定技能分数）
            learning_profile.add_topic_assessment(topic, topic_analysis, assessment_result)
            return {
                "success": True,
                "assessment_result": assessment_result,
            }
        except (ValueError, TypeError, OSError) as e:
            logger.error(f"提交自由知识点评估失败: {e}", exc_info=True)
            return {"success": False, "error": f"评估提交失败：{e}"}


def _save_training_session_file(learning_profile, user_answer: str, full_content: str) -> None:
    """保存训练会话到 sessions/{domain_id}/{date}/{time}_exercise-session.md"""
    session_date = datetime.datetime.now().strftime("%Y-%m-%d")
    session_time = datetime.datetime.now().strftime("%H-%M-%S")
    sessions_dir = learning_profile.domain_manager.sessions_dir / session_date
    sessions_dir.mkdir(parents=True, exist_ok=True)
    session_file = sessions_dir / f"{session_time}_exercise-session.md"
    session_file.write_text(
        f"## 训练作答\n{user_answer}\n\n## AI引导\n{full_content}\n",
        encoding="utf-8",
    )
