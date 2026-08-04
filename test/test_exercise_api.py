"""
自适应习题训练 API 路由测试

覆盖：
  - POST /api/exercise/start（题库题 + LLM 出题 + 答案隔离）
  - POST /api/exercise/chat（SSE 流式 + 后台状态机推进）
  - POST /api/exercise/next
  - GET  /api/exercise/status
"""
import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

from src.exercise_session import ExerciseSession
from src.api.exercise import register_exercise_routes


# ── 公共辅助 ────────────────────────────────────────────────

def _make_exercise(exercise_id="ex_001", title="测试题", stem="测试题面",
                   skill_ids=("syntax",), difficulty=0.5,
                   reference_answer="参考答案", clues=("线索1", "线索2"),
                   known_conditions=("条件1",), common_misconceptions=("误区1",)):
    return {
        "exercise_id": exercise_id,
        "title": title,
        "skill_ids": list(skill_ids),
        "difficulty": difficulty,
        "stem": stem,
        "known_conditions": list(known_conditions),
        "reference_answer": reference_answer,
        "clues": list(clues),
        "common_misconceptions": list(common_misconceptions),
        "framework_template": "分解-选择-组装-验证",
        "created_at": "2026-07-31",
    }


def _write_exercise_file(domain_dir, exercise):
    from pathlib import Path
    ex_dir = Path(domain_dir) / "exercises"
    ex_dir.mkdir(parents=True, exist_ok=True)
    f = ex_dir / f"{exercise['exercise_id']}.json"
    f.write_text(json.dumps(exercise, ensure_ascii=False), encoding="utf-8")
    return f


async def _stream_gen(chunks):
    """模拟 LLMClient.stream_chat(yield_full_text=True) 的累积全文行为"""
    acc = ""
    for c in chunks:
        acc += c
        yield acc


def _build_training_llm_response(verdict="wrong", converged=False, training="本轮主题"):
    """构造一份合规的训练 LLM 响应（教学内容 + 末尾 JSON 代码块）"""
    return (
        "你用的思路有点问题，想想看 LIMIT 和窗口函数的区别？\n"
        "```json\n"
        "{\n"
        '  "session_update": {\n'
        f'    "training": "{training}",\n'
        '    "scores": {"syntax": 30},\n'
        '    "errors": ["混淆了 LIMIT 与窗口函数"],\n'
        '    "phase": "入门",\n'
        '    "phase_note": "对窗口函数理解不足",\n'
        '    "next_steps": ["复习窗口函数语法"],\n'
        '    "learning_records": ["[07-31] 窗口函数 | 部分 | 弱：PARTITION BY"],\n'
        '    "training_meta": {\n'
        f'      "verdict": "{verdict}",\n'
        '      "ladder_round": 0,\n'
        '      "missing_clues": ["clue_0"],\n'
        '      "missing_concepts": ["窗口函数"],\n'
        f'      "converged": {str(converged).lower()}\n'
        "    }\n"
        "  }\n"
        "}\n"
        "```"
    )


# ── app fixture ────────────────────────────────────────────

@pytest.fixture
def exercise_app(setup_domain, mock_llm_client, prompt_loader,
                 domain_manager, learning_profile, response_parser, skill_assessor):
    """构建注册了 exercise 路由的 FastAPI app"""
    mock_llm_client.api_key = "test-key"

    exercise_session = ExerciseSession(
        llm_client=mock_llm_client,
        prompt_loader=prompt_loader,
        domain_manager=domain_manager,
        learning_profile=learning_profile,
    )

    app = FastAPI()
    register_exercise_routes(
        app, exercise_session, mock_llm_client, learning_profile, response_parser,
        assessor=skill_assessor,
    )
    # 挂载 exercise_session 到 app state 供测试访问
    app.state.exercise_session = exercise_session
    return app


@pytest.fixture
def client(exercise_app):
    """同步 TestClient（用于非流式端点）"""
    return TestClient(exercise_app)


# ============================================================
# POST /api/exercise/start
# ============================================================

class TestExerciseStart:
    """开始训练端点"""

    def test_start_with_llm_generation(self, client, mock_llm_client):
        """题库空时 LLM 出题，返回题面"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(stem="LLM 题"), ensure_ascii=False)
        resp = client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["stem"] == "LLM 题"
        assert data["phase"] == "PRESENTING"
        assert data["round"] == 0

    def test_start_with_bank_exercise(self, client, setup_domain, mock_llm_client):
        """题库有题时优先用题库题"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_bank", stem="题库题面"
        ))
        resp = client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        data = resp.json()
        assert data["exercise_id"] == "ex_bank"
        assert data["stem"] == "题库题面"
        mock_llm_client.chat.assert_not_awaited()

    def test_start_response_excludes_reference_answer(self, client, mock_llm_client):
        """start 响应绝不含 reference_answer（答案隔离铁律）"""
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(reference_answer="SUPER_SECRET"), ensure_ascii=False
        )
        resp = client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        data = resp.json()
        assert "reference_answer" not in data
        assert "SUPER_SECRET" not in json.dumps(data, ensure_ascii=False)

    def test_start_no_skill_ids(self, client, mock_llm_client):
        """skill_ids 缺省时不报错"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        resp = client.post("/api/exercise/start", json={})
        assert resp.status_code == 200
        assert resp.json()["success"] is True

    def test_start_llm_failure_returns_error(self, client, mock_llm_client):
        """LLM 出题彻底失败时返回 error"""
        mock_llm_client.chat.return_value = "always invalid"
        resp = client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        data = resp.json()
        assert data["success"] is False
        assert "error" in data

    def test_start_assessment_recommended_flag(self, client, mock_llm_client):
        """画像全 0 分时 assessment_recommended=True"""
        client.app.state.exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 0, "oop": 0, "stdlib": 0
        }
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        resp = client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        assert resp.json()["assessment_recommended"] is True


# ============================================================
# GET /api/exercise/status
# ============================================================

class TestExerciseStatus:
    """状态查询端点"""

    def test_status_empty_when_no_training(self, client):
        resp = client.get("/api/exercise/status")
        assert resp.status_code == 200
        assert resp.json() == {}

    def test_status_returns_public_state(self, client, mock_llm_client):
        """status 返回状态快照且剔除 reference_answer"""
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(reference_answer="SECRET"), ensure_ascii=False
        )
        client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        resp = client.get("/api/exercise/status")
        data = resp.json()
        assert data["phase"] == "PRESENTING"
        assert "reference_answer" not in data["current_exercise_snapshot"]


# ============================================================
# POST /api/exercise/next
# ============================================================

class TestExerciseNext:
    """下一题端点"""

    def test_next_returns_new_exercise(self, client, setup_domain, mock_llm_client):
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", stem="第一题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_002", stem="第二题"
        ))
        client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        # 标记第一题完成
        client.app.state.exercise_session.get_training_state()["done_exercises"].append("ex_001")
        client.app.state.exercise_session.profile._save_learning_progress()

        resp = client.post("/api/exercise/next", json={})
        data = resp.json()
        assert data["exercise_id"] == "ex_002"
        assert data["phase"] == "PRESENTING"


# ============================================================
# POST /api/exercise/chat（SSE 流式 + 后台状态机推进）
# ============================================================

class TestExerciseChat:
    """训练引导 SSE 端点"""

    def test_chat_without_state_returns_error(self, client):
        """无训练状态时 chat 返回 error"""
        resp = client.post("/api/exercise/chat", json={"answer": "我的作答"})
        data = resp.json()
        assert "error" in data
        assert "无训练状态" in data["error"]

    def test_chat_streams_sse_content(self, client, mock_llm_client):
        """chat 返回 SSE 流式内容"""
        # 先 start
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})

        # 配置 stream_chat 返回 async generator
        chunks = ["你用的", "思路有问题", "，想想看？"]
        mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen(chunks)

        resp = client.post("/api/exercise/chat", json={"answer": "SELECT * FROM t LIMIT 3"})
        assert resp.status_code == 200
        # SSE 内容应包含 data: 行
        text = resp.text
        assert "data: " in text
        assert "[DONE]" in text
        # 最后累积全文应包含所有 chunk
        assert "思路有问题" in text
        assert "想想看？" in text

    def test_chat_sse_includes_training_meta_json(self, client, mock_llm_client):
        """SSE 流应包含 LLM 末尾的 training_meta JSON"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})

        llm_response = _build_training_llm_response(verdict="wrong")
        mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])

        resp = client.post("/api/exercise/chat", json={"answer": "作答"})
        text = resp.text
        assert "verdict" in text
        assert "training_meta" in text

    @pytest.mark.asyncio
    async def test_chat_advances_state_machine(self, exercise_app, mock_llm_client):
        """后台任务应推进训练状态机（wrong → SCAFFOLDING R1）"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)

        async with AsyncClient(transport=ASGITransport(app=exercise_app), base_url="http://test") as ac:
            await ac.post("/api/exercise/start", json={"skill_ids": ["syntax"]})

            llm_response = _build_training_llm_response(verdict="wrong")
            mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])

            await ac.post("/api/exercise/chat", json={"answer": "作答"})

            # 等待后台 save_session_after_stream 完成
            await asyncio.sleep(0.3)

        ts = exercise_app.state.exercise_session.get_training_state()
        assert ts["phase"] == "SCAFFOLDING"
        assert ts["round"] == 1
        # multi-turn：首轮推进入 recent_turns，history_digest 为空
        assert len(ts["recent_turns"]) == 1
        assert len(ts["history_digest"]) == 0
        assert ts["recent_turns"][0]["verdict"] == "wrong"
        assert ts["recent_turns"][0]["user_answer"] == "作答"
        assert ts["recent_turns"][0]["assistant_reply"] == llm_response

    @pytest.mark.asyncio
    async def test_chat_correct_converges_to_consolidate(self, exercise_app, mock_llm_client):
        """答对时后台推进到 CONSOLIDATE"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        async with AsyncClient(transport=ASGITransport(app=exercise_app), base_url="http://test") as ac:
            await ac.post("/api/exercise/start", json={"skill_ids": ["syntax"]})

            llm_response = _build_training_llm_response(verdict="correct")
            mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])

            await ac.post("/api/exercise/chat", json={"answer": "正确作答"})
            await asyncio.sleep(0.3)

        ts = exercise_app.state.exercise_session.get_training_state()
        assert ts["phase"] == "CONSOLIDATE"

    @pytest.mark.asyncio
    async def test_chat_saves_session_file(self, exercise_app, mock_llm_client, setup_domain):
        """后台任务应保存训练会话文件"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        async with AsyncClient(transport=ASGITransport(app=exercise_app), base_url="http://test") as ac:
            await ac.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
            llm_response = _build_training_llm_response()
            mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])
            await ac.post("/api/exercise/chat", json={"answer": "我的作答"})
            await asyncio.sleep(0.3)

        # 检查会话文件生成
        import datetime as dt
        session_date = dt.date.today().isoformat()
        sessions_dir = setup_domain["sessions_dir"] / "python" / session_date
        assert sessions_dir.exists()
        files = list(sessions_dir.glob("*_exercise-session.md"))
        assert len(files) >= 1
        content = files[0].read_text(encoding="utf-8")
        assert "我的作答" in content

    @pytest.mark.asyncio
    async def test_chat_updates_learning_profile(self, exercise_app, mock_llm_client):
        """后台任务应更新学习画像（技能分数）"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        async with AsyncClient(transport=ASGITransport(app=exercise_app), base_url="http://test") as ac:
            await ac.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
            llm_response = _build_training_llm_response()
            mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])
            await ac.post("/api/exercise/chat", json={"answer": "作答"})
            await asyncio.sleep(0.3)

        profile = exercise_app.state.exercise_session.profile
        # update_progress 应已更新（history 至少 1 条）
        assert len(profile.get_history()) >= 1

    def test_chat_empty_answer_still_works(self, client, mock_llm_client):
        """空作答不应崩溃（R0 引导启动）"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        client.post("/api/exercise/start", json={"skill_ids": ["syntax"]})
        mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen(["请先思考题目要求"])
        resp = client.post("/api/exercise/chat", json={"answer": ""})
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_chat_multi_turn_messages_grow_with_history(self, exercise_app, mock_llm_client):
        """连续 chat：第 3 次时 stream_chat 收到的 messages 长度为 6（含 2 轮历史）"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        llm_response = _build_training_llm_response(verdict="wrong")

        async with AsyncClient(transport=ASGITransport(app=exercise_app), base_url="http://test") as ac:
            await ac.post("/api/exercise/start", json={"skill_ids": ["syntax"]})

            # 前 2 轮 chat：累积 recent_turns
            mock_llm_client.stream_chat = lambda messages, **kw: _stream_gen([llm_response])
            await ac.post("/api/exercise/chat", json={"answer": "作答0"})
            await asyncio.sleep(0.3)
            await ac.post("/api/exercise/chat", json={"answer": "作答1"})
            await asyncio.sleep(0.3)

            # 第 3 轮 chat：捕获 stream_chat 收到的 messages
            captured = []

            def _capture_stream(messages, **kw):
                captured.append(messages)
                return _stream_gen([llm_response])

            mock_llm_client.stream_chat = _capture_stream
            await ac.post("/api/exercise/chat", json={"answer": "作答2"})
            await asyncio.sleep(0.3)

        # 验证第 3 次 build_messages 产出 6 条：system + 2 对历史 + 当前 user
        assert len(captured) == 1
        messages = captured[0]
        assert len(messages) == 6
        assert messages[0]["role"] == "system"
        # 历史 user 消息含 [R{n}|...] 标记
        assert "[R0|" in messages[1]["content"]
        assert "[R1|" in messages[3]["content"]
        # 历史 assistant 消息剥离了 JSON
        assert "```json" not in messages[2]["content"]
        assert "```json" not in messages[4]["content"]
        # 当前 user prompt 在最后
        assert messages[5]["role"] == "user"
        assert "作答2" in messages[5]["content"]


# ============================================================
# POST /api/exercise/assess-topic（自由知识点评估出题）
# ============================================================

class TestExerciseAssessTopic:
    """自由知识点评估出题端点"""

    def test_assess_topic_success(self, client, mock_llm_client):
        """正常返回评估问卷"""
        mock_llm_client.chat.return_value = json.dumps({
            "topic_analysis": {
                "topic_name": "SQL窗口函数",
                "topic_type": "focused_topic",
                "complexity": "medium",
                "sub_topics": [{"name": "基础语法", "weight": 0.5, "description": ""}],
            },
            "questions": [
                {"question_id": "q1", "question": "ROW_NUMBER 的作用？",
                 "type": "choice", "options": ["A", "B", "C", "D"],
                 "correct_answer": 0, "assesses_skill": "基础语法", "score_weight": 10},
            ],
        }, ensure_ascii=False)
        resp = client.post("/api/exercise/assess-topic", json={"topic": "窗口函数"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["total_questions"] == 1
        assert data["topic_analysis"]["topic_name"] == "SQL窗口函数"
        assert data["questions"][0]["question_id"] == "q1"

    def test_assess_topic_empty_topic_returns_error(self, client):
        """空知识点返回错误"""
        resp = client.post("/api/exercise/assess-topic", json={"topic": ""})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is False
        assert "知识点" in data["error"]

    def test_assess_topic_llm_failure_returns_error(self, client, mock_llm_client):
        """LLM 返回空时返回错误"""
        mock_llm_client.chat.return_value = ""
        resp = client.post("/api/exercise/assess-topic", json={"topic": "测试"})
        data = resp.json()
        assert data["success"] is False

    def test_assess_topic_httpx_timeout_handled(self, client, mock_llm_client):
        """httpx 超时不应 500（generate_topic_assessment 内部捕获后返回空，API 返回失败）"""
        import httpx
        mock_llm_client.chat.side_effect = httpx.ReadTimeout("超时", request=None)
        resp = client.post("/api/exercise/assess-topic", json={"topic": "测试"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is False
        assert "评估" in data["error"]


# ============================================================
# POST /api/exercise/submit-topic-assessment（提交评估写画像）
# ============================================================

class TestExerciseSubmitTopicAssessment:
    """提交自由知识点评估端点"""

    def _make_topic_questions(self):
        """构造 2 道评估题"""
        return [
            {"question_id": "q1", "question": "ROW_NUMBER 作用？",
             "options": ["排名", "过滤", "聚合", "连接"],
             "correct_answer": 0, "assesses_skill": "基础语法", "score_weight": 10},
            {"question_id": "q2", "question": "PARTITION BY 作用？",
             "options": ["分组", "排序", "限制", "去重"],
             "correct_answer": 0, "assesses_skill": "分组函数", "score_weight": 10},
        ]

    def test_submit_success_writes_to_profile(self, client, exercise_app):
        """提交后应写入画像 topic_assessments"""
        questions = self._make_topic_questions()
        resp = client.post("/api/exercise/submit-topic-assessment", json={
            "topic": "窗口函数",
            "topic_analysis": {"topic_name": "SQL窗口函数", "topic_type": "focused_topic", "complexity": "medium"},
            "questions": questions,
            "answers": [0, 1],  # q1 对，q2 错
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        result = data["assessment_result"]
        assert result["total_questions"] == 2
        assert result["correct_count"] == 1
        # 画像应写入 topic_assessments
        profile = exercise_app.state.exercise_session.profile
        records = profile.learning_progress.get("topic_assessments", [])
        assert len(records) == 1
        assert records[0]["topic_name"] == "SQL窗口函数"
        assert records[0]["percentage"] == 50

    def test_submit_not_pollute_skills_core(self, client, exercise_app):
        """提交后不应污染 skills.core"""
        questions = self._make_topic_questions()
        client.post("/api/exercise/submit-topic-assessment", json={
            "topic": "窗口函数",
            "topic_analysis": {"topic_name": "SQL窗口函数"},
            "questions": questions,
            "answers": [0, 0],
        })
        profile = exercise_app.state.exercise_session.profile
        core = profile.learning_progress["skills"]["core"]
        # 全部仍为 0（未被评估覆盖）
        assert all(v == 0 for v in core.values())

    def test_submit_missing_questions_returns_error(self, client):
        """缺题目返回错误"""
        resp = client.post("/api/exercise/submit-topic-assessment", json={
            "topic": "测试", "topic_analysis": {}, "questions": [], "answers": [],
        })
        data = resp.json()
        assert data["success"] is False
        assert "缺少" in data["error"]
