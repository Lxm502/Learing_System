"""
训练状态恢复与生命周期管理 单元测试

覆盖：
- advance_round COMPLETE 自动清理 training_state（设计变更）
- clear_training_state 幂等性
- POST /api/exercise/abandon 端点清理状态
- GET /api/exercise/status 返回完整快照供前端恢复

详见：.trae/documents/自适应训练状态恢复与生命周期管理_实施计划.md
"""
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from src.exercise_session import ExerciseSession
from src.api.exercise import register_exercise_routes


# ── 公共工具（与 test_exercise_session.py 一致，独立定义避免跨文件依赖） ──

@pytest.fixture
def exercise_session(mock_llm_client, prompt_loader, domain_manager, learning_profile):
    """提供初始化为 python 领域的 ExerciseSession 实例"""
    return ExerciseSession(
        llm_client=mock_llm_client,
        prompt_loader=prompt_loader,
        domain_manager=domain_manager,
        learning_profile=learning_profile,
    )


def _make_exercise(exercise_id="ex_001", title="测试题", stem="测试题面",
                   skill_ids=("syntax",), difficulty=0.5,
                   reference_answer="参考答案", clues=("线索1", "线索2"),
                   known_conditions=("条件1",), common_misconceptions=("误区1",)):
    return {
        "exercise_id": exercise_id,
        "title": title,
        "stem": stem,
        "known_conditions": list(known_conditions),
        "skill_ids": list(skill_ids),
        "difficulty": difficulty,
        "reference_answer": reference_answer,
        "clues": list(clues),
        "common_misconceptions": list(common_misconceptions),
        "framework_template": "分解-选择-组装-验证",
        "created_at": "2026-07-31",
    }


def _write_exercise_file(domain_dir: Path, exercise: dict) -> Path:
    ex_dir = domain_dir / "exercises"
    ex_dir.mkdir(parents=True, exist_ok=True)
    f = ex_dir / f"{exercise['exercise_id']}.json"
    f.write_text(json.dumps(exercise, ensure_ascii=False), encoding="utf-8")
    return f


# ── ExerciseSession 层：COMPLETE 自动清理 ──

class TestCompleteAutoClears:
    """advance_round COMPLETE 分支自动清理 training_state"""

    def test_consolidate_pass_clears_training_state(self, exercise_session):
        """CONSOLIDATE 通过 → COMPLETE → training_state 被清理"""
        exercise_session._init_training_state(_make_exercise())
        # 进入 CONSOLIDATE
        exercise_session.advance_round({"verdict": "correct"})
        assert exercise_session.get_training_state()["phase"] == "CONSOLIDATE"
        # CONSOLIDATE 通过 → COMPLETE → 自动清理
        exercise_session.advance_round({"verdict": "correct"})
        assert exercise_session.get_training_state() == {}

    def test_consolidate_converged_pass_clears(self, exercise_session):
        """CONSOLIDATE 阶段 converged=True 也触发清理"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "correct"})  # → CONSOLIDATE
        exercise_session.advance_round({"verdict": "partial", "converged": True})
        assert exercise_session.get_training_state() == {}

    def test_scaffolding_keeps_state(self, exercise_session):
        """SCAFFOLDING 阶段不清理，training_state 保留"""
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "wrong"})
        assert ts["phase"] == "SCAFFOLDING"
        assert exercise_session.get_training_state() != {}

    def test_consolidate_fail_keeps_state(self, exercise_session):
        """CONSOLIDATE 未通过（wrong）不清理，保持 CONSOLIDATE"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "correct"})  # → CONSOLIDATE
        ts = exercise_session.advance_round({"verdict": "wrong"})  # 复盘未通过
        assert ts["phase"] == "CONSOLIDATE"
        assert exercise_session.get_training_state() != {}


# ── ExerciseSession 层：clear_training_state 幂等性 ──

class TestClearTrainingStateIdempotent:
    """clear_training_state 多次调用不报错"""

    def test_clear_when_no_state(self, exercise_session):
        """无 training_state 时调用不报错"""
        assert exercise_session.get_training_state() == {}
        exercise_session.clear_training_state()  # 不应抛异常
        exercise_session.clear_training_state()  # 再次调用也不报错
        assert exercise_session.get_training_state() == {}

    def test_clear_after_init(self, exercise_session):
        """有 training_state 时清理后变空"""
        exercise_session._init_training_state(_make_exercise())
        assert exercise_session.get_training_state() != {}
        exercise_session.clear_training_state()
        assert exercise_session.get_training_state() == {}


# ── API 层：/abandon 端点 ──

@pytest.fixture
def exercise_app(setup_domain, mock_llm_client, prompt_loader,
                 domain_manager, learning_profile, response_parser, skill_assessor):
    """构建注册了 exercise 路由的 FastAPI app（与 test_exercise_api.py 一致）"""
    mock_llm_client.api_key = "test-key"
    exercise_session = ExerciseSession(
        llm_client=mock_llm_client,
        prompt_loader=prompt_loader,
        domain_manager=domain_manager,
        learning_profile=learning_profile,
    )
    from fastapi import FastAPI
    app = FastAPI()
    register_exercise_routes(
        app, exercise_session, mock_llm_client, learning_profile, response_parser,
        assessor=skill_assessor,
    )
    app.state.exercise_session = exercise_session
    return app


@pytest.fixture
def client(exercise_app):
    return TestClient(exercise_app)


class TestAbandonEndpoint:
    """POST /api/exercise/abandon 清理 training_state"""

    def test_abandon_clears_state(self, client, exercise_app):
        """有训练状态时调 /abandon → 后端清理"""
        session = exercise_app.state.exercise_session
        session._init_training_state(_make_exercise())
        assert session.get_training_state() != {}

        resp = client.post("/api/exercise/abandon")
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert session.get_training_state() == {}

    def test_abandon_when_no_state(self, client, exercise_app):
        """无训练状态时调 /abandon → 仍返回 success（幂等）"""
        session = exercise_app.state.exercise_session
        assert session.get_training_state() == {}

        resp = client.post("/api/exercise/abandon")
        assert resp.status_code == 200
        assert resp.json()["success"] is True

    def test_status_after_abandon_empty(self, client, exercise_app):
        """abandon 后 /status 返回空字典"""
        session = exercise_app.state.exercise_session
        session._init_training_state(_make_exercise())

        client.post("/api/exercise/abandon")
        resp = client.get("/api/exercise/status")
        assert resp.status_code == 200
        assert resp.json() == {}


# ── API 层：/status 返回完整恢复快照 ──

class TestStatusReturnsResumeSnapshot:
    """GET /api/exercise/status 返回前端恢复所需的完整字段"""

    def test_status_returns_full_snapshot(self, client, exercise_app):
        """有训练状态时 /status 返回 phase/round/snapshot/recent_turns"""
        session = exercise_app.state.exercise_session
        session._init_training_state(_make_exercise())
        # 制造 1 轮引导历史
        session.advance_round(
            {"verdict": "wrong"},
            user_answer="我的作答",
            assistant_reply="引导正文\n```json\n{}\n```",
        )

        resp = client.get("/api/exercise/status")
        data = resp.json()
        # 恢复所需的核心字段
        assert data["phase"] == "SCAFFOLDING"
        assert data["round"] == 1
        assert "current_exercise_snapshot" in data
        assert "recent_turns" in data
        assert len(data["recent_turns"]) == 1
        # 快照含题面但不含 reference_answer
        snap = data["current_exercise_snapshot"]
        assert "stem" in snap
        assert "reference_answer" not in snap

    def test_status_empty_when_no_state(self, client, exercise_app):
        """无训练状态时 /status 返回空字典"""
        resp = client.get("/api/exercise/status")
        assert resp.status_code == 200
        assert resp.json() == {}
