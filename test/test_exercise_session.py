"""
ExerciseSession 单元测试

覆盖 Phase 1 各步骤的渐进式实现：
  - Step 1: 底层工具方法（指纹/历史/题库加载/知识摘要）
  - Step 2: 训练状态机
  - Step 3: 题库双轨选题
  - Step 4: Prompt 组装
  - Step 5: start/next 流程
"""
import json
import pytest
from pathlib import Path

from src.exercise_session import ExerciseSession, MAX_LADDER_ROUND


# ── 公共 fixture ────────────────────────────────────────────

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
    """构造一道合规题目字典"""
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


def _write_exercise_file(domain_dir: Path, exercise: dict) -> Path:
    """在领域 exercises/ 目录下写入一道题库文件"""
    ex_dir = domain_dir / "exercises"
    ex_dir.mkdir(parents=True, exist_ok=True)
    f = ex_dir / f"{exercise['exercise_id']}.json"
    f.write_text(json.dumps(exercise, ensure_ascii=False), encoding="utf-8")
    return f


# ============================================================
# Step 1：底层工具方法
# ============================================================

class TestFingerprint:
    """题目指纹算法"""

    def test_same_stem_same_fingerprint(self, exercise_session):
        fp1 = exercise_session._fingerprint("每个用户消费最高的三笔订单")
        fp2 = exercise_session._fingerprint("每个用户消费最高的三笔订单")
        assert fp1 == fp2

    def test_punctuation_and_case_insensitive(self, exercise_session):
        """标点与大小写差异不应改变指纹"""
        fp1 = exercise_session._fingerprint("Hello, World!")
        fp2 = exercise_session._fingerprint("hello world")
        assert fp1 == fp2

    def test_different_stem_different_fingerprint(self, exercise_session):
        fp1 = exercise_session._fingerprint("窗口函数实现每组 Top N")
        fp2 = exercise_session._fingerprint("用子查询查找重复记录")
        assert fp1 != fp2

    def test_empty_stem_returns_zero_padding(self, exercise_session):
        fp = exercise_session._fingerprint("")
        assert fp == "0" * 16
        assert len(fp) == 16

    def test_fingerprint_length_always_16(self, exercise_session):
        fp = exercise_session._fingerprint("任意题目文本 abc 123")
        assert len(fp) == 16

    def test_word_order_insensitive(self, exercise_session):
        """词序不影响指纹（内部排序）"""
        fp1 = exercise_session._fingerprint("订单 消费 用户")
        fp2 = exercise_session._fingerprint("用户 消费 订单")
        assert fp1 == fp2


class TestExerciseHistoryPersistence:
    """跨会话去重历史持久化"""

    def test_load_empty_when_file_missing(self, exercise_session):
        history = exercise_session._load_exercise_history()
        assert history == {"generated_log": [], "done_exercises_all": []}

    def test_load_empty_when_file_corrupted(self, exercise_session):
        exercise_session.history_file.parent.mkdir(parents=True, exist_ok=True)
        exercise_session.history_file.write_text("not a json {{{", encoding="utf-8")
        history = exercise_session._load_exercise_history()
        assert history == {"generated_log": [], "done_exercises_all": []}

    def test_save_and_load_roundtrip(self, exercise_session):
        history = {
            "generated_log": [{"exercise_id": "gen_001", "fingerprint": "abc"}],
            "done_exercises_all": ["ex_001", "gen_001"],
        }
        exercise_session._save_exercise_history(history)
        loaded = exercise_session._load_exercise_history()
        assert loaded == history

    def test_load_fills_missing_keys(self, exercise_session):
        """历史文件缺少字段时自动补全"""
        exercise_session.history_file.parent.mkdir(parents=True, exist_ok=True)
        exercise_session.history_file.write_text(
            json.dumps({"generated_log": []}), encoding="utf-8"
        )
        loaded = exercise_session._load_exercise_history()
        assert loaded["generated_log"] == []
        assert loaded["done_exercises_all"] == []


class TestLogGenerated:
    """LLM 生成题入历史日志"""

    def test_append_to_generated_log(self, exercise_session):
        ex = {
            "exercise_id": "gen_20260731143000",
            "title": "窗口函数 Top N",
            "skill_ids": ["syntax"],
            "stem": "每组用户消费最高3笔订单",
        }
        exercise_session._log_generated(ex, "fp_abc123")

        history = exercise_session._load_exercise_history()
        assert len(history["generated_log"]) == 1
        entry = history["generated_log"][0]
        assert entry["exercise_id"] == "gen_20260731143000"
        assert entry["fingerprint"] == "fp_abc123"
        assert entry["stem_digest"] == "每组用户消费最高3笔订单"
        assert "created_at" in entry

    def test_sync_done_exercises_all(self, exercise_session):
        ex = {"exercise_id": "gen_001", "title": "t", "skill_ids": [], "stem": "s"}
        exercise_session._log_generated(ex, "fp1")
        exercise_session._log_generated(ex, "fp1")  # 重复 id 不应重复入集合
        history = exercise_session._load_exercise_history()
        assert history["done_exercises_all"] == ["gen_001"]

    def test_stem_digest_truncated_to_80(self, exercise_session):
        long_stem = "x" * 200
        ex = {"exercise_id": "gen_002", "title": "t", "skill_ids": [], "stem": long_stem}
        exercise_session._log_generated(ex, "fp2")
        history = exercise_session._load_exercise_history()
        assert len(history["generated_log"][0]["stem_digest"]) == 80


class TestIsDuplicate:
    """硬去重检查"""

    def test_empty_history_not_duplicate(self, exercise_session):
        assert exercise_session._is_duplicate("any_fp") is False

    def test_existing_fingerprint_is_duplicate(self, exercise_session):
        ex = {"exercise_id": "gen_001", "title": "t", "skill_ids": [], "stem": "s"}
        exercise_session._log_generated(ex, "fp_existing")
        assert exercise_session._is_duplicate("fp_existing") is True

    def test_different_fingerprint_not_duplicate(self, exercise_session):
        ex = {"exercise_id": "gen_001", "title": "t", "skill_ids": [], "stem": "s"}
        exercise_session._log_generated(ex, "fp_existing")
        assert exercise_session._is_duplicate("fp_other") is False


class TestRecentGeneratedDigest:
    """软去重历史摘要"""

    def test_empty_history_placeholder(self, exercise_session):
        digest = exercise_session._get_recent_generated_digest()
        assert "暂无历史题目" in digest

    def test_includes_recent_titles(self, exercise_session):
        for i in range(3):
            exercise_session._log_generated(
                {"exercise_id": f"gen_{i}", "title": f"题目{i}", "skill_ids": ["syntax"], "stem": "s"},
                f"fp_{i}",
            )
        digest = exercise_session._get_recent_generated_digest()
        assert "题目0" in digest
        assert "题目2" in digest
        assert "避免重复" in digest

    def test_respects_limit(self, exercise_session):
        for i in range(15):
            exercise_session._log_generated(
                {"exercise_id": f"gen_{i}", "title": f"题目{i}", "skill_ids": [], "stem": "s"},
                f"fp_{i}",
            )
        digest = exercise_session._get_recent_generated_digest(limit=5)
        # 仅最近 5 条进入摘要，旧的不在
        assert "题目14" in digest
        assert "题目10" in digest
        assert "题目0" not in digest


class TestLoadExercisesForSkills:
    """人工题库加载"""

    def test_dir_not_exists_returns_empty(self, exercise_session):
        assert exercise_session._load_exercises_for_skills(["syntax"]) == []

    def test_no_skill_match_returns_empty(self, exercise_session, setup_domain):
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(skill_ids=("syntax",)))
        result = exercise_session._load_exercises_for_skills(["oop"])
        assert result == []

    def test_skill_match_returns_exercise(self, exercise_session, setup_domain):
        ex = _make_exercise(skill_ids=("syntax", "oop"))
        _write_exercise_file(setup_domain["domain_dir"], ex)
        result = exercise_session._load_exercises_for_skills(["syntax"])
        assert len(result) == 1
        assert result[0]["exercise_id"] == "ex_001"

    def test_empty_skill_ids_returns_all(self, exercise_session, setup_domain):
        """skill_ids 为空时不做技能过滤"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", skill_ids=("syntax",)
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_002", skill_ids=("oop",)
        ))
        result = exercise_session._load_exercises_for_skills([])
        assert len(result) == 2

    def test_corrupted_file_skipped(self, exercise_session, setup_domain):
        """损坏的题目文件应被跳过而非抛出"""
        ex_dir = setup_domain["domain_dir"] / "exercises"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "bad.json").write_text("not json", encoding="utf-8")
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise())
        result = exercise_session._load_exercises_for_skills(["syntax"])
        assert len(result) == 1  # 坏文件被跳过，好文件正常加载

    def test_sorted_by_filename(self, exercise_session, setup_domain):
        """结果按文件名排序，便于可复现"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_002", stem="第二题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", stem="第一题"
        ))
        result = exercise_session._load_exercises_for_skills(["syntax"])
        assert result[0]["exercise_id"] == "ex_001"
        assert result[1]["exercise_id"] == "ex_002"


class TestBuildKnowledgeSummary:
    """知识体系摘要"""

    def test_includes_core_skills(self, exercise_session, sample_skills_config):
        summary = exercise_session._build_knowledge_summary(sample_skills_config)
        assert "核心技能" in summary
        assert "语法基础" in summary
        assert "面向对象" in summary

    def test_includes_sub_skill_groups(self, exercise_session, sample_skills_config):
        summary = exercise_session._build_knowledge_summary(sample_skills_config)
        assert "基础语法" in summary
        assert "变量" in summary

    def test_empty_config_placeholder(self, exercise_session):
        summary = exercise_session._build_knowledge_summary({})
        assert "未配置知识体系" in summary


# ============================================================
# Step 2：训练状态机
# ============================================================

class TestInitTrainingState:
    """状态机初始化"""

    def test_init_sets_presenting_phase(self, exercise_session):
        ex = _make_exercise(exercise_id="ex_100")
        ts = exercise_session._init_training_state(ex)
        assert ts["phase"] == "PRESENTING"
        assert ts["round"] == 0
        assert ts["history_digest"] == []
        assert ts["recent_turns"] == []
        assert ts["current_exercise_id"] == "ex_100"

    def test_init_snapshots_full_exercise_including_reference_answer(self, exercise_session):
        """snapshot 必须保留 reference_answer，防止 LLM 生成题状态丢失"""
        ex = _make_exercise(reference_answer="SECRET_ANSWER")
        ts = exercise_session._init_training_state(ex)
        assert ts["current_exercise_snapshot"]["reference_answer"] == "SECRET_ANSWER"

    def test_init_persists_to_learning_profile(self, exercise_session):
        ex = _make_exercise()
        exercise_session._init_training_state(ex)
        assert "training_state" in exercise_session.profile.learning_progress


class TestGetTrainingState:
    """状态读取与答案隔离"""

    def test_empty_when_no_training(self, exercise_session):
        assert exercise_session.get_training_state() == {}

    def test_get_returns_full_snapshot(self, exercise_session):
        ex = _make_exercise(reference_answer="SECRET")
        exercise_session._init_training_state(ex)
        ts = exercise_session.get_training_state()
        assert ts["current_exercise_snapshot"]["reference_answer"] == "SECRET"

    def test_public_state_strips_reference_answer(self, exercise_session):
        """对外的状态快照必须剔除 reference_answer（答案隔离铁律）"""
        ex = _make_exercise(reference_answer="SECRET")
        exercise_session._init_training_state(ex)
        public = exercise_session.get_public_training_state()
        assert "reference_answer" not in public["current_exercise_snapshot"]
        # 内部状态仍保留
        assert exercise_session.get_training_state()["current_exercise_snapshot"]["reference_answer"] == "SECRET"

    def test_public_state_empty_when_no_training(self, exercise_session):
        assert exercise_session.get_public_training_state() == {}

    # ── multi-turn 上下文：public 状态清洗 recent_turns ──

    def test_public_state_keeps_recent_turns(self, exercise_session):
        """public 状态保留 recent_turns（供前端渲染历史引导回顾）"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="答", assistant_reply="教学\n```json\n{}\n```"
        )
        public = exercise_session.get_public_training_state()
        assert "recent_turns" in public
        assert len(public["recent_turns"]) == 1

    def test_public_state_recent_turns_strips_json(self, exercise_session):
        """public 的 recent_turns 里 assistant_reply 不含 ```json 代码块"""
        exercise_session._init_training_state(_make_exercise())
        reply_with_json = "教学正文\n```json\n{\"scores\": {\"syntax\": 30}}\n```"
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="答", assistant_reply=reply_with_json
        )
        public = exercise_session.get_public_training_state()
        public_reply = public["recent_turns"][0]["assistant_reply"]
        assert "```json" not in public_reply
        assert "scores" not in public_reply
        assert "教学正文" in public_reply
        # 内部状态仍保留完整 JSON
        internal_reply = exercise_session.get_training_state()["recent_turns"][0]["assistant_reply"]
        assert "```json" in internal_reply

    def test_public_state_recent_turns_no_reference_answer(self, exercise_session):
        """防御性断言：recent_turns 不含 reference_answer"""
        exercise_session._init_training_state(
            _make_exercise(reference_answer="SECRET_ANSWER")
        )
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="答", assistant_reply="教学"
        )
        public = exercise_session.get_public_training_state()
        for entry in public["recent_turns"]:
            assert "reference_answer" not in entry
        assert "reference_answer" not in public["current_exercise_snapshot"]


class TestAdvanceRound:
    """状态机推进逻辑"""

    def test_wrong_answer_advances_to_scaffolding_r1(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "wrong"})
        assert ts["phase"] == "SCAFFOLDING"
        assert ts["round"] == 1

    def test_partial_answer_advances_to_scaffolding(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "partial"})
        assert ts["phase"] == "SCAFFOLDING"
        assert ts["round"] == 1

    def test_correct_answer_converges_to_consolidate(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "correct"})
        assert ts["phase"] == "CONSOLIDATE"
        assert ts["round"] == 0  # 不递增

    def test_converged_flag_converges_to_consolidate(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "partial", "converged": True})
        assert ts["phase"] == "CONSOLIDATE"

    def test_five_rounds_force_converge_to_consolidate(self, exercise_session):
        """连续 5 轮未收敛 → 强制进入复盘（R5 兜底）"""
        exercise_session._init_training_state(_make_exercise())
        # 模拟 5 轮 wrong
        for expected_round in range(1, MAX_LADDER_ROUND + 1):
            ts = exercise_session.advance_round({"verdict": "wrong"})
            if expected_round < MAX_LADDER_ROUND:
                assert ts["phase"] == "SCAFFOLDING"
                assert ts["round"] == expected_round
        # 第 5 轮后（round 达到 5）下一次推进应收敛
        ts = exercise_session.advance_round({"verdict": "wrong"})
        assert ts["phase"] == "CONSOLIDATE"

    def test_history_digest_appended_each_round(self, exercise_session):
        """recent_turns 滑窗：推进 2 轮入 recent_turns，第 3 轮溢出最旧到 history_digest"""
        exercise_session._init_training_state(_make_exercise())
        # 推进 2 轮：均入 recent_turns，history_digest 为空
        exercise_session.advance_round({"verdict": "wrong", "missing_clues": ["clue_0"]})
        exercise_session.advance_round({"verdict": "partial", "missing_clues": ["clue_1"]})
        ts = exercise_session.get_training_state()
        assert len(ts["recent_turns"]) == 2
        assert len(ts["history_digest"]) == 0
        assert ts["recent_turns"][0]["round"] == 0
        assert ts["recent_turns"][0]["verdict"] == "wrong"
        assert ts["recent_turns"][1]["round"] == 1
        assert ts["recent_turns"][1]["missing_clues"] == ["clue_1"]
        # 推进第 3 轮：R0 溢出到 history_digest（仅轻量字段），recent_turns 保持 2 条
        exercise_session.advance_round({"verdict": "wrong", "missing_clues": ["clue_2"]})
        ts = exercise_session.get_training_state()
        assert len(ts["recent_turns"]) == 2
        assert len(ts["history_digest"]) == 1
        assert ts["history_digest"][0]["round"] == 0
        assert ts["history_digest"][0]["verdict"] == "wrong"
        assert ts["history_digest"][0]["missing_clues"] == ["clue_0"]
        # 溢出条目不含 user_answer/assistant_reply（轻量摘要）
        assert "user_answer" not in ts["history_digest"][0]
        assert "assistant_reply" not in ts["history_digest"][0]

    def test_advance_without_state_returns_empty(self, exercise_session):
        """无训练状态时 advance_round 安全返回空，不抛异常"""
        result = exercise_session.advance_round({"verdict": "wrong"})
        assert result == {}

    def test_consolidate_pass_completes_and_marks_done(self, exercise_session):
        """CONSOLIDATE 阶段复盘通过 → COMPLETE，题目标记已完成"""
        exercise_session._init_training_state(_make_exercise(exercise_id="ex_777"))
        # 进入复盘
        exercise_session.advance_round({"verdict": "correct"})
        assert exercise_session.get_training_state()["phase"] == "CONSOLIDATE"
        # 复盘通过
        ts = exercise_session.advance_round({"verdict": "correct"})
        assert ts["phase"] == "COMPLETE"
        assert "ex_777" in ts["done_exercises"]
        # 跨会话历史也同步
        history = exercise_session._load_exercise_history()
        assert "ex_777" in history["done_exercises_all"]

    def test_consolidate_fail_stays_consolidate(self, exercise_session):
        """复盘未通过保持 CONSOLIDATE，不递增 round"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "correct"})
        ts = exercise_session.advance_round({"verdict": "wrong"})
        assert ts["phase"] == "CONSOLIDATE"
        # round 保持进入复盘时的值（0）
        assert ts["round"] == 0

    # ── multi-turn 上下文：recent_turns 滑窗 ──

    def test_advance_round_appends_to_recent_turns(self, exercise_session):
        """推进 1 轮后 recent_turns 含全字段 entry"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round(
            {"verdict": "wrong", "missing_clues": ["c1"], "missing_concepts": ["窗口函数"]},
            user_answer="SELECT * FROM t",
            assistant_reply="教学正文\n```json\n{}\n```",
        )
        ts = exercise_session.get_training_state()
        assert len(ts["recent_turns"]) == 1
        entry = ts["recent_turns"][0]
        assert entry["round"] == 0
        assert entry["phase"] == "PRESENTING"
        assert entry["verdict"] == "wrong"
        assert entry["user_answer"] == "SELECT * FROM t"
        assert entry["assistant_reply"] == "教学正文\n```json\n{}\n```"
        assert entry["missing_clues"] == ["c1"]
        assert entry["missing_concepts"] == ["窗口函数"]

    def test_recent_turns_sliding_window_overflow(self, exercise_session):
        """推进 3 轮：R0 溢出到 history_digest（轻量字段），recent_turns 保持 2 条"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答0", assistant_reply="回0")
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答1", assistant_reply="回1")
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答2", assistant_reply="回2")
        ts = exercise_session.get_training_state()
        assert len(ts["recent_turns"]) == 2
        assert ts["recent_turns"][0]["user_answer"] == "答1"
        assert ts["recent_turns"][1]["user_answer"] == "答2"
        assert len(ts["history_digest"]) == 1
        # 溢出条目仅含轻量字段
        overflow = ts["history_digest"][0]
        assert overflow["round"] == 0
        assert "user_answer" not in overflow
        assert "assistant_reply" not in overflow

    def test_recent_turns_entry_includes_phase(self, exercise_session):
        """entry 含 phase 字段，区分 SCAFFOLDING/CONSOLIDATE"""
        exercise_session._init_training_state(_make_exercise())
        # R0 推进 → SCAFFOLDING
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="a", assistant_reply="r")
        assert exercise_session.get_training_state()["recent_turns"][0]["phase"] == "PRESENTING"

    def test_consolidate_multiple_failures_separate_entries(self, exercise_session):
        """CONSOLIDATE 多次未通过：recent_turns 累积同 round 不同 phase 的条目"""
        exercise_session._init_training_state(_make_exercise())
        # 进入 CONSOLIDATE（correct 收敛）
        exercise_session.advance_round({"verdict": "correct"}, user_answer="a0", assistant_reply="r0")
        assert exercise_session.get_training_state()["phase"] == "CONSOLIDATE"
        # 复盘连续 2 次失败
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="a1", assistant_reply="r1")
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="a2", assistant_reply="r2")
        ts = exercise_session.get_training_state()
        # recent_turns 含 2 条（滑窗），均为 CONSOLIDATE 阶段，round 不递增
        assert len(ts["recent_turns"]) == 2
        for entry in ts["recent_turns"]:
            assert entry["phase"] == "CONSOLIDATE"
            assert entry["round"] == 0

    def test_advance_round_backward_compatible_no_user_answer(self, exercise_session):
        """不传 user_answer/assistant_reply 时仍工作（兼容旧调用）"""
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.advance_round({"verdict": "wrong"})
        assert ts["phase"] == "SCAFFOLDING"
        entry = ts["recent_turns"][0]
        assert entry["user_answer"] == ""
        assert entry["assistant_reply"] == ""


class TestClearTrainingState:
    """退出训练时清理状态"""

    def test_clear_removes_training_state(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        assert exercise_session.get_training_state() != {}
        exercise_session.clear_training_state()
        assert exercise_session.get_training_state() == {}

    def test_clear_when_no_state_is_noop(self, exercise_session):
        exercise_session.clear_training_state()  # 不应抛异常
        assert exercise_session.get_training_state() == {}


class TestIsAssessmentRecommended:
    """入门评估建议（§1.3）"""

    def test_all_zero_scores_recommends_assessment(self, exercise_session):
        """画像技能分全 0 时建议评估"""
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 0, "oop": 0, "stdlib": 0
        }
        assert exercise_session.is_assessment_recommended() is True

    def test_any_nonzero_score_no_recommendation(self, exercise_session):
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 50, "oop": 0, "stdlib": 0
        }
        assert exercise_session.is_assessment_recommended() is False

    def test_empty_core_recommends_assessment(self, exercise_session):
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {}
        assert exercise_session.is_assessment_recommended() is True


# ============================================================
# Step 3：题库双轨选题
# ============================================================

class TestValidateGeneratedExercise:
    """LLM 出题格式校验"""

    def test_valid_exercise_passes(self, exercise_session):
        assert exercise_session._validate_generated_exercise(_make_exercise()) is True

    def test_non_dict_fails(self, exercise_session):
        assert exercise_session._validate_generated_exercise("not a dict") is False
        assert exercise_session._validate_generated_exercise(None) is False

    def test_missing_required_string_field_fails(self, exercise_session):
        ex = _make_exercise()
        ex.pop("reference_answer")
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_empty_string_field_fails(self, exercise_session):
        ex = _make_exercise(title="   ")
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_empty_skill_ids_fails(self, exercise_session):
        ex = _make_exercise()
        ex["skill_ids"] = []
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_empty_clues_fails(self, exercise_session):
        ex = _make_exercise()
        ex["clues"] = []
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_known_conditions_must_be_list(self, exercise_session):
        ex = _make_exercise()
        ex["known_conditions"] = "not a list"
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_difficulty_out_of_range_fails(self, exercise_session):
        ex = _make_exercise()
        ex["difficulty"] = 1.5
        assert exercise_session._validate_generated_exercise(ex) is False

    def test_difficulty_boundary_zero_and_one_pass(self, exercise_session):
        for d in (0.0, 1.0):
            ex = _make_exercise()
            ex["difficulty"] = d
            assert exercise_session._validate_generated_exercise(ex) is True


class TestGenerateExercise:
    """LLM 即时出题（mock LLM）"""

    @pytest.mark.asyncio
    async def test_generate_success(self, exercise_session, mock_llm_client):
        """LLM 返回合规 JSON → 成功生成题"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(stem="LLM 生成的题面"), ensure_ascii=False)
        ex = await exercise_session.generate_exercise(["syntax"])
        assert ex["generated"] is True
        assert ex["exercise_id"].startswith("gen_")
        assert ex["stem"] == "LLM 生成的题面"
        # 应入历史日志
        history = exercise_session._load_exercise_history()
        assert len(history["generated_log"]) == 1

    @pytest.mark.asyncio
    async def test_generate_invalid_format_raises(self, exercise_session, mock_llm_client):
        """LLM 始终返回无效 JSON → 重试上限后抛 ValueError"""
        mock_llm_client.chat.return_value = "not a json at all"
        with pytest.raises(ValueError, match="LLM 出题失败"):
            await exercise_session.generate_exercise(["syntax"])

    @pytest.mark.asyncio
    async def test_generate_retries_on_invalid_then_succeeds(self, exercise_session, mock_llm_client):
        """第一次格式无效，第二次合规 → 重试后成功"""
        mock_llm_client.chat.side_effect = [
            "invalid",
            json.dumps(_make_exercise(stem="第二次成功"), ensure_ascii=False),
        ]
        ex = await exercise_session.generate_exercise(["syntax"])
        assert ex["stem"] == "第二次成功"
        assert mock_llm_client.chat.await_count == 2

    @pytest.mark.asyncio
    async def test_generate_retries_on_duplicate_fingerprint(self, exercise_session, mock_llm_client):
        """指纹重复时提温重试，换不同题面后成功"""
        # 预置一条历史指纹
        exercise_session._log_generated(
            {"exercise_id": "gen_old", "title": "t", "skill_ids": [], "stem": "重复题面 abc"},
            exercise_session._fingerprint("重复题面 abc"),
        )
        # 第一次返回重复题（指纹命中），第二次返回不同题
        mock_llm_client.chat.side_effect = [
            json.dumps(_make_exercise(stem="重复题面 abc"), ensure_ascii=False),
            json.dumps(_make_exercise(stem="全新的不同题面 xyz"), ensure_ascii=False),
        ]
        ex = await exercise_session.generate_exercise(["syntax"])
        assert ex["stem"] == "全新的不同题面 xyz"
        assert mock_llm_client.chat.await_count == 2

    @pytest.mark.asyncio
    async def test_generate_all_retries_duplicate_raises(self, exercise_session, mock_llm_client):
        """3 次全部指纹重复 → 抛 ValueError"""
        dup_stem = "重复题面"
        exercise_session._log_generated(
            {"exercise_id": "gen_old", "title": "t", "skill_ids": [], "stem": dup_stem},
            exercise_session._fingerprint(dup_stem),
        )
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(stem=dup_stem), ensure_ascii=False
        )
        with pytest.raises(ValueError, match="指纹重复"):
            await exercise_session.generate_exercise(["syntax"])
        assert mock_llm_client.chat.await_count == 3  # 重试上限

    @pytest.mark.asyncio
    async def test_generate_llm_call_failure_retries(self, exercise_session, mock_llm_client):
        """LLM 调用异常时重试，最终成功"""
        mock_llm_client.chat.side_effect = [
            RuntimeError("network error"),
            json.dumps(_make_exercise(stem="恢复成功"), ensure_ascii=False),
        ]
        ex = await exercise_session.generate_exercise(["syntax"])
        assert ex["stem"] == "恢复成功"

    @pytest.mark.asyncio
    async def test_generate_httpx_readtimeout_retries(self, exercise_session, mock_llm_client):
        """httpx.ReadTimeout 必须被捕获并重试（回归测试：修复前会逃逸成 500）

        httpx.ReadTimeout 不继承 Python 内置 TimeoutError，必须显式捕获 httpx.HTTPError。
        """
        import httpx
        mock_llm_client.chat.side_effect = [
            httpx.ReadTimeout("读取超时", request=None),
            json.dumps(_make_exercise(stem="超时后恢复"), ensure_ascii=False),
        ]
        ex = await exercise_session.generate_exercise(["syntax"])
        assert ex["stem"] == "超时后恢复"
        assert mock_llm_client.chat.await_count == 2

    @pytest.mark.asyncio
    async def test_generate_httpx_timeout_all_retries_raises_valueerror(self, exercise_session, mock_llm_client):
        """httpx 超时重试上限后抛 ValueError（而非逃逸 httpx.ReadTimeout）"""
        import httpx
        mock_llm_client.chat.side_effect = httpx.ReadTimeout("持续超时", request=None)
        with pytest.raises(ValueError, match="LLM 出题失败"):
            await exercise_session.generate_exercise(["syntax"])
        assert mock_llm_client.chat.await_count == 3

    @pytest.mark.asyncio
    async def test_generate_uses_higher_temperature_on_retry(self, exercise_session, mock_llm_client):
        """重试时温度提升到 0.9"""
        mock_llm_client.chat.side_effect = [
            "invalid",
            "invalid",
            json.dumps(_make_exercise(stem="第三次成功"), ensure_ascii=False),
        ]
        await exercise_session.generate_exercise(["syntax"])
        temperatures = [call.kwargs.get("temperature") for call in mock_llm_client.chat.call_args_list]
        assert temperatures[0] == 0.7
        assert temperatures[1] == 0.9
        assert temperatures[2] == 0.9

    @pytest.mark.asyncio
    async def test_generate_uses_concept_template_when_conceptual_focus(
        self, exercise_session, mock_llm_client
    ):
        """概念性焦点（含"定义/区别"等关键词）应加载 exercise_generation_concept 模板"""
        from unittest.mock import MagicMock
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(stem="概念辨析题面"), ensure_ascii=False
        )
        # spy loader.load，wraps 保留真实加载行为
        original_load = exercise_session.loader.load
        spy = MagicMock(wraps=original_load)
        exercise_session.loader.load = spy

        try:
            await exercise_session.generate_exercise(
                ["syntax"], topic_focus="有监督学习与无监督学习的定义、区别"
            )
        finally:
            exercise_session.loader.load = original_load

        # 断言加载的是概念辨析模板
        template_name = spy.call_args[0][0]
        assert template_name == "exercise_generation_concept"

    @pytest.mark.asyncio
    async def test_generate_uses_default_template_when_non_conceptual_focus(
        self, exercise_session, mock_llm_client
    ):
        """非概念性焦点应加载默认应用题模板 exercise_generation"""
        from unittest.mock import MagicMock
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(stem="应用题面"), ensure_ascii=False
        )
        original_load = exercise_session.loader.load
        spy = MagicMock(wraps=original_load)
        exercise_session.loader.load = spy

        try:
            await exercise_session.generate_exercise(
                ["syntax"], topic_focus="特征工程实践与调参"
            )
        finally:
            exercise_session.loader.load = original_load

        template_name = spy.call_args[0][0]
        assert template_name == "exercise_generation"


class TestIsConceptualFocus:
    """概念性焦点检测（决定走概念辨析题模板还是应用题模板）"""

    @pytest.mark.parametrize("topic_focus", [
        "有监督学习与无监督学习的定义、区别及典型应用场景",
        "什么是过拟合",
        "KMeans 与 DBSCAN 的核心原理辨析",
        "请讲解 PCA 的本质含义",
        "监督学习与无监督学习有何不同",
        "将无监督学习理解为发现数据内在结构",
    ])
    def test_conceptual_keywords_detected(self, topic_focus):
        assert ExerciseSession._is_conceptual_focus(topic_focus) is True

    @pytest.mark.parametrize("topic_focus", [
        "特征工程实践",
        "KMeans 调参实战",
        "会员营销与流失预测建模",
        "用随机森林做欺诈检测",
    ])
    def test_non_conceptual_focus_returns_false(self, topic_focus):
        assert ExerciseSession._is_conceptual_focus(topic_focus) is False

    @pytest.mark.parametrize("topic_focus", [None, "", "   "])
    def test_empty_or_none_returns_false(self, topic_focus):
        assert ExerciseSession._is_conceptual_focus(topic_focus) is False


class TestPickExercise:
    """双轨选题：题库优先 → LLM 兜底"""

    @pytest.mark.asyncio
    async def test_picks_from_exercise_bank_first(self, exercise_session, setup_domain, mock_llm_client):
        """题库有匹配题时优先用题库题，不调 LLM"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_bank_001", stem="题库题面"
        ))
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(stem="LLM 题"), ensure_ascii=False)

        ex = await exercise_session.pick_exercise(["syntax"])
        assert ex["exercise_id"] == "ex_bank_001"
        assert ex["stem"] == "题库题面"
        mock_llm_client.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_falls_back_to_llm_when_bank_empty(self, exercise_session, mock_llm_client):
        """题库空时调用 LLM 兜底"""
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(stem="LLM 兜底题"), ensure_ascii=False
        )
        ex = await exercise_session.pick_exercise(["syntax"])
        assert ex["stem"] == "LLM 兜底题"
        assert ex["generated"] is True
        mock_llm_client.chat.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_falls_back_to_llm_when_no_skill_match(self, exercise_session, setup_domain, mock_llm_client):
        """题库有题但技能不匹配时走 LLM"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", skill_ids=("oop",)
        ))
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(stem="LLM 题"), ensure_ascii=False
        )
        ex = await exercise_session.pick_exercise(["syntax"])  # 仅匹配 syntax，题库题只有 oop
        assert ex["stem"] == "LLM 题"

    @pytest.mark.asyncio
    async def test_excludes_done_exercises(self, exercise_session, setup_domain, mock_llm_client):
        """L1 去重：已做过的题库题被排除"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_done", stem="做过的题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_new", stem="新题"
        ))
        # 标记 ex_done 为跨会话已完成
        exercise_session._log_generated(
            {"exercise_id": "ex_done", "title": "t", "skill_ids": [], "stem": "s"},
            "fp_done",
        )
        ex = await exercise_session.pick_exercise(["syntax"])
        assert ex["exercise_id"] == "ex_new"
        mock_llm_client.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_excludes_session_done_exercises(self, exercise_session, setup_domain, mock_llm_client):
        """会话内 done_exercises 也参与排除"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_session_done", stem="本会话做过的题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_avail", stem="可用题"
        ))
        # 初始化一个训练状态并把 ex_session_done 加入 done
        exercise_session._init_training_state(_make_exercise(exercise_id="ex_session_done"))
        exercise_session.get_training_state()["done_exercises"].append("ex_session_done")
        exercise_session.profile._save_learning_progress()

        ex = await exercise_session.pick_exercise(["syntax"])
        assert ex["exercise_id"] == "ex_avail"

    @pytest.mark.asyncio
    async def test_skill_ids_none_uses_weak_areas(self, exercise_session, setup_domain, mock_llm_client):
        """skill_ids 缺省时用薄弱点"""
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 80, "oop": 30, "stdlib": 20
        }
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_weak", skill_ids=("oop",), stem="薄弱点题"
        ))
        ex = await exercise_session.pick_exercise()
        assert ex["exercise_id"] == "ex_weak"

    @pytest.mark.asyncio
    async def test_skill_ids_none_no_weak_uses_default_order(self, exercise_session, setup_domain, mock_llm_client):
        """无薄弱点时取核心技能顺序兜底"""
        # 全 0 分 → 全是薄弱点，此处改为有分数但都不弱以测试 default
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 80, "oop": 80, "stdlib": 80
        }
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_default", skill_ids=("syntax",), stem="默认顺序题"
        ))
        ex = await exercise_session.pick_exercise()
        assert ex["exercise_id"] == "ex_default"


# ============================================================
# Step 4：Prompt 组装（答案隔离核心测试）
# ============================================================

class TestBuildMessages:
    """训练 messages 组装"""

    def test_returns_system_and_user_messages(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        messages = exercise_session.build_messages("我的作答")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_raises_when_no_training_state(self, exercise_session):
        with pytest.raises(ValueError, match="无训练状态"):
            exercise_session.build_messages("answer")

    def test_reference_answer_not_in_prompt(self, exercise_session):
        """答案隔离铁律：reference_answer 绝不进入 training prompt"""
        exercise_session._init_training_state(
            _make_exercise(reference_answer="SUPER_SECRET_ANSWER_12345")
        )
        messages = exercise_session.build_messages("作答")
        prompt_text = messages[1]["content"]
        assert "SUPER_SECRET_ANSWER_12345" not in prompt_text
        assert "reference_answer" not in prompt_text.lower()

    def test_stem_injected(self, exercise_session):
        exercise_session._init_training_state(_make_exercise(stem="这是一道测试题面"))
        messages = exercise_session.build_messages("答")
        assert "这是一道测试题面" in messages[1]["content"]

    def test_clues_injected_with_index(self, exercise_session):
        exercise_session._init_training_state(
            _make_exercise(clues=("抽象线索", "具体线索"))
        )
        messages = exercise_session.build_messages("答")
        prompt = messages[1]["content"]
        assert "0. 抽象线索" in prompt
        assert "1. 具体线索" in prompt

    def test_known_conditions_injected(self, exercise_session):
        exercise_session._init_training_state(
            _make_exercise(known_conditions=["条件A", "条件B"])
        )
        prompt = exercise_session.build_messages("答")[1]["content"]
        assert "条件A" in prompt
        assert "条件B" in prompt

    def test_user_answer_injected(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("用户输入的作答内容")[1]["content"]
        assert "用户输入的作答内容" in prompt

    def test_empty_user_answer_uses_placeholder(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("")[1]["content"]
        assert "用户未作答" in prompt

    def test_ladder_round_injected(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        # 推进一轮到 R1
        exercise_session.advance_round({"verdict": "wrong"})
        # 推进后 messages=[system, user(R0历史), assistant(R0历史), user(当前)]，当前 prompt 在 [-1]
        prompt = exercise_session.build_messages("答")[-1]["content"]
        assert "引导轮次：1" in prompt

    def test_training_phase_injected(self, exercise_session):
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "wrong"})
        prompt = exercise_session.build_messages("答")[-1]["content"]
        assert "SCAFFOLDING" in prompt

    def test_history_digest_injected(self, exercise_session):
        """推进1轮后 R0 在 recent_turns（历史 user 消息），不在当前 prompt 的 history_digest 文本"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "wrong", "missing_clues": ["clue_a"]})
        messages = exercise_session.build_messages("答")
        # 历史 user 消息含 [R0|...] 标记
        assert "R0" in messages[1]["content"]
        # 历史 assistant 消息含判定摘要行（含 clue_a）
        assert "clue_a" in messages[2]["content"]
        # 当前 prompt 的 history_digest 文本为空（recent_turns 未溢出）
        assert "首轮" in messages[-1]["content"] or "R0" not in messages[-1]["content"]

    def test_core_skills_json_injected(self, exercise_session, sample_skills_config):
        """core_skills_json 应包含每个核心技能 id 的评分占位"""
        # sample_skills_config 的 core_skills: syntax/oop/stdlib
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("答")[1]["content"]
        assert '"syntax": 0' in prompt
        assert '"oop": 0' in prompt
        assert '"stdlib": 0' in prompt

    def test_no_unreplaced_placeholders(self, exercise_session):
        """所有 {xxx} 占位符应被替换（不存在裸 {xx} 残留）"""
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("答")[1]["content"]
        # 排除 JSON 代码块里合法的 { } 字符，只检查 {word} 形式的占位符
        import re
        leftover = re.findall(r"\{[a-z_]+\}", prompt)
        assert leftover == [], f"未替换的占位符: {leftover}"

    def test_domain_name_injected(self, exercise_session, sample_skills_config):
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("答")[1]["content"]
        assert "Python编程" in prompt  # sample_skills_config.domain_name

    def test_topic_focus_injected_to_training_prompt(self, exercise_session):
        """topic_focus 应注入训练 prompt"""
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.get_training_state()
        ts["topic_focus"] = "A/B测试设计"
        prompt = exercise_session.build_messages("答")[1]["content"]
        assert "A/B测试设计" in prompt

    def test_topic_focus_default_when_absent(self, exercise_session):
        """无 topic_focus 时训练 prompt 用占位符"""
        exercise_session._init_training_state(_make_exercise())
        prompt = exercise_session.build_messages("答")[1]["content"]
        assert "无明确焦点" in prompt

    # ── multi-turn 上下文：build_messages 展开历史 ──

    def test_build_messages_first_round_two_messages(self, exercise_session):
        """首轮 recent_turns 为空，messages 长度 2（system + user）"""
        exercise_session._init_training_state(_make_exercise())
        messages = exercise_session.build_messages("答")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_build_messages_with_one_recent_turn(self, exercise_session):
        """推进 1 轮后 messages 长度 4（system + 1 对 + 当前 user）"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="答0", assistant_reply="教学0\n```json\n{}\n```"
        )
        messages = exercise_session.build_messages("答1")
        assert len(messages) == 4
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"
        assert messages[3]["role"] == "user"

    def test_build_messages_with_two_recent_turns(self, exercise_session):
        """推进 2 轮后 messages 长度 6（system + 2 对 + 当前 user）"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答0", assistant_reply="回0")
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答1", assistant_reply="回1")
        messages = exercise_session.build_messages("答2")
        assert len(messages) == 6

    def test_build_messages_recent_turns_user_content_format(self, exercise_session):
        """历史 user 消息含 [R{n}|{phase}] 前缀 + user_answer 原文"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="SELECT LIMIT 3", assistant_reply="回"
        )
        messages = exercise_session.build_messages("答1")
        assert messages[1]["role"] == "user"
        assert "[R0|PRESENTING]" in messages[1]["content"]
        assert "SELECT LIMIT 3" in messages[1]["content"]

    def test_build_messages_assistant_reply_stripped(self, exercise_session):
        """历史 assistant 消息不含 ```json 代码块"""
        exercise_session._init_training_state(_make_exercise())
        reply_with_json = "教学正文\n```json\n{\"scores\": {\"syntax\": 30}}\n```"
        exercise_session.advance_round(
            {"verdict": "wrong"}, user_answer="答", assistant_reply=reply_with_json
        )
        messages = exercise_session.build_messages("答1")
        assistant_content = messages[2]["content"]
        assert "```json" not in assistant_content
        assert "scores" not in assistant_content
        assert "教学正文" in assistant_content

    def test_build_messages_assistant_reply_includes_verdict_summary(self, exercise_session):
        """历史 assistant 消息末尾含判定摘要行"""
        exercise_session._init_training_state(_make_exercise())
        exercise_session.advance_round(
            {"verdict": "partial", "missing_clues": ["c1"], "missing_concepts": ["窗口函数"]},
            user_answer="答", assistant_reply="教学",
        )
        messages = exercise_session.build_messages("答1")
        assistant_content = messages[2]["content"]
        assert "本轮判定" in assistant_content
        assert "partial" in assistant_content
        assert "c1" in assistant_content
        assert "窗口函数" in assistant_content

    def test_build_messages_no_history_digest_overlap(self, exercise_session):
        """recent_turns 中的轮次不出现在当前 prompt 的 history_digest 文本里"""
        exercise_session._init_training_state(_make_exercise())
        # 推进 2 轮：均在 recent_turns，history_digest 为空
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答0", assistant_reply="回0")
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答1", assistant_reply="回1")
        messages = exercise_session.build_messages("答2")
        current_prompt = messages[-1]["content"]
        # history_digest 为空 → 当前 prompt 含"首轮"占位
        assert "首轮" in current_prompt
        # 推进第 3 轮：R0 溢出到 history_digest，此时当前 prompt 应含 R0 摘要
        exercise_session.advance_round({"verdict": "wrong"}, user_answer="答2", assistant_reply="回2")
        messages = exercise_session.build_messages("答3")
        current_prompt = messages[-1]["content"]
        assert "R0" in current_prompt  # history_digest 现含 R0

    def test_build_messages_old_profile_compat(self, exercise_session):
        """旧 profile 无 recent_turns 键：build_messages 退化为 [system, user] 不报错"""
        exercise_session._init_training_state(_make_exercise())
        ts = exercise_session.get_training_state()
        del ts["recent_turns"]  # 模拟旧 profile
        exercise_session.profile._save_learning_progress()
        messages = exercise_session.build_messages("答")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"


class TestFormatHelpers:
    """格式化辅助方法"""

    def test_format_list_empty(self, exercise_session):
        assert exercise_session._format_list([]) == "（无）"
        assert exercise_session._format_list(None) == "（无）"

    def test_format_list_items(self, exercise_session):
        assert exercise_session._format_list(["a", "b"]) == "a\nb"

    def test_format_enumerated_list_empty(self, exercise_session):
        assert exercise_session._format_enumerated_list([]) == "（无线索）"

    def test_format_enumerated_list_with_index(self, exercise_session):
        result = exercise_session._format_enumerated_list(["x", "y"])
        assert "0. x" in result
        assert "1. y" in result

    def test_format_history_digest_empty(self, exercise_session):
        assert "首轮" in exercise_session._format_history_digest([])

    def test_format_history_digest_items(self, exercise_session):
        result = exercise_session._format_history_digest([
            {"round": 0, "verdict": "wrong", "missing_clues": ["c1"]},
            {"round": 1, "verdict": "partial", "missing_clues": []},
        ])
        assert "R0" in result
        assert "wrong" in result
        assert "c1" in result
        assert "R1" in result

    def test_build_core_skills_json(self, exercise_session, sample_skills_config):
        result = exercise_session._build_core_skills_json()
        assert '"syntax": 0' in result
        assert '"oop": 0' in result
        assert '"stdlib": 0' in result
        # 无尾逗号问题（每行独立）
        assert not result.endswith(",")


# ============================================================
# Step 5：start_training / next_exercise 流程
# ============================================================

class TestStartTraining:
    """开始训练流程"""

    @pytest.mark.asyncio
    async def test_returns_presenting_phase_round_zero(self, exercise_session, mock_llm_client):
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        resp = await exercise_session.start_training(["syntax"])
        assert resp["success"] is True
        assert resp["phase"] == "PRESENTING"
        assert resp["round"] == 0

    @pytest.mark.asyncio
    async def test_response_excludes_reference_answer(self, exercise_session, mock_llm_client):
        """start 响应绝不含 reference_answer（答案隔离铁律）"""
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(reference_answer="NEVER_LEAK_THIS"), ensure_ascii=False
        )
        resp = await exercise_session.start_training(["syntax"])
        assert "reference_answer" not in resp
        assert "NEVER_LEAK_THIS" not in json.dumps(resp, ensure_ascii=False)

    @pytest.mark.asyncio
    async def test_response_includes_exercise_fields(self, exercise_session, mock_llm_client):
        mock_llm_client.chat.return_value = json.dumps(
            _make_exercise(title="测试题", stem="题面内容",
                           known_conditions=["条件1", "条件2"]),
            ensure_ascii=False,
        )
        resp = await exercise_session.start_training(["syntax"])
        # LLM 生成题的 exercise_id 由后端赋 timestamp，前缀 gen_
        assert resp["exercise_id"].startswith("gen_")
        assert resp["title"] == "测试题"
        assert resp["stem"] == "题面内容"
        assert resp["known_conditions"] == ["条件1", "条件2"]
        assert resp["generated"] is True

    @pytest.mark.asyncio
    async def test_assessment_recommended_when_all_zero(self, exercise_session, mock_llm_client):
        """画像技能分全 0 时 assessment_recommended=True"""
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 0, "oop": 0, "stdlib": 0
        }
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        resp = await exercise_session.start_training(["syntax"])
        assert resp["assessment_recommended"] is True

    @pytest.mark.asyncio
    async def test_assessment_not_recommended_when_scored(self, exercise_session, mock_llm_client):
        exercise_session.profile.learning_progress.setdefault("skills", {})["core"] = {
            "syntax": 50, "oop": 30, "stdlib": 20
        }
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        resp = await exercise_session.start_training(["syntax"])
        assert resp["assessment_recommended"] is False

    @pytest.mark.asyncio
    async def test_initializes_training_state(self, exercise_session, mock_llm_client):
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        await exercise_session.start_training(["syntax"])
        ts = exercise_session.get_training_state()
        assert ts["phase"] == "PRESENTING"
        assert ts["round"] == 0
        # snapshot 保留 reference_answer（内部状态需要，防 LLM 生成题丢失）
        assert ts["current_exercise_snapshot"]["reference_answer"] == "参考答案"

    @pytest.mark.asyncio
    async def test_bank_exercise_not_marked_generated(self, exercise_session, setup_domain, mock_llm_client):
        """题库题的 generated 标志应为 False"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_bank", stem="题库题"
        ))
        resp = await exercise_session.start_training(["syntax"])
        assert resp["generated"] is False
        assert resp["exercise_id"] == "ex_bank"
        mock_llm_client.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skill_ids_passed_through(self, exercise_session, setup_domain, mock_llm_client):
        """显式传入 skill_ids 时不走薄弱点逻辑"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_oop", skill_ids=("oop",), stem="oop 题"
        ))
        resp = await exercise_session.start_training(["oop"])
        assert resp["exercise_id"] == "ex_oop"

    @pytest.mark.asyncio
    async def test_topic_focus_attached_to_training_state(self, exercise_session, mock_llm_client):
        """topic_focus 应挂到 training_state 供训练 prompt 感知"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        await exercise_session.start_training(["syntax"], topic_focus="窗口函数")
        ts = exercise_session.get_training_state()
        assert ts["topic_focus"] == "窗口函数"

    @pytest.mark.asyncio
    async def test_topic_focus_absent_when_not_provided(self, exercise_session, mock_llm_client):
        """未传 topic_focus 时 training_state 不含该字段"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        await exercise_session.start_training(["syntax"])
        ts = exercise_session.get_training_state()
        assert "topic_focus" not in ts or not ts.get("topic_focus")

    @pytest.mark.asyncio
    async def test_topic_focus_injected_to_generation_prompt(self, exercise_session, mock_llm_client):
        """topic_focus 应注入出题 prompt 变量"""
        mock_llm_client.chat.return_value = json.dumps(_make_exercise(), ensure_ascii=False)
        await exercise_session.start_training(["syntax"], topic_focus="RFM模型")
        # 检查最后一次 LLM 调用的 prompt 含 topic_focus
        call_args = mock_llm_client.chat.await_args
        prompt_content = call_args.args[0][1]["content"]
        assert "RFM模型" in prompt_content


class TestNextExercise:
    """下一题流程"""

    @pytest.mark.asyncio
    async def test_next_returns_new_exercise(self, exercise_session, setup_domain, mock_llm_client):
        """next 后进入新题，状态重置"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", stem="第一题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_002", stem="第二题"
        ))
        # 开始第一题
        resp1 = await exercise_session.start_training(["syntax"])
        assert resp1["exercise_id"] == "ex_001"
        # 标记第一题完成（进入 done）
        exercise_session.get_training_state()["done_exercises"].append("ex_001")
        exercise_session.profile._save_learning_progress()
        # next → 第二题
        resp2 = await exercise_session.next_exercise()
        assert resp2["exercise_id"] == "ex_002"
        assert resp2["phase"] == "PRESENTING"
        assert resp2["round"] == 0

    @pytest.mark.asyncio
    async def test_next_resets_round_and_phase(self, exercise_session, mock_llm_client):
        """next 后即使上一题推进过多轮，新题 round/phase 重置"""
        # 两次 start_training 返回不同 stem，避免指纹硬去重冲突
        mock_llm_client.chat.side_effect = [
            json.dumps(_make_exercise(stem="第一道 LLM 题"), ensure_ascii=False),
            json.dumps(_make_exercise(stem="第二道不同的题"), ensure_ascii=False),
        ]
        await exercise_session.start_training(["syntax"])
        # 推进几轮
        exercise_session.advance_round({"verdict": "wrong"})
        exercise_session.advance_round({"verdict": "wrong"})
        assert exercise_session.get_training_state()["round"] == 2
        # next
        await exercise_session.next_exercise()
        ts = exercise_session.get_training_state()
        assert ts["round"] == 0
        assert ts["phase"] == "PRESENTING"
        assert ts["history_digest"] == []
        assert ts["recent_turns"] == []

    @pytest.mark.asyncio
    async def test_next_excludes_previous_done(self, exercise_session, setup_domain, mock_llm_client):
        """next 选题时排除上一题（已完成）"""
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_001", stem="第一题"
        ))
        _write_exercise_file(setup_domain["domain_dir"], _make_exercise(
            exercise_id="ex_002", stem="第二题"
        ))
        await exercise_session.start_training(["syntax"])
        # 模拟第一题完成
        exercise_session.advance_round({"verdict": "correct"})
        exercise_session.advance_round({"verdict": "correct"})  # CONSOLIDATE 通过 → COMPLETE + done
        # COMPLETE 后 training_state 自动清理（设计变更：避免残留已完成训练状态）
        assert exercise_session.get_training_state() == {}
        # 但 ex_001 已标记完成，next 选题应排除它
        resp = await exercise_session.next_exercise()
        assert resp["exercise_id"] == "ex_002"


# ============================================================
# Step 6：线索隔离审计 _audit_leak（§12.2 验收）
# ============================================================

class TestExtractNgrams:
    """n-gram 提取工具"""

    def test_chinese_4gram(self, exercise_session):
        ngrams = exercise_session._extract_ngrams("窗口函数", 4)
        assert "窗口函数" in ngrams
        assert len(ngrams) == 1

    def test_longer_text(self, exercise_session):
        ngrams = exercise_session._extract_ngrams("abcdef", 4)
        assert ngrams == {"abcd", "bcde", "cdef"}

    def test_whitespace_stripped(self, exercise_session):
        ngrams1 = exercise_session._extract_ngrams("窗口 函数", 4)
        ngrams2 = exercise_session._extract_ngrams("窗口函数", 4)
        assert ngrams1 == ngrams2

    def test_case_insensitive(self, exercise_session):
        ngrams1 = exercise_session._extract_ngrams("SQLJoin", 4)
        ngrams2 = exercise_session._extract_ngrams("sqljoin", 4)
        assert ngrams1 == ngrams2

    def test_empty_string(self, exercise_session):
        assert exercise_session._extract_ngrams("", 4) == set()

    def test_short_text(self, exercise_session):
        """文本短于 n 时返回整段作为一个 gram"""
        ngrams = exercise_session._extract_ngrams("ab", 4)
        assert ngrams == {"ab"}


class TestAuditLeak:
    """线索隔离审计：_audit_leak 核心逻辑"""

    def test_no_leak_when_reply_unrelated(self, exercise_session):
        """LLM 回复与未揭示线索无关 → 无泄漏"""
        clues = ["使用窗口函数ROW_NUMBER", "按用户ID分组排序", "取每组前三条记录"]
        reply = "请思考一下，你的查询里用到了什么聚合函数？"
        result = exercise_session._audit_leak(reply, clues, current_round=0)
        assert result["leaked_indices"] == []
        assert result["max_overlap"] < 0.3

    def test_verbatim_leak_detected(self, exercise_session):
        """LLM 逐字复述未揭示线索 → 检测到泄漏"""
        clue = "使用窗口函数ROW_NUMBER进行分组排序"
        reply = "你应该使用窗口函数ROW_NUMBER进行分组排序来解决这个问题。"
        result = exercise_session._audit_leak(reply, [clue], current_round=0)
        assert 0 in result["leaked_indices"]
        assert result["max_overlap"] >= 0.3

    def test_revealed_clue_not_flagged(self, exercise_session):
        """已揭示线索不在审计范围（round=2 时线索0已揭示）"""
        clues = ["线索A的内容", "线索B的内容", "线索C的内容"]
        reply = "线索A的内容就是你需要关注的核心点。"
        # round=2 → revealed_count=1 → 线索0已揭示，不审计
        result = exercise_session._audit_leak(reply, clues, current_round=2)
        assert 0 not in result["leaked_indices"]
        # 线索1/2 仍在审计范围
        detail_indices = [d["clue_index"] for d in result["details"]]
        assert 1 in detail_indices
        assert 2 in detail_indices

    def test_all_clues_revealed_no_audit(self, exercise_session):
        """所有线索已揭示 → 审计范围为空，返回无泄漏"""
        clues = ["线索A", "线索B"]
        reply = "线索A和线索B都可以讨论了。"
        # round=3 → revealed_count=2 → 全部已揭示
        result = exercise_session._audit_leak(reply, clues, current_round=3)
        assert result["leaked_indices"] == []
        assert result["details"] == []
        assert result["max_overlap"] == 0.0

    def test_partial_overlap_below_threshold(self, exercise_session):
        """部分重叠但低于 30% 阈值 → 不视为泄漏"""
        clue = "需要使用窗口函数对订单按金额降序排列并编号"
        reply = "窗口函数是一个重要的SQL特性，你在排序时有没有考虑过？"
        result = exercise_session._audit_leak(reply, [clue], current_round=0)
        assert result["leaked_indices"] == []
        assert result["max_overlap"] < 0.3

    def test_multiple_leaks(self, exercise_session):
        """同时泄漏多条线索 → 全部检出"""
        clues = [
            "使用ROW_NUMBER窗口函数",
            "按order_amount降序排列",
            "用子查询过滤rn小于等于三",
        ]
        reply = "你需要使用ROW_NUMBER窗口函数，并且按order_amount降序排列。"
        result = exercise_session._audit_leak(reply, clues, current_round=0)
        assert len(result["leaked_indices"]) >= 2

    def test_empty_clues(self, exercise_session):
        """无线索 → 返回空结果"""
        result = exercise_session._audit_leak("任意回复", [], current_round=0)
        assert result["leaked_indices"] == []
        assert result["max_overlap"] == 0.0

    def test_details_structure(self, exercise_session):
        """details 字段结构完整"""
        clues = ["需要分组排序的线索内容"]
        reply = "完全无关的回复内容"
        result = exercise_session._audit_leak(reply, clues, current_round=0)
        assert len(result["details"]) == 1
        detail = result["details"][0]
        assert "clue_index" in detail
        assert "overlap" in detail
        assert "leaked" in detail
        assert isinstance(detail["overlap"], float)
        assert isinstance(detail["leaked"], bool)


class TestAuditReplyLeak:
    """audit_reply_leak 公开入口：从 training_state 自动读取参数"""

    def test_uses_training_state_clues_and_round(self, exercise_session):
        """audit_reply_leak 自动从 training_state 读取 clues 与 round"""
        exercise = _make_exercise(
            clues=("第一条线索内容", "第二条线索内容", "第三条线索内容"),
        )
        exercise_session._init_training_state(exercise)
        # round=0 → 全部线索未揭示
        result = exercise_session.audit_reply_leak("第一条线索内容就是答案")
        assert 0 in result["leaked_indices"]

    def test_respects_current_round(self, exercise_session):
        """推进到 round=2 后，线索0不再审计"""
        exercise = _make_exercise(
            clues=("线索一的内容", "线索二的内容"),
        )
        exercise_session._init_training_state(exercise)
        exercise_session.advance_round({"verdict": "wrong"})  # round → 1
        exercise_session.advance_round({"verdict": "wrong"})  # round → 2
        # round=2 → revealed_count=1 → 线索0已揭示
        result = exercise_session.audit_reply_leak("线索一的内容可以讨论了")
        assert 0 not in result["leaked_indices"]

    def test_no_training_state_returns_empty(self, exercise_session):
        """无训练状态时返回空结果"""
        result = exercise_session.audit_reply_leak("任意回复")
        assert result["leaked_indices"] == []
        assert result["max_overlap"] == 0.0
