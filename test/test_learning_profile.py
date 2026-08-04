"""
LearningProfile 测试
"""
import json
import pytest
from pathlib import Path


class TestLearningProfile:
    def test_init_learning_profile(self, learning_profile, domain_manager):
        assert learning_profile.domain_manager == domain_manager
        assert 'version' in learning_profile.learning_progress
        assert 'skills' in learning_profile.learning_progress

    def test_initial_skills_structure(self, learning_profile):
        progress = learning_profile.learning_progress
        assert 'core' in progress['skills']
        assert 'syntax' in progress['skills']['core']
        assert 'oop' in progress['skills']['core']
        assert 'stdlib' in progress['skills']['core']
        assert progress['skills']['core']['syntax'] == 0

    def test_initial_user_state(self, learning_profile):
        user = learning_profile.learning_progress['user']
        assert user['phase'] == '完全新手'
        assert user['background'] == {'experience': '无'}

    def test_update_progress(self, learning_profile):
        session_data = {
            'skill_scores': {'syntax': 50, 'oop': 30},
            'sub_skill_scores': {'基础语法': {'variables': 60}},
            'current_stage': '入门',
            'suggestions': ['练习循环结构', '理解面向对象概念'],
            'errors': ['缩进错误'],
            'training': '学习Python基础语法'
        }

        learning_profile.update_progress(session_data, '什么是变量？')

        progress = learning_profile.learning_progress
        assert progress['skills']['core']['syntax'] == 50
        assert progress['skills']['core']['oop'] == 30
        assert progress['user']['phase'] == '入门'
        assert len(learning_profile.get_history()) == 1
        assert progress['current_focus']['next_steps'] == ['练习循环结构', '理解面向对象概念']

    def test_update_progress_sub_skills(self, learning_profile):
        session_data = {
            'skill_scores': {},
            'sub_skill_scores': {
                '基础语法': {'variables': 70, 'loops': 40}
            },
            'current_stage': '',
            'suggestions': [],
            'errors': []
        }

        learning_profile.update_progress(session_data)

        sub_skills = learning_profile.learning_progress['skills'].get('sub_skills', {})
        assert '基础语法' in sub_skills
        assert sub_skills['基础语法']['variables'] == 70
        assert sub_skills['基础语法']['loops'] == 40

    def test_update_progress_score_clamping(self, learning_profile):
        session_data = {
            'skill_scores': {'syntax': 150, 'oop': -10},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        }

        learning_profile.update_progress(session_data)
        core = learning_profile.learning_progress['skills']['core']
        assert 0 <= core['syntax'] <= 100
        assert 0 <= core['oop'] <= 100

    def test_learning_progress_saved(self, learning_profile, setup_domain):
        session_data = {
            'skill_scores': {'syntax': 25},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        }

        learning_profile.update_progress(session_data)

        profile_file = setup_domain['profiles_dir'] / 'python' / 'learning_profile.json'
        assert profile_file.exists()
        saved_data = json.loads(profile_file.read_text(encoding='utf-8'))
        assert saved_data['skills']['core']['syntax'] == 25

    def test_get_learning_recommendations(self, learning_profile):
        recs = learning_profile.get_learning_recommendations()
        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_get_learning_recommendations_from_progress(self, learning_profile):
        learning_profile.learning_progress.setdefault('current_focus', {})['next_steps'] = ['学习函数', '练习列表']
        recs = learning_profile.get_learning_recommendations()
        assert recs == ['学习函数', '练习列表']

    def test_get_skill_progress_summary(self, learning_profile):
        summary = learning_profile.get_skill_progress_summary()
        assert isinstance(summary, str)
        assert '语法基础' in summary
        assert '面向对象' in summary
        assert '标准库' in summary

    def test_get_skill_scores_summary(self, learning_profile):
        summary = learning_profile.get_skill_scores_summary()
        assert isinstance(summary, str)

    def test_set_learning_mode(self, learning_profile):
        learning_profile.set_learning_mode('review')
        assert learning_profile.get_learning_mode() == 'review'

    def test_set_invalid_learning_mode(self, learning_profile):
        learning_profile.set_learning_mode('invalid')
        assert learning_profile.get_learning_mode() == 'beginner'

    def test_weak_areas_initial_all_zero(self, learning_profile):
        weak = learning_profile.get_weak_areas()
        assert 'syntax' in weak
        assert 'oop' in weak
        assert 'stdlib' in weak

    def test_weak_areas_after_update(self, learning_profile):
        session_data = {
            'skill_scores': {'syntax': 80, 'oop': 40, 'stdlib': 70},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        }
        learning_profile.update_progress(session_data)
        weak = learning_profile.get_weak_areas()
        assert 'oop' in weak
        assert 'syntax' not in weak
        assert 'stdlib' not in weak

    def test_history_persisted_to_file(self, learning_profile):
        session_data = {
            'skill_scores': {'syntax': 50},
            'sub_skill_scores': {},
            'current_stage': '入门',
            'suggestions': [],
            'errors': []
        }
        learning_profile.update_progress(session_data, '什么是变量？')

        history_file = learning_profile.history_file
        assert history_file.exists()
        lines = history_file.read_text(encoding='utf-8').strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry['training'] == '什么是变量？'
        assert entry['phase'] == '入门'

    def test_history_cancel_limit(self, learning_profile):
        """验证 history 不再受 limit 限制"""
        for i in range(35):
            learning_profile.update_progress({
                'skill_scores': {'syntax': i},
                'sub_skill_scores': {},
                'current_stage': '',
                'suggestions': [],
                'errors': []
            }, f'第{i+1}轮学习')

        assert len(learning_profile.get_history()) == 35

    def test_history_not_in_learning_progress(self, learning_profile):
        assert 'history' not in learning_profile.learning_progress

    def test_get_history_returns_list(self, learning_profile):
        history = learning_profile.get_history()
        assert isinstance(history, list)
        assert len(history) == 0

    def test_skills_core_take_minimum(self, learning_profile):
        """验证 skills.core 取历史最低值"""
        # 第一次得分 80
        learning_profile.update_progress({
            'skill_scores': {'syntax': 80},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        })
        assert learning_profile.learning_progress['skills']['core']['syntax'] == 80

        # 第二次得分 90（更高），应保持 80（最低值）
        learning_profile.update_progress({
            'skill_scores': {'syntax': 90},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        })
        assert learning_profile.learning_progress['skills']['core']['syntax'] == 80

        # 第三次得分 60（更低），应更新为 60
        learning_profile.update_progress({
            'skill_scores': {'syntax': 60},
            'sub_skill_scores': {},
            'current_stage': '',
            'suggestions': [],
            'errors': []
        })
        assert learning_profile.learning_progress['skills']['core']['syntax'] == 60

    def test_reload_after_switch_domain_refreshes_profile_and_history(
        self, learning_profile, domain_manager, setup_domain, sample_skills_config
    ):
        """切换领域后 reload() 应刷新 history_file/learning_progress/_history

        回归测试：修复前 switch_domain 只 reload learning_progress，
        history_file 仍是旧领域路径，导致历史记录读写串领域。
        """
        # 在 python 领域写入一条历史
        learning_profile._append_history({"q": "python问题", "a": "python答案"})
        assert learning_profile.history_file.parent.name == "python"
        assert len(learning_profile._history) == 1

        # 新建第二个领域 data_analysis
        new_domain_dir = setup_domain["domains_dir"] / "data_analysis"
        new_domain_dir.mkdir(parents=True)
        (new_domain_dir / "skills.json").write_text(
            json.dumps({**sample_skills_config, "domain_id": "data_analysis",
                        "domain_name": "数据分析思维"}, ensure_ascii=False),
            encoding="utf-8"
        )
        (setup_domain["profiles_dir"] / "data_analysis").mkdir(parents=True)

        # 切换到 data_analysis 领域
        assert domain_manager.switch_domain("data_analysis") is True

        # reload 后 history_file 应指向新领域，旧历史不再可见
        learning_profile.reload()
        assert learning_profile.history_file.parent.name == "data_analysis"
        assert learning_profile.learning_progress.get("domain_id") == "data_analysis"
        assert learning_profile._history == []  # 新领域无历史

        # 在新领域写入历史，应写入新领域目录
        learning_profile._append_history({"q": "数据分析问题", "a": "数据分析答案"})
        assert learning_profile.history_file.exists()
        assert "data_analysis" in str(learning_profile.history_file)
        assert len(learning_profile._history) == 1


# ============================================================
# 自由知识点评估记录（topic_assessments）
# ============================================================

class TestTopicAssessment:
    """自由知识点评估的画像存储"""

    def test_initial_profile_has_topic_assessments(self, learning_profile):
        """新画像应含空 topic_assessments 字段"""
        assert learning_profile.learning_progress.get("topic_assessments") == []

    def test_add_topic_assessment_appends_record(self, learning_profile):
        """add_topic_assessment 应追加一条记录"""
        topic_analysis = {
            "topic_name": "SQL窗口函数",
            "topic_type": "focused_topic",
            "complexity": "medium",
        }
        assessment_result = {
            "percentage": 70,
            "correct_count": 4,
            "total_questions": 6,
            "skill_scores": {"基础语法": 80, "框架函数": 60},
            "weak_areas": ["框架函数"],
            "wrong_questions": [{"question": "ROW_NUMBER 的作用是什么？"}],
        }
        learning_profile.add_topic_assessment("窗口函数", topic_analysis, assessment_result)

        records = learning_profile.learning_progress["topic_assessments"]
        assert len(records) == 1
        r = records[0]
        assert r["topic"] == "窗口函数"
        assert r["topic_name"] == "SQL窗口函数"
        assert r["topic_type"] == "focused_topic"
        assert r["complexity"] == "medium"
        assert r["percentage"] == 70
        assert r["correct_count"] == 4
        assert r["total_questions"] == 6
        assert r["skill_scores"] == {"基础语法": 80, "框架函数": 60}
        assert r["weak_areas"] == ["框架函数"]
        assert len(r["wrong_questions_digest"]) == 1
        assert "ROW_NUMBER" in r["wrong_questions_digest"][0]

    def test_add_topic_assessment_persists_to_file(self, learning_profile, setup_domain):
        """记录应持久化到 learning_profile.json"""
        topic_analysis = {"topic_name": "RFM模型", "topic_type": "focused_topic", "complexity": "medium"}
        assessment_result = {"percentage": 50, "correct_count": 2, "total_questions": 4,
                             "skill_scores": {}, "weak_areas": [], "wrong_questions": []}
        learning_profile.add_topic_assessment("RFM", topic_analysis, assessment_result)

        profile_file = setup_domain['profiles_dir'] / 'python' / 'learning_profile.json'
        saved = json.loads(profile_file.read_text(encoding='utf-8'))
        assert len(saved["topic_assessments"]) == 1
        assert saved["topic_assessments"][0]["topic_name"] == "RFM模型"

    def test_topic_assessments_not_pollute_skills_core(self, learning_profile):
        """自由知识点分数不应写入 skills.core"""
        topic_analysis = {"topic_name": "窗口函数", "topic_type": "focused_topic", "complexity": "medium"}
        assessment_result = {"percentage": 70, "correct_count": 4, "total_questions": 6,
                             "skill_scores": {"窗口函数基础": 80}, "weak_areas": [], "wrong_questions": []}
        learning_profile.add_topic_assessment("窗口函数", topic_analysis, assessment_result)

        core = learning_profile.learning_progress["skills"]["core"]
        assert "窗口函数基础" not in core
        assert all(v == 0 for v in core.values())

    def test_sliding_window_keeps_latest_10(self, learning_profile):
        """超过 10 条时丢弃最旧"""
        for i in range(12):
            learning_profile.add_topic_assessment(
                f"topic_{i}",
                {"topic_name": f"主题{i}", "topic_type": "focused_topic", "complexity": "low"},
                {"percentage": i * 10, "correct_count": 0, "total_questions": 5,
                 "skill_scores": {}, "weak_areas": [], "wrong_questions": []},
            )
        records = learning_profile.learning_progress["topic_assessments"]
        assert len(records) == 10
        # 应保留 topic_2 ~ topic_11（丢弃 topic_0, topic_1）
        assert records[0]["topic"] == "topic_2"
        assert records[-1]["topic"] == "topic_11"

    def test_get_summary_empty(self, learning_profile):
        """无记录时返回占位文本"""
        summary = learning_profile.get_topic_assessments_summary()
        assert "暂无" in summary

    def test_get_summary_with_records(self, learning_profile):
        """有记录时返回格式化摘要"""
        learning_profile.add_topic_assessment(
            "窗口函数",
            {"topic_name": "SQL窗口函数", "topic_type": "focused_topic", "complexity": "medium"},
            {"percentage": 70, "correct_count": 4, "total_questions": 6,
             "skill_scores": {}, "weak_areas": ["框架函数"], "wrong_questions": []},
        )
        summary = learning_profile.get_topic_assessments_summary()
        assert "SQL窗口函数" in summary
        assert "70%" in summary
        assert "框架函数" in summary

    def test_get_summary_only_includes_latest_5(self, learning_profile):
        """摘要只注入最近 5 条"""
        for i in range(7):
            learning_profile.add_topic_assessment(
                f"topic_{i}",
                {"topic_name": f"主题{i}", "topic_type": "focused_topic", "complexity": "low"},
                {"percentage": i, "correct_count": 0, "total_questions": 5,
                 "skill_scores": {}, "weak_areas": [], "wrong_questions": []},
            )
        summary = learning_profile.get_topic_assessments_summary()
        # 最近 5 条是 topic_2 ~ topic_6
        assert "主题2" in summary
        assert "主题6" in summary
        assert "主题1" not in summary

    def test_add_topic_assessment_handles_missing_fields(self, learning_profile):
        """topic_analysis/assessment_result 缺字段时用默认值兜底"""
        learning_profile.add_topic_assessment("裸主题", {}, {})
        r = learning_profile.learning_progress["topic_assessments"][0]
        assert r["topic_name"] == "裸主题"  # 兜底用 topic
        assert r["topic_type"] == ""
        assert r["percentage"] == 0
        assert r["skill_scores"] == {}