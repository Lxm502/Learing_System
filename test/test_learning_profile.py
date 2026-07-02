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