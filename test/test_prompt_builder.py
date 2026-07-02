"""
PromptBuilder 测试
- 变量解析
- 学习轨迹构建
- 完整Prompt构建
- 容错处理
"""
import json
import pytest
from pathlib import Path


class TestPromptBuilder:
    def test_init(self, prompt_builder, domain_manager, learning_profile):
        """测试初始化"""
        assert prompt_builder.domain_manager == domain_manager
        assert prompt_builder.learning_profile == learning_profile

    def test_resolve_prompt_variables(self, prompt_builder):
        """测试变量解析"""
        variables = prompt_builder._resolve_prompt_variables()

        assert variables['domain_name'] == 'Python编程'
        assert variables['goal'] == '掌握Python编程基础到进阶'
        assert variables['phase'] == '完全新手'
        assert 'knowledge_hierarchy' in variables
        assert 'context' in variables
        assert 'skill_scores_summary' in variables
        assert 'weak_areas' in variables
        assert 'core_skills_json' in variables
        assert 'sub_skills_json' in variables
        assert 'knowledge_map' in variables
        assert 'phase_definitions' in variables

    def test_resolve_variables_knowledge_hierarchy(self, prompt_builder):
        """测试知识体系变量"""
        variables = prompt_builder._resolve_prompt_variables()
        hierarchy = variables['knowledge_hierarchy']
        assert '基础语法' in hierarchy
        assert '函数' in hierarchy
        assert '变量' in hierarchy
        assert '数据类型' in hierarchy

    def test_resolve_variables_context(self, prompt_builder):
        """测试上下文变量包含关键信息"""
        variables = prompt_builder._resolve_prompt_variables()
        context = variables['context']
        assert '当前阶段' in context
        assert '完全新手' in context
        assert '技能进度' in context

    def test_resolve_variables_skill_scores(self, prompt_builder):
        """测试技能分数变量"""
        variables = prompt_builder._resolve_prompt_variables()
        assert '语法基础' in variables['skill_scores_summary']
        assert '面向对象' in variables['skill_scores_summary']

    def test_resolve_variables_weak_areas(self, prompt_builder):
        """测试薄弱环节变量"""
        variables = prompt_builder._resolve_prompt_variables()
        # 初始状态下所有技能分数为0，都是薄弱环节
        assert 'syntax' in variables['weak_areas'] or '无明显薄弱区域' in variables['weak_areas']

    def test_resolve_variables_core_skills_json(self, prompt_builder):
        """测试核心技能JSON模板"""
        variables = prompt_builder._resolve_prompt_variables()
        assert 'syntax' in variables['core_skills_json']
        assert 'oop' in variables['core_skills_json']

    def test_resolve_variables_knowledge_map(self, prompt_builder):
        """测试知识图谱变量"""
        variables = prompt_builder._resolve_prompt_variables()
        assert '核心技能' in variables['knowledge_map']
        assert '语法基础' in variables['knowledge_map']

    def test_resolve_variables_phase_definitions(self, prompt_builder):
        """测试阶段定义变量"""
        variables = prompt_builder._resolve_prompt_variables()
        assert '完全新手' in variables['phase_definitions']
        assert '入门' in variables['phase_definitions']

    def test_build_prompt(self, prompt_builder, prompt_loader):
        """测试完整Prompt构建"""
        prompt = prompt_builder._build_prompt()
        assert 'Python编程' in prompt
        assert '掌握Python编程基础到进阶' in prompt
        assert '完全新手' in prompt

    def test_safe_format(self, prompt_builder):
        """测试安全格式化"""
        template = "Hello {name}, your score is {score}"
        result = prompt_builder._safe_format(template, {'name': 'Alice'})
        # 未替换的变量保留占位符
        assert result == "Hello Alice, your score is {score}"

    def test_build_learning_trajectory_empty(self, prompt_builder):
        """测试无历史记录时的学习轨迹"""
        trajectory = prompt_builder._build_learning_trajectory()
        assert trajectory == ''

    def test_build_learning_trajectory_with_history(self, prompt_builder, learning_profile):
        """测试有历史记录时的学习轨迹"""
        # 先添加一条历史记录
        learning_profile._append_history({
            'date': '2026-06-03_10:00',
            'training': '学习变量',
            'scores': {'syntax': 30},
            'errors': [],
            'phase': '完全新手',
            'phase_note': '',
            'note': ''
        })

        trajectory = prompt_builder._build_learning_trajectory()
        assert '学习历史轨迹' in trajectory
        assert '学习变量' in trajectory

    def test_build_learning_trajectory_with_errors(self, prompt_builder, learning_profile):
        """测试历史记录中有错误时"""
        learning_profile._append_history({
            'date': '2026-06-03_10:00',
            'training': '学习变量',
            'scores': {'syntax': 30},
            'errors': ['缩进错误'],
            'phase': '完全新手',
            'phase_note': '',
            'note': ''
        })
        learning_profile._append_history({
            'date': '2026-06-03_11:00',
            'training': '学习循环',
            'scores': {'syntax': 40},
            'errors': ['缩进错误'],
            'phase': '入门',
            'phase_note': '',
            'note': ''
        })

        trajectory = prompt_builder._build_learning_trajectory()
        assert '反复薄弱点' in trajectory
        assert '缩进错误' in trajectory

    def test_resolve_variables_with_background(self, prompt_builder, learning_profile):
        """测试用户背景信息"""
        learning_profile.learning_progress['user']['background'] = {'experience': '2年编程经验'}
        learning_profile.learning_progress['current_focus'] = {
            'training_priorities': ['面向对象编程'],
            'blind_spots': ['多态', '继承']
        }
        variables = prompt_builder._resolve_prompt_variables()
        context = variables['context']
        assert '面向对象编程' in context
        assert '多态' in context or '继承' in context