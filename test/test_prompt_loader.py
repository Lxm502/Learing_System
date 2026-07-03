"""
PromptLoader 测试
- 单例模式
- 模板加载
- 变量替换
- 热更新
- 异常处理
"""
import pytest
from pathlib import Path
from src.prompt_loader import PromptLoader


class TestPromptLoader:
    def test_singleton_pattern(self, setup_domain):
        """测试单例模式：多次获取应返回同一实例"""
        base_dir = setup_domain['base_dir']
        loader1 = PromptLoader.get_instance(base_dir)
        loader2 = PromptLoader.get_instance()
        assert loader1 is loader2

    def test_load_template(self, prompt_loader):
        """测试加载模板文件"""
        content = prompt_loader.load('skill_assessment')
        assert '评估目标' in content
        assert '{skill_list}' in content

    def test_load_template_with_variables(self, prompt_loader):
        """测试带变量替换的模板加载"""
        content = prompt_loader.load('skill_assessment', {
            'skill_list': '语法基础, 面向对象',
            'learning_mode': 'beginner',
            'background_info': '无编程经验',
            'question_count': '5'
        })
        assert '知识点列表: 语法基础, 面向对象' in content
        assert '目标学习模式: beginner' in content
        assert '用户背景: 无编程经验' in content
        assert '评估题目数量: 5' in content

    def test_load_nonexistent_template(self, prompt_loader):
        """测试加载不存在的模板应抛出异常"""
        with pytest.raises(FileNotFoundError):
            prompt_loader.load('nonexistent_template')

    def test_reload_template(self, prompt_loader, setup_domain):
        """测试热更新模板"""
        # 先加载一次，确认内容
        content_before = prompt_loader.load('skill_assessment')
        assert '评估目标' in content_before

        # 修改模板文件
        prompts_dir = setup_domain['base_dir'] / 'prompts'
        (prompts_dir / 'skill_assessment.txt').write_text(
            "修改后的模板内容",
            encoding='utf-8'
        )

        # 重新加载前内容不变（缓存）
        content_cached = prompt_loader.load('skill_assessment')
        assert content_cached == content_before

        # 调用 reload 后内容更新
        prompt_loader.reload('skill_assessment')
        content_after = prompt_loader.load('skill_assessment')
        assert content_after == '修改后的模板内容'

    def test_reload_all_templates(self, prompt_loader, setup_domain):
        """测试清空所有模板缓存"""
        prompt_loader.load('skill_assessment')
        prompt_loader.load('domain_generation')
        assert 'skill_assessment' in prompt_loader._templates
        assert 'domain_generation' in prompt_loader._templates

        prompt_loader.reload()
        assert prompt_loader._templates == {}

    def test_safe_format_unknown_variable(self, prompt_loader):
        """测试未提供变量应保留占位符"""
        content = prompt_loader.load('skill_assessment', {
            'skill_list': 'Python基础'
        })
        # 未提供的变量应保留占位符
        assert '{learning_mode}' in content

    def test_get_instance_without_base_dir(self):
        """测试未提供 base_dir 时获取实例"""
        PromptLoader._instance = None
        PromptLoader._templates = {}
        with pytest.raises(ValueError, match="首次创建PromptLoader实例需要提供base_dir"):
            PromptLoader.get_instance()