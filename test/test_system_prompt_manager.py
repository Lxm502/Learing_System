"""
SystemPromptManager 测试

覆盖范围：
  1. 基础 prompt 创建（create_base_prompt）
  2. prompt 加载（load_prompt）
  3. 用户画像更新（update_user_context）
  4. prompt 删除（delete_prompt）
  5. 内部构建方法（_build_knowledge_section, _build_user_context_section 等）
  6. 容错处理（文件不存在、格式异常等）

对应模块：src/system_prompt_manager.py
"""
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def system_prompt_manager(setup_domain):
    """SystemPromptManager 实例"""
    from src.system_prompt_manager import SystemPromptManager
    return SystemPromptManager(setup_domain['base_dir'])


@pytest.fixture
def sample_learning_progress():
    """示例学习进度数据"""
    return {
        "user": {
            "phase": "入门",
            "background": {
                "experience": "1年编程经验"
            }
        },
        "skills": {
            "core": {
                "syntax": 60,
                "oop": 30,
                "stdlib": 20
            },
            "sub_skills": {
                "基础语法": {
                    "variables": 70,
                    "loops": 50
                }
            }
        },
        "current_focus": {
            "training_priorities": ["面向对象编程"],
            "blind_spots": ["多态", "继承"]
        },
        "learning_records": [
            "学习了变量和数据类型",
            "掌握了循环控制结构",
            "开始学习面向对象编程"
        ]
    }


# =====================================================================
# create_base_prompt 测试
# =====================================================================

class TestCreateBasePrompt:
    """create_base_prompt 测试"""

    def test_create_base_prompt(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试创建基础 prompt 文件"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        assert prompt_path.exists()
        assert prompt_path.name == "python_system.md"
        content = prompt_path.read_text(encoding='utf-8')
        assert "# 角色定义" in content
        assert "# 知识体系" in content
        assert "# 用户当前状态" in content
        assert "## 学习过程" in content
        assert "# 输出要求" in content

    def test_create_base_prompt_with_learning_progress(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试带学习进度创建 prompt"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
            learning_progress=sample_learning_progress,
        )

        content = prompt_path.read_text(encoding='utf-8')
        # 用户画像默认使用占位（后续通过 update_user_context 更新）
        assert "完全新手" in content
        # 学习过程应包含记录
        assert "学习了变量和数据类型" in content
        assert "共 3 条" in content

    def test_create_base_prompt_no_records(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试无学习记录时创建 prompt"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
            learning_progress={},
        )

        content = prompt_path.read_text(encoding='utf-8')
        assert "暂无学习记录" in content

    def test_create_base_prompt_knowledge_section(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试 prompt 中的知识体系段落"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        content = prompt_path.read_text(encoding='utf-8')
        assert "苏格拉底教学法" in content
        assert "基础语法" in content
        assert "变量" in content
        assert "数据类型" in content

    def test_create_base_prompt_format_section(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试输出格式段落"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        content = prompt_path.read_text(encoding='utf-8')
        assert "输出要求" in content

    def test_create_base_prompt_file_structure(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试 prompt 文件结构完整性"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        content = prompt_path.read_text(encoding='utf-8')
        # 应包含 5 个主要段落分隔符
        assert content.count("---") >= 3
        sections = ["角色定义", "知识体系", "用户当前状态", "学习过程", "输出要求"]
        for section in sections:
            assert section in content

    def test_create_base_prompt_idempotent(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试重复创建覆盖旧文件"""
        path1 = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        path2 = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        assert path1 == path2
        assert path1.exists()


# =====================================================================
# load_prompt 测试
# =====================================================================

class TestLoadPrompt:
    """load_prompt 测试"""

    def test_load_prompt_exists(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试加载存在的 prompt 文件"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert isinstance(content, str)
        assert len(content) > 0
        assert "角色定义" in content

    def test_load_prompt_not_exists(self, system_prompt_manager):
        """测试加载不存在的 prompt 文件返回空字符串"""
        content = system_prompt_manager.load_prompt("non_existent_domain")
        assert content == ""

    def test_load_prompt_after_update(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试更新后加载最新内容"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        # 更新用户画像
        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "入门" in content
        assert "面向对象编程" in content


# =====================================================================
# update_user_context 测试
# =====================================================================

class TestUpdateUserContext:
    """update_user_context 测试"""

    def test_update_user_context_phase(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试更新用户阶段"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "入门" in content

    def test_update_user_context_skills(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试更新技能评分"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "语法基础(60%)" in content
        assert "面向对象(30%)" in content

    def test_update_user_context_focus(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试更新当前训练重点"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "面向对象编程" in content

    def test_update_user_context_learning_records(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试更新学习记录"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "共 3 条" in content
        assert "学习了变量和数据类型" in content

    def test_update_user_context_prompt_not_exists(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试 prompt 不存在时自动创建"""
        # 不先 create_base_prompt，直接 update
        prompt_path = system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        assert prompt_path.exists()
        content = prompt_path.read_text(encoding='utf-8')
        # 自动创建的基础 prompt 用户阶段为默认值，学习记录会保留
        assert "完全新手" in content
        assert "学习了变量和数据类型" in content

    def test_update_user_context_multiple_times(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试多次更新"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        # 第一次更新
        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        # 第二次更新（模拟进度变化）
        updated_progress = dict(sample_learning_progress)
        updated_progress["user"]["phase"] = "进阶"
        updated_progress["skills"]["core"]["syntax"] = 80
        updated_progress["learning_records"].append("完成了面向对象编程学习")

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=updated_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        assert "进阶" in content
        assert "语法基础(80%)" in content
        assert "完成了面向对象编程学习" in content
        # 之前的记录仍保留
        assert "学习了变量和数据类型" in content

    def test_update_user_context_weak_areas(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试薄弱环节标记"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        content = system_prompt_manager.load_prompt("python")
        # syntax=60, oop=30, stdlib=20 → oop 和 stdlib 都 < 60
        assert "待加强" in content


# =====================================================================
# delete_prompt 测试
# =====================================================================

class TestDeletePrompt:
    """delete_prompt 测试"""

    def test_delete_prompt_exists(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试删除存在的 prompt 文件"""
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        assert prompt_path.exists()
        result = system_prompt_manager.delete_prompt("python")
        assert result is True
        assert not prompt_path.exists()

    def test_delete_prompt_not_exists(self, system_prompt_manager):
        """测试删除不存在的 prompt 文件"""
        result = system_prompt_manager.delete_prompt("non_existent")
        assert result is False

    def test_delete_prompt_idempotent(self, system_prompt_manager, setup_domain, sample_skills_config):
        """测试重复删除幂等"""
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        system_prompt_manager.delete_prompt("python")
        result = system_prompt_manager.delete_prompt("python")
        assert result is False


# =====================================================================
# 内部构建方法测试
# =====================================================================

class TestBuildKnowledgeSection:
    """_build_knowledge_section 测试"""

    def test_build_knowledge_section(self, system_prompt_manager, sample_skills_config):
        """测试构建知识体系段落"""
        section = system_prompt_manager._build_knowledge_section(sample_skills_config)
        assert "Python编程导师" in section
        assert "苏格拉底教学法" in section
        assert "基础语法" in section
        assert "变量" in section
        assert "函数" in section
        assert "定义函数" in section

    def test_build_knowledge_section_empty_categories(self, system_prompt_manager):
        """测试无知识分类时仍返回基本角色信息"""
        config = {
            "domain_name": "Test",
            "knowledge_system": {"categories": []},
        }
        section = system_prompt_manager._build_knowledge_section(config)
        assert "Test导师" in section
        assert "苏格拉底教学法" in section

    def test_build_knowledge_section_only_skill_tree(self, system_prompt_manager):
        """测试使用旧版 skill_tree 结构"""
        config = {
            "domain_name": "Test",
            "knowledge_system": {"categories": []},
            "skill_tree": {
                "core_skills": [{"name": "Core1"}, {"name": "Core2"}],
                "sub_skill_groups": [
                    {
                        "category_name": "Group1",
                        "skills": [{"name": "Sub1"}, {"name": "Sub2"}],
                    }
                ],
            },
        }
        section = system_prompt_manager._build_knowledge_section(config)
        assert "Core1" in section
        assert "Core2" in section
        assert "Group1" in section
        assert "Sub1" in section

    def test_build_knowledge_section_no_skill_tree(self, system_prompt_manager):
        """测试无 skill_tree 也无 knowledge_system"""
        config = {"domain_name": "Test"}
        section = system_prompt_manager._build_knowledge_section(config)
        assert "Test导师" in section


class TestBuildUserContextSection:
    """_build_user_context_section 测试"""

    def test_build_user_context_section_full(self, system_prompt_manager, sample_skills_config, sample_learning_progress):
        """测试完整用户画像"""
        section = system_prompt_manager._build_user_context_section(
            sample_learning_progress,
            sample_skills_config,
        )
        assert "入门" in section
        assert "语法基础(60%)" in section
        assert "待加强" in section
        assert "面向对象编程" in section
        assert "多态" in section or "继承" in section

    def test_build_user_context_section_empty(self, system_prompt_manager, sample_skills_config):
        """测试无学习进度数据"""
        section = system_prompt_manager._build_user_context_section({}, sample_skills_config)
        # 空数据时使用默认阶段"完全新手"
        assert "完全新手" in section
        assert "当前阶段" in section

    def test_build_user_context_section_no_weak(self, system_prompt_manager, sample_skills_config):
        """测试所有技能都 >= 60 时无薄弱环节"""
        progress = {
            "user": {"phase": "进阶"},
            "skills": {
                "core": {"syntax": 80, "oop": 75, "stdlib": 90}
            },
            "current_focus": {},
        }
        section = system_prompt_manager._build_user_context_section(progress, sample_skills_config)
        assert "待加强" not in section
        assert "进阶" in section

    def test_build_user_context_section_no_training_focus(self, system_prompt_manager, sample_skills_config):
        """测试无训练重点"""
        progress = {
            "user": {"phase": "完全新手"},
            "skills": {"core": {}},
            "current_focus": {},
        }
        section = system_prompt_manager._build_user_context_section(progress, sample_skills_config)
        # 至少包含阶段信息
        assert "完全新手" in section


class TestBuildLearningProcessSection:
    """_build_learning_process_section 测试"""

    def test_build_learning_process_section_with_records(self, system_prompt_manager):
        """测试有学习记录"""
        records = ["学习了变量", "学习了循环", "学习了函数"]
        section = system_prompt_manager._build_learning_process_section(records)
        assert "共 3 条" in section
        assert "学习了变量" in section
        assert "学习了函数" in section

    def test_build_learning_process_section_empty(self, system_prompt_manager):
        """测试无学习记录"""
        section = system_prompt_manager._build_learning_process_section([])
        assert "暂无学习记录" in section

    def test_build_learning_process_section_none(self, system_prompt_manager):
        """测试 None 输入"""
        section = system_prompt_manager._build_learning_process_section(None)
        assert "暂无学习记录" in section


# =====================================================================
# _prompt_path 和 _replace_section 测试
# =====================================================================

class TestInternalMethods:
    """内部方法测试"""

    def test_prompt_path(self, system_prompt_manager, setup_domain):
        """测试 prompt 文件路径生成"""
        path = system_prompt_manager._prompt_path("python")
        expected = setup_domain['base_dir'] / 'prompts' / 'python_system.md'
        assert path == expected

    def test_replace_section(self, system_prompt_manager):
        """测试段落替换"""
        content = """# 角色定义
You are a tutor.

---

# 用户当前状态
旧内容

---

# 输出要求
Output format."""
        new_body = "新内容：入门阶段"
        result = system_prompt_manager._replace_section(content, '# 用户当前状态', new_body)
        assert "新内容：入门阶段" in result
        assert "旧内容" not in result
        # 其他段落应保留
        assert "You are a tutor." in result
        assert "Output format." in result

    def test_replace_section_no_match(self, system_prompt_manager):
        """测试替换不存在的段落"""
        content = "# 角色定义\nSome content"
        result = system_prompt_manager._replace_section(content, '# 不存在的段落', 'new')
        assert result == content

    def test_extract_role_section(self, system_prompt_manager, setup_domain):
        """测试从模板提取角色定义"""
        template = "你是Python导师。\n# 知识体系\n知识内容"
        section = system_prompt_manager._extract_role_section(template)
        assert "你是Python导师。" in section
        assert "知识体系" not in section

    def test_extract_role_section_no_delimiter(self, system_prompt_manager):
        """测试无法找到分隔符时兜底返回前500字符"""
        template = "a" * 600
        section = system_prompt_manager._extract_role_section(template)
        assert len(section) <= 500

    def test_extract_format_section(self, system_prompt_manager):
        """测试提取输出格式"""
        template = "前面内容\n结构化输出要求\n请输出JSON"
        section = system_prompt_manager._extract_format_section(template)
        assert "结构化输出要求" in section

    def test_extract_format_section_no_match(self, system_prompt_manager):
        """测试无输出格式时返回空"""
        template = "普通模板"
        section = system_prompt_manager._extract_format_section(template)
        assert section == ""


# =====================================================================
# 聊天流程集成测试（模拟 chat.py 中的 prompt 管理流程）
# =====================================================================

class TestPromptManagerIntegration:
    """SystemPromptManager 在聊天流程中的集成测试"""

    def test_full_prompt_lifecycle(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """测试 prompt 完整生命周期：创建 → 加载 → 更新 → 删除"""
        # 1. 创建
        prompt_path = system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )
        assert prompt_path.exists()

        # 2. 加载
        content = system_prompt_manager.load_prompt("python")
        assert "# 角色定义" in content

        # 3. 更新
        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )
        updated_content = system_prompt_manager.load_prompt("python")
        assert "入门" in updated_content

        # 4. 删除
        result = system_prompt_manager.delete_prompt("python")
        assert result is True
        assert not prompt_path.exists()

        # 5. 删除后加载应返回空
        assert system_prompt_manager.load_prompt("python") == ""

    def test_workflow_prompt_loaded_before_chat(self, system_prompt_manager, setup_domain, sample_skills_config):
        """模拟 chat.py 中：先创建 prompt → 后续请求时加载 → 作为 system message 使用"""
        # 模拟领域创建时生成 prompt
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        # 模拟用户发送消息时加载
        system_prompt = system_prompt_manager.load_prompt("python")

        # 模拟组装 messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "什么是变量？"},
        ]

        assert len(messages) == 2
        assert "苏格拉底教学法" in messages[0]["content"]
        assert "什么是变量？" == messages[1]["content"]

    def test_workflow_prompt_update_after_llm_response(self, system_prompt_manager, setup_domain, sample_skills_config, sample_learning_progress):
        """模拟 chat.py 中：LLM 响应后 → 解析 → 更新 prompt 用户画像"""
        # 第一步：预生成 prompt
        system_prompt_manager.create_base_prompt(
            domain_id="python",
            skills_config=sample_skills_config,
        )

        # 模拟初次加载
        content_before = system_prompt_manager.load_prompt("python")
        assert "完全新手" in content_before or "(暂无学习数据)" in content_before

        # 模拟 LLM 响应后更新
        system_prompt_manager.update_user_context(
            domain_id="python",
            learning_progress=sample_learning_progress,
            skills_config=sample_skills_config,
        )

        # 更新后再次加载应有最新数据
        content_after = system_prompt_manager.load_prompt("python")
        assert "入门" in content_after
        assert content_before != content_after