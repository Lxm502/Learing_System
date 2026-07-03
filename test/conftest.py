"""
共享测试 fixtures
"""
import json
import pytest
import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def temp_dir(tmp_path):
    """提供临时测试目录（兼容旧命名）"""
    return tmp_path


@pytest.fixture
def config_manager(tmp_path):
    """提供测试用的真实 ConfigManager 实例"""
    from src.config import ConfigManager

    config = {
        "active_provider": "qwen",
        "providers": {
            "qwen": {
                "name": "通义千问",
                "api_key": "test-key-123",
                "model_name": "qwen-test",
                "base_url": "https://test.example.com/v1",
                "endpoint_path": "/chat/completions",
                "custom_endpoint": ""
            },
            "deepseek": {
                "name": "DeepSeek",
                "api_key": "deepseek-key",
                "model_name": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "endpoint_path": "/v1/chat/completions",
                "custom_endpoint": ""
            }
        },
        "system": {
            "HISTORY_LIMIT": "3",
            "LEARNING_TRAJECTORY_LIMIT": "30",
            "MAX_RECORDS": "30",
            "LLM_TIMEOUT": "60",
            "LOG_LEVEL": "DEBUG",
            "DEBUG_MODE": False
        }
    }

    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')

    manager = ConfigManager(tmp_path)
    return manager


@pytest.fixture
def sample_skills_config():
    """提供示例领域配置，与测试断言对齐"""
    return {
        "domain_id": "python",
        "domain_name": "Python编程",
        "domain_icon": "🐍",
        "domain_color": "#3776AB",
        "goal_template": "掌握Python编程基础到进阶",
        "skill_tree": {
            "core_skills": [
                {"id": "syntax", "name": "语法基础", "weight": 40, "initial_score": 0},
                {"id": "oop", "name": "面向对象", "weight": 35, "initial_score": 0},
                {"id": "stdlib", "name": "标准库", "weight": 25, "initial_score": 0}
            ],
            "sub_skill_groups": [
                {
                    "category_name": "基础语法",
                    "icon": "📘",
                    "skills": [
                        {"id": "variables", "name": "变量", "initial_score": 0},
                        {"id": "data_types", "name": "数据类型", "initial_score": 0},
                        {"id": "loops", "name": "循环", "initial_score": 0},
                        {"id": "functions", "name": "函数", "initial_score": 0}
                    ]
                }
            ]
        },
        "knowledge_system": {
            "categories": [
                {"name": "基础语法", "icon": "📘", "description": "Python基础语法", "skills": ["变量", "数据类型", "循环", "函数", "定义函数"]},
                {"name": "面向对象", "icon": "🧩", "description": "面向对象编程", "skills": ["类", "继承", "多态"]},
                {"name": "标准库", "icon": "📦", "description": "常用标准库", "skills": ["os", "json", "datetime"]}
            ]
        },
        "background_fields": [
            {"id": "experience", "name": "编程经验", "type": "select", "options": ["无", "有"], "default": "无"}
        ],
        "phase_definitions": [
            {"name": "完全新手", "range": [0, 25]},
            {"name": "入门", "range": [26, 50]},
            {"name": "进阶", "range": [51, 75]},
            {"name": "精通", "range": [76, 100]}
        ],
        "learning_path_prompt": "你是一个Python导师，请用苏格拉底教学法引导用户。"
    }


@pytest.fixture
def setup_domain(tmp_path, sample_skills_config):
    """创建测试用的领域目录结构"""
    domains_dir = tmp_path / 'domains'
    profiles_dir = tmp_path / 'profiles'
    sessions_dir = tmp_path / 'sessions'
    prompts_dir = tmp_path / 'prompts'
    domain_dir = domains_dir / 'python'

    domains_dir.mkdir(parents=True)
    profiles_dir.mkdir(parents=True)
    sessions_dir.mkdir(parents=True)
    prompts_dir.mkdir(parents=True)
    domain_dir.mkdir(parents=True)

    # 写入领域配置
    (domain_dir / 'skills.json').write_text(
        json.dumps(sample_skills_config, ensure_ascii=False),
        encoding='utf-8'
    )

    # 写入激活领域
    (profiles_dir / 'active_domain.json').write_text(
        json.dumps({"active_domain": "python"}, ensure_ascii=False),
        encoding='utf-8'
    )

    # 复制 prompts 到临时目录，供 PromptLoader 使用
    src_prompts_dir = Path(__file__).parent.parent / 'prompts'
    if src_prompts_dir.exists():
        for prompt_file in src_prompts_dir.glob('*.txt'):
            (prompts_dir / prompt_file.name).write_text(
                prompt_file.read_text(encoding='utf-8'),
                encoding='utf-8'
            )

    return {
        "base_dir": tmp_path,
        "domains_dir": domains_dir,
        "profiles_dir": profiles_dir,
        "sessions_dir": sessions_dir,
        "prompts_dir": prompts_dir,
        "domain_dir": domain_dir,
        "domain_id": "python"
    }


@pytest.fixture
def domain_manager(setup_domain):
    """提供初始化为 python 领域的 DomainManager 实例"""
    from src.domain_manager import DomainManager
    return DomainManager(setup_domain["base_dir"])


@pytest.fixture
def prompt_loader(setup_domain):
    """提供 PromptLoader 实例"""
    from src.prompt_loader import PromptLoader
    PromptLoader._instance = None
    PromptLoader._templates = {}
    return PromptLoader.get_instance(setup_domain["base_dir"])


@pytest.fixture
def response_parser():
    """提供 ResponseParser 实例"""
    from src.response_parser import ResponseParser
    return ResponseParser()


@pytest.fixture
def session_loader(setup_domain):
    """提供 SessionLoader 实例"""
    from src.session_loader import SessionLoader
    return SessionLoader(setup_domain["base_dir"])


@pytest.fixture
def sample_session_file(setup_domain):
    """创建一个示例会话文件"""
    session_dir = setup_domain['sessions_dir'] / 'python' / datetime.date.today().isoformat()
    session_dir.mkdir(parents=True, exist_ok=True)
    session_file = session_dir / '10-00-00_session-notes.md'
    session_file.write_text(
        "## 用户问题\n什么是Python变量？\n\n"
        "## AI回答\nPython变量用于存储数据。\n\n---\n",
        encoding='utf-8'
    )
    return session_file


@pytest.fixture
def learning_profile(domain_manager):
    """提供 LearningProfile 实例"""
    from src.learning_profile import LearningProfile
    return LearningProfile(domain_manager)


@pytest.fixture
def mock_llm_client():
    """提供模拟的 LLMClient"""
    client = MagicMock()
    client.chat = AsyncMock(return_value='{"questions": []}')
    client.stream_chat = AsyncMock(return_value=iter(["mock", "stream", "response"]))
    client.close = AsyncMock()
    client.estimate_prompt_tokens = MagicMock(return_value=100)
    return client


@pytest.fixture
def skill_assessor(mock_llm_client, prompt_loader, domain_manager):
    """提供 SkillAssessor 实例"""
    from src.skill_assessor import SkillAssessor
    return SkillAssessor(mock_llm_client, prompt_loader, domain_manager)


@pytest.fixture
def domain_generator(setup_domain, config_manager, mock_llm_client):
    """提供 DomainGenerator 实例"""
    from src.domain_generator import DomainGenerator
    return DomainGenerator(setup_domain["base_dir"], config_manager, mock_llm_client)


@pytest.fixture
def prompt_builder(domain_manager, learning_profile, config_manager):
    """提供 PromptBuilder 实例"""
    from src.prompt_builder import PromptBuilder
    return PromptBuilder(domain_manager, learning_profile, config_manager)


@pytest.fixture
def system_prompt_manager(setup_domain, config_manager):
    """提供 SystemPromptManager 实例"""
    from src.system_prompt_manager import SystemPromptManager
    return SystemPromptManager(setup_domain["base_dir"], config_manager)


@pytest.fixture
def summarizer(mock_llm_client, setup_domain, config_manager):
    """提供 KnowledgeSummarizer 实例"""
    from src.knowledge_summarizer import KnowledgeSummarizer
    return KnowledgeSummarizer(mock_llm_client, setup_domain["base_dir"], config_manager)


@pytest.fixture
def sample_learning_progress(sample_skills_config):
    """提供示例学习进度数据"""
    return {
        "version": "2.0",
        "domain_id": "python",
        "user": {
            "phase": "入门",
            "goal": "掌握Python编程基础",
            "background": {"experience": "无"},
            "preferences": {}
        },
        "skills": {
            "core": {"syntax": 50, "oop": 30, "stdlib": 20},
            "sub_skills": {"基础语法": {"variables": 60, "loops": 40}}
        },
        "current_focus": {
            "assessment": "语法基础较弱",
            "training_priorities": ["变量", "循环"],
            "blind_spots": ["作用域"],
            "next_steps": ["练习循环结构", "理解面向对象概念"]
        },
        "learning_records": ["完成了变量练习"]
    }
