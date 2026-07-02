"""
DomainGenerator 测试
- 初始档案构建
- 初始阶段推断
- 领域配置生成（AI）
- 领域创建
- 配置补全
"""
import json
import pytest
from unittest.mock import AsyncMock
from pathlib import Path


class TestDomainGenerator:
    def test_init(self, domain_generator, setup_domain, config_manager, mock_llm_client):
        """测试初始化"""
        assert domain_generator.base_dir == setup_domain['base_dir']
        assert domain_generator.config_manager == config_manager
        assert domain_generator.llm_client == mock_llm_client

    def test_build_profile_from_config(self, domain_generator, sample_skills_config):
        """测试从配置构建初始档案"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='beginner',
            skip_assessment=True
        )
        assert profile['domain_id'] == 'python'
        assert profile['version'] == '2.0'
        assert 'skills' in profile
        assert 'core' in profile['skills']
        assert 'syntax' in profile['skills']['core']
        assert profile['skills']['core']['syntax'] == 0
        assert 'sub_skills' in profile['skills']
        assert '基础语法' in profile['skills']['sub_skills']

    def test_build_profile_initial_phase_beginner(self, domain_generator, sample_skills_config):
        """测试初学者模式初始阶段"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='beginner',
            skip_assessment=True
        )
        assert profile['user']['phase'] == '完全新手'

    def test_build_profile_initial_phase_review_skip(self, domain_generator, sample_skills_config):
        """测试专题学习(review)模式：分数全0时仍为完全新手"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='review',
            skip_assessment=True
        )
        # 所有技能 initial_score 都为0 → 平均分0 → 完全新手
        assert profile['user']['phase'] == '完全新手'

    def test_build_profile_initial_phase_focused_skip(self, domain_generator, sample_skills_config):
        """测试focused模式：分数全0时仍为完全新手"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='focused',
            skip_assessment=True
        )
        assert profile['user']['phase'] == '完全新手'

    def test_build_profile_initial_phase_review_with_scores(self, domain_generator):
        """测试专题学习模式：根据技能分数算分"""
        config = {
            "domain_id": "test",
            "domain_name": "测试",
            "skill_tree": {
                "core_skills": [
                    {"id": "s1", "name": "技能1", "weight": 100, "initial_score": 40},
                    {"id": "s2", "name": "技能2", "weight": 100, "initial_score": 50}
                ],
                "sub_skill_groups": []
            },
            "background_fields": [],
            "phase_definitions": [
                {"name": "完全新手", "range": [0, 29]},
                {"name": "入门", "range": [30, 59]},
                {"name": "进阶", "range": [60, 84]},
                {"name": "精通", "range": [85, 100]}
            ]
        }
        # 平均分 (40+50)/2 = 45 → 入门
        profile = domain_generator._build_profile_from_config(
            config,
            learning_mode='review',
            skip_assessment=False
        )
        assert profile['user']['phase'] == '入门'

    def test_build_profile_background_fields(self, domain_generator, sample_skills_config):
        """测试背景字段构建"""
        profile = domain_generator._build_profile_from_config(sample_skills_config)
        user = profile['user']
        assert user['background']['experience'] == '无'

    def test_build_profile_learning_mode(self, domain_generator, sample_skills_config):
        """测试学习模式设置"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='review'
        )
        assert profile['user']['learning_mode'] == 'review'

    def test_build_profile_assessment_pending(self, domain_generator, sample_skills_config):
        """测试评估待处理标志：现在始终为 False"""
        profile = domain_generator._build_profile_from_config(
            sample_skills_config,
            learning_mode='review',
            skip_assessment=True
        )
        assert profile['user']['assessment_pending'] is False

    def test_resolve_initial_phase(self, domain_generator, sample_skills_config):
        """测试初始阶段解析"""
        config = sample_skills_config
        
        # beginner → 完全新手
        phase = domain_generator._resolve_initial_phase(config, 'beginner', True)
        assert phase == '完全新手'

    def test_resolve_initial_phase_review_with_scores(self, domain_generator):
        """测试专题学习模式：根据分数算分"""
        config = {
            "domain_id": "test",
            "domain_name": "测试",
            "skill_tree": {
                "core_skills": [
                    {"id": "s1", "name": "技能1", "weight": 100, "initial_score": 70},
                    {"id": "s2", "name": "技能2", "weight": 100, "initial_score": 80}
                ],
                "sub_skill_groups": []
            },
            "phase_definitions": [
                {"name": "完全新手", "range": [0, 29]},
                {"name": "入门", "range": [30, 59]},
                {"name": "进阶", "range": [60, 84]},
                {"name": "精通", "range": [85, 100]}
            ]
        }
        # 平均分 (70+80)/2 = 75 → 进阶
        phase = domain_generator._resolve_initial_phase(config, 'review', False)
        assert phase == '进阶'

    def test_ensure_domain_config_complete(self, domain_generator):
        """测试配置补全"""
        config = domain_generator._ensure_domain_config({}, '测试主题')
        assert 'domain_id' in config
        assert 'domain_name' in config
        assert 'skill_tree' in config
        assert 'knowledge_system' in config
        assert 'background_fields' in config
        assert 'phase_definitions' in config
        assert 'learning_path_prompt' in config
        assert config['domain_id'] == '测试主题'

    def test_ensure_domain_config_knowledge_point_format(self, domain_generator):
        """测试knowledge_point格式转换"""
        kp_config = {
            "knowledge_point": {
                "id": "xgboost",
                "name": "XGBoost算法",
                "description": "梯度提升树算法",
                "prerequisites": ["decision_tree", "gradient_boosting"],
                "learning_objectives": ["理解原理", "掌握调参"]
            }
        }
        config = domain_generator._ensure_domain_config(kp_config, 'XGBoost')
        assert 'skill_tree' in config
        assert 'core_skills' in config['skill_tree']
        assert config['domain_id'] == 'xgboost'
        assert config['domain_name'] == 'XGBoost算法'

    def test_ensure_domain_config_preserves_existing(self, domain_generator):
        """测试保留已有配置"""
        existing = {
            "domain_id": "custom",
            "domain_name": "自定义领域",
            "skill_tree": {
                "core_skills": [{"id": "s1", "name": "技能1", "weight": 50, "initial_score": 0}]
            }
        }
        config = domain_generator._ensure_domain_config(existing, '测试')
        assert config['domain_id'] == 'custom'
        assert config['domain_name'] == '自定义领域'
        assert config['skill_tree']['core_skills'][0]['id'] == 's1'

    @pytest.mark.asyncio
    async def test_generate_domain_config(self, domain_generator, mock_llm_client, setup_domain, prompt_loader):
        """测试AI生成领域配置"""
        response_json = json.dumps({
            "domain_id": "machine_learning",
            "domain_name": "机器学习",
            "goal_template": "掌握机器学习核心概念",
            "skill_tree": {
                "core_skills": [
                    {"id": "ml_basics", "name": "机器学习基础", "weight": 100, "initial_score": 0}
                ],
                "sub_skill_groups": []
            },
            "background_fields": [],
            "phase_definitions": [
                {"name": "完全新手", "range": [0, 30]},
                {"name": "入门", "range": [31, 60]},
                {"name": "进阶", "range": [61, 85]},
                {"name": "精通", "range": [86, 100]}
            ]
        })
        mock_llm_client.chat = AsyncMock(return_value=f"```json\n{response_json}\n```")

        config = await domain_generator.generate_domain_config('机器学习')
        assert config['domain_id'] == 'machine_learning'
        assert config['domain_name'] == '机器学习'
        assert 'skill_tree' in config

    @pytest.mark.asyncio
    async def test_generate_domain_config_invalid_json(self, domain_generator, mock_llm_client):
        """测试AI返回无效JSON"""
        mock_llm_client.chat = AsyncMock(return_value="无效响应")

        with pytest.raises(ValueError, match="AI生成的配置JSON解析失败"):
            await domain_generator.generate_domain_config('机器学习')

    @pytest.mark.asyncio
    async def test_create_domain(self, domain_generator):
        """测试创建领域"""
        config = {
            "domain_id": "new_domain",
            "domain_name": "新领域",
            "goal_template": "学习新领域",
            "skill_tree": {
                "core_skills": [{"id": "skill1", "name": "技能1", "weight": 100, "initial_score": 0}],
                "sub_skill_groups": []
            },
            "background_fields": [],
            "phase_definitions": [
                {"name": "完全新手", "range": [0, 30]},
                {"name": "入门", "range": [31, 60]},
                {"name": "进阶", "range": [61, 85]},
                {"name": "精通", "range": [86, 100]}
            ],
            "learning_path_prompt": "你是导师。"
        }
        domain_id = await domain_generator.create_domain(config)
        assert domain_id == 'new_domain'

        # 验证文件创建
        domain_dir = domain_generator.domains_dir / 'new_domain'
        assert domain_dir.exists()
        assert (domain_dir / 'skills.json').exists()

        profile_dir = domain_generator.profiles_dir / 'new_domain'
        assert profile_dir.exists()
        assert (profile_dir / 'learning_profile.json').exists()

    @pytest.mark.asyncio
    async def test_create_domain_duplicate(self, domain_generator):
        """测试创建重复领域"""
        config = {"domain_id": "python"}
        with pytest.raises(ValueError, match="领域已存在"):
            await domain_generator.create_domain(config)

    @pytest.mark.asyncio
    async def test_create_domain_empty_id(self, domain_generator):
        """测试空领域ID"""
        config = {"domain_id": ""}
        with pytest.raises(ValueError, match="domain_id 不能为空"):
            await domain_generator.create_domain(config)