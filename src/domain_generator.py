"""
领域生成和创建模块
- AI生成领域配置
- 创建领域目录和文件
"""
import json
import re
import datetime
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class DomainGenerator:
    def __init__(self, base_dir: Path, config_manager=None, llm_client=None, prompt_manager=None):
        self.base_dir = base_dir
        self.domains_dir = base_dir / 'domains'
        self.profiles_dir = base_dir / 'profiles'
        self.config_manager = config_manager
        self.llm_client = llm_client
        self.prompt_manager = prompt_manager
    
    def _create_domain(self, domain_id: str, config: Dict, profile_data: Optional[Dict] = None) -> str:
        """创建领域目录和文件

        Args:
            domain_id: 领域ID
            config: 领域配置
            profile_data: 已构建好的学习档案（可选）。若为 None 则用 _build_profile_from_config 生成。
        """
        domain_dir = self.domains_dir / domain_id
        profile_dir = self.profiles_dir / domain_id
        sessions_dir = self.base_dir / 'sessions' / domain_id

        domain_dir.mkdir(parents=True, exist_ok=True)
        profile_dir.mkdir(parents=True, exist_ok=True)
        sessions_dir.mkdir(parents=True, exist_ok=True)

        skills_file = domain_dir / 'skills.json'
        skills_file.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )

        if profile_data is None:
            profile_data = self._build_profile_from_config(config)

        profile_json_file = profile_dir / 'learning_profile.json'
        profile_json_file.write_text(
            json.dumps(profile_data, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )

        # 初始化空的 history 独立文件
        history_file = profile_dir / 'history.jsonl'
        if not history_file.exists():
            history_file.write_text('', encoding='utf-8')

        return domain_id

    def _resolve_initial_phase(
        self,
        config: Dict,
        learning_mode: str,
        skip_assessment: bool = False
    ) -> str:
        """根据学习方式推断初始阶段

        前端只有 2 种方式：
          - beginner（从头开始学）：零基础，直接返回完全新手
          - topic（专题学习）：经 API 映射为 review/focused，
            基于 skill_tree 中 initial_score 的平均分定位阶段
        """
        phase_defs = config.get('phase_definitions') or [
            {"name": "完全新手", "range": [0, 29]},
            {"name": "入门", "range": [30, 59]},
            {"name": "进阶", "range": [60, 84]},
            {"name": "精通", "range": [85, 100]}
        ]

        # 从头开始学 → 完全新手
        if learning_mode == 'beginner':
            return phase_defs[0]['name']

        # 专题学习（review/focused）：根据技能初始分数算分
        core_skills = config.get('skill_tree', {}).get('core_skills', [])
        if not core_skills:
            return phase_defs[0]['name']

        total = sum(s.get('initial_score', 0) for s in core_skills)
        avg_score = total / len(core_skills)

        for p in phase_defs:
            lo, hi = p.get('range', [0, 0])
            if lo <= avg_score <= hi:
                return p['name']

        return phase_defs[0]['name']

    def _build_profile_from_config(
        self,
        config: Dict,
        learning_mode: str = 'beginner',
        skip_assessment: bool = False
    ) -> Dict:
        """从领域配置构建初始学习档案

        Args:
            config: 领域配置
            learning_mode: 学习模式 (beginner=从头开始学, review/focused=专题学习)
            skip_assessment: 是否跳过能力评估（前端始终传 False）
        """
        core_skills = {}
        for skill in config.get('skill_tree', {}).get('core_skills', []):
            core_skills[skill['id']] = skill.get('initial_score', 0)

        sub_skills = {}
        for group in config.get('skill_tree', {}).get('sub_skill_groups', []):
            cat_skills = {}
            for skill in group.get('skills', []):
                cat_skills[skill['id']] = skill.get('initial_score', 0)
            sub_skills[group['category_name']] = cat_skills

        background = {}
        for field in config.get('background_fields', []):
            background[field['id']] = field.get('default', '')

        initial_phase = self._resolve_initial_phase(config, learning_mode, skip_assessment)

        return {
            "version": "2.0",
            "domain_id": config.get('domain_id', 'unknown'),
            "last_updated": datetime.datetime.now().isoformat(),
            "user": {
                "phase": initial_phase,
                "learning_mode": learning_mode,
                "assessment_pending": False,
                "goal": config.get('goal_template', ''),
                "background": background,
                "preferences": {}
            },
            "skills": {
                "core": core_skills,
                "sub_skills": sub_skills
            },
            "current_focus": {
                "assessment": "",
                "training_priorities": [],
                "blind_spots": [],
                "next_steps": []
            },
        }

    
    async def generate_domain_config(self, topic: str) -> Dict:
        """使用AI生成领域配置"""
        from src.prompt_loader import PromptLoader
        from src.response_parser import ResponseParser
        loader = PromptLoader.get_instance(self.base_dir)
        prompt_template = loader.load('domain_generation', {'topic': topic})

        if not self.llm_client:
            raise ValueError("LLM客户端未配置")

        messages = [{"role": "user", "content": prompt_template}]
        response = await self.llm_client.chat(messages, temperature=0.5, timeout=180)

        json_str = ResponseParser.extract_json_str(response)
        if not json_str:
            raise ValueError("AI生成的配置JSON解析失败: 无法从响应中提取JSON")

        try:
            config = json.loads(json_str)

            # 验证和补充必需字段
            config = self._ensure_domain_config(config, topic)

            return config
        except json.JSONDecodeError as e:
            raise ValueError(f"AI生成的配置JSON解析失败: {e}")

    async def generate_topic_roadmap(
        self,
        user_input: str,
        topic_analysis: Dict,
        assessment_result: Dict
    ) -> Dict:
        """专题学习：根据用户输入+主题分析+评估结果生成个性化学习路线图

        Args:
            user_input: 用户输入的主题
            topic_analysis: 主题分析结果（来自 generate_topic_assessment）
            assessment_result: 评估结果（来自 evaluate_answers）

        Returns:
            完整的领域配置 dict
        """
        from src.prompt_loader import PromptLoader
        loader = PromptLoader.get_instance(self.base_dir)

        if not self.llm_client:
            raise ValueError("LLM客户端未配置")

        prompt = loader.load('topic_roadmap', {
            'user_input': user_input,
            'topic_analysis': json.dumps(topic_analysis, ensure_ascii=False, indent=2),
            'assessment_result': json.dumps(assessment_result, ensure_ascii=False, indent=2)
        })

        messages = [
            {"role": "system", "content": "你是学习路径设计师。请严格按照要求的JSON格式输出，不要添加任何其他文字。"},
            {"role": "user", "content": prompt}
        ]

        response = await self.llm_client.chat(messages, temperature=0.5)

        # 解析 JSON
        response_text = response.strip()
        if response_text.startswith('```'):
            response_text = response_text.split('```', 2)[1]
            if response_text.startswith('json'):
                response_text = response_text[4:]
            response_text = response_text.strip()

        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        json_str = json_match.group(0).strip() if json_match else response_text

        try:
            config = json.loads(json_str)
            config = self._ensure_domain_config(config, user_input)
            return config
        except json.JSONDecodeError as e:
            raise ValueError(f"专题路线图JSON解析失败: {e}")
    
    def _ensure_domain_config(self, config: Dict, topic: str) -> Dict:
        """确保配置包含完整的领域结构，处理AI返回knowledge_point格式的情况"""
        
        # 情况1: AI返回了knowledge_point格式，转换为完整领域配置
        if 'knowledge_point' in config and 'skill_tree' not in config:
            kp = config['knowledge_point']
            kp_name = kp.get('name', topic)
            kp_id = kp.get('id', topic.lower().replace(' ', '_')[:30])
            
            prerequisites = kp.get('prerequisites', [])
            prereq_skills = [{"id": p, "name": p.replace('_', ' ').title(), "weight": 15, "initial_score": 0} for p in prerequisites]
            
            config = {
                "domain_id": kp_id,
                "domain_name": kp_name,
                "domain_icon": "📚",
                "domain_color": "#3B82F6",
                "goal_template": f"掌握{kp_name}的核心原理与实战应用",
                "skill_tree": {
                    "core_skills": [
                        {"id": "core_principles", "name": "原理理解", "weight": 35, "initial_score": 0},
                        {"id": "core_practice", "name": "实战应用", "weight": 35, "initial_score": 0},
                        {"id": "core_advanced", "name": "高级技巧", "weight": 30, "initial_score": 0}
                    ],
                    "sub_skill_groups": [
                        {
                            "category_name": "核心知识点",
                            "icon": "🎯",
                            "skills": [
                                {"id": "kp_main", "name": kp_name, "initial_score": 0}
                            ] + [
                                {"id": f"prereq_{i}", "name": f"前置知识: {p.replace('_', ' ')}", "initial_score": 0}
                                for i, p in enumerate(prerequisites[:3])
                            ]
                        }
                    ]
                },
                "knowledge_system": {
                    "categories": [
                        {
                            "name": "核心概念",
                            "icon": "🧠",
                            "description": kp.get('description', ''),
                            "skills": kp.get('learning_objectives', [])
                        }
                    ]
                },
                "background_fields": [
                    {"id": "experience_level", "name": "经验水平", "type": "select", "options": ["零基础", "有基础", "有经验"], "default": ""},
                    {"id": "goal", "name": "学习目标", "type": "text", "options": [], "default": ""}
                ],
                "phase_definitions": [
                    {"name": "完全新手", "range": [0, 20]},
                    {"name": "入门", "range": [21, 50]},
                    {"name": "进阶", "range": [51, 80]},
                    {"name": "精通", "range": [81, 100]}
                ],
                "learning_path_prompt": f"你是一位资深{kp_name}导师，使用苏格拉底教学法引导用户。"
            }
            logger.info(f"将knowledge_point格式转换为完整领域配置: {kp_name}")
            return config
        
        # 情况2: 已有完整配置，确保必需字段存在
        if 'skill_tree' not in config:
            config['skill_tree'] = {
                "core_skills": [
                    {"id": "core_skill_1", "name": "核心技能", "weight": 100, "initial_score": 0}
                ],
                "sub_skill_groups": []
            }
        
        if 'knowledge_system' not in config:
            config['knowledge_system'] = {"categories": []}
        
        if 'background_fields' not in config:
            config['background_fields'] = []
        
        if 'phase_definitions' not in config:
            config['phase_definitions'] = [
                {"name": "完全新手", "range": [0, 20]},
                {"name": "入门", "range": [21, 50]},
                {"name": "进阶", "range": [51, 80]},
                {"name": "精通", "range": [81, 100]}
            ]
        
        if 'learning_path_prompt' not in config:
            config['learning_path_prompt'] = f"你是一位资深{config.get('domain_name', topic)}导师。"
        
        if 'domain_id' not in config:
            config['domain_id'] = topic.lower().replace(' ', '_')[:30]
        
        if 'domain_name' not in config:
            config['domain_name'] = topic
        
        return config
    
    async def create_domain(
        self,
        config: Dict,
        learning_mode: str = 'beginner',
        skip_assessment: bool = False
    ) -> str:
        """创建领域

        Args:
            config: 领域配置
            learning_mode: 学习模式 (beginner/review/focused)
            skip_assessment: 是否跳过能力评估
        """
        domain_id = config.get('domain_id', '')
        if not domain_id:
            raise ValueError("domain_id 不能为空")

        domain_dir = self.domains_dir / domain_id
        if domain_dir.exists():
            raise ValueError(f"领域已存在: {domain_id}")

        profile_data = self._build_profile_from_config(
            config,
            learning_mode=learning_mode,
            skip_assessment=skip_assessment
        )
        self._create_domain(domain_id, config, profile_data=profile_data)

        # 预生成 system prompt（知识体系固定，一次写入）
        if self.prompt_manager:
            self.prompt_manager.create_base_prompt(domain_id, config)

        return domain_id
