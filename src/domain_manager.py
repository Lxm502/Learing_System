"""
领域管理模块
- 加载领域配置
- 切换领域
- 激活领域记录
"""
import json
import datetime
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_PHASE_DEFINITIONS = [
    {"name": "完全新手", "range": [0, 25]},
    {"name": "入门", "range": [26, 50]},
    {"name": "进阶", "range": [51, 75]},
    {"name": "精通", "range": [76, 100]}
]


class DomainManager:
    def __init__(self, base_dir: Path, config_manager=None):
        self.base_dir = base_dir
        self.domains_dir = base_dir / 'domains'
        self.profiles_dir = base_dir / 'profiles'
        self.sessions_base_dir = base_dir / 'sessions'
        self.config_manager = config_manager
        
        self.domain_id = self._load_active_domain()
        self.domain_dir = self.domains_dir / self.domain_id
        self.profile_dir = self.profiles_dir / self.domain_id
        self.sessions_dir = self.sessions_base_dir / self.domain_id
        
        self.skills_config = self._load_skills_config()
        
        logger.info(f"领域管理器初始化完成 | 领域: {self.domain_id}")
    
    def _load_active_domain(self) -> str:
        """加载当前激活的领域"""
        active_file = self.profiles_dir / 'active_domain.json'
        if active_file.exists():
            try:
                data = json.loads(active_file.read_text(encoding='utf-8'))
                domain_id = data.get('active_domain', '')
                if domain_id and (self.domains_dir / domain_id).exists():
                    return domain_id
            except (json.JSONDecodeError, OSError):
                pass

        domains = sorted([d.name for d in self.domains_dir.iterdir() if d.is_dir()])
        return domains[0] if domains else 'default'
    
    def _load_skills_config(self) -> Dict:
        """加载领域技能配置"""
        skills_file = self.domain_dir / 'skills.json'
        if not skills_file.exists():
            logger.warning(f"领域配置不存在: {skills_file}, 使用默认配置")
            return self._create_default_skills_config()
        try:
            return json.loads(skills_file.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError) as e:
            logger.error(f"加载领域配置失败: {e}")
            return self._create_default_skills_config()
    
    def _create_default_skills_config(self) -> Dict:
        """创建默认领域配置"""
        return {
            "domain_id": "general",
            "domain_name": "通用学习",
            "domain_icon": "📚",
            "domain_color": "#666666",
            "goal_template": "掌握该领域知识",
            "skill_tree": {
                "core_skills": [
                    {"id": "core_skill_1", "name": "核心技能", "weight": 100, "initial_score": 0}
                ],
                "sub_skill_groups": []
            },
            "background_fields": [],
            "phase_definitions": DEFAULT_PHASE_DEFINITIONS,
            "learning_path_prompt": "你是一个专业的学习助手，请用苏格拉底教学法引导用户思考。"
        }
    
    def switch_domain(self, new_domain_id: str) -> bool:
        """切换到新领域"""
        if new_domain_id == self.domain_id:
            return True
        
        domain_dir = self.domains_dir / new_domain_id
        if not domain_dir.exists():
            logger.error(f"领域不存在: {new_domain_id}")
            return False
        
        self.domain_id = new_domain_id
        self.domain_dir = domain_dir
        self.profile_dir = self.profiles_dir / new_domain_id
        self.sessions_dir = self.sessions_base_dir / new_domain_id
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        
        self.skills_config = self._load_skills_config()
        self._update_active_domain(new_domain_id)
        
        logger.info(f"切换领域: {new_domain_id}")
        return True
    
    def _update_active_domain(self, domain_id: str):
        """更新激活领域记录"""
        active_file = self.profiles_dir / 'active_domain.json'
        if active_file.exists():
            try:
                data = json.loads(active_file.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError):
                data = {"active_domain": None, "domain_history": []}
        else:
            data = {"active_domain": None, "domain_history": []}
        
        data['active_domain'] = domain_id
        data['last_switched'] = datetime.datetime.now().isoformat()
        
        history = data.get('domain_history', [])
        existing = next((h for h in history if h.get('domain_id') == domain_id), None)
        if existing:
            existing['last_active'] = data['last_switched']
        else:
            history.append({
                "domain_id": domain_id,
                "last_active": data['last_switched'],
                "session_count": 0
            })
        data['domain_history'] = history
        
        active_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    
    def delete_domain(self, domain_id: str) -> Dict:
        """删除领域及其所有相关数据
        
        Args:
            domain_id: 要删除的领域ID
            
        Returns:
            删除结果，包含 success、message、deleted_items
        """
        if not domain_id:
            return {"success": False, "error": "领域ID不能为空"}
        
        if domain_id == self.domain_id:
            return {"success": False, "error": "无法删除当前正在使用的领域，请先切换到其他领域"}
        
        domain_dir = self.domains_dir / domain_id
        profile_dir = self.profiles_dir / domain_id
        sessions_dir = self.sessions_base_dir / domain_id
        
        deleted_items = []
        
        dirs_to_delete = [
            (domain_dir, "领域配置"),
            (profile_dir, "学习进度"),
            (sessions_dir, "会话记录")
        ]
        
        for dir_path, dir_name in dirs_to_delete:
            if dir_path.exists():
                try:
                    import shutil
                    shutil.rmtree(dir_path)
                    deleted_items.append(dir_name)
                    logger.info(f"已删除{dir_name}: {dir_path}")
                except OSError as e:
                    logger.error(f"删除{dir_name}失败: {e}")
                    return {"success": False, "error": f"删除{dir_name}失败: {e}"}
        
        # 从历史记录中移除
        active_file = self.profiles_dir / 'active_domain.json'
        if active_file.exists():
            try:
                data = json.loads(active_file.read_text(encoding='utf-8'))
                history = data.get('domain_history', [])
                data['domain_history'] = [h for h in history if h.get('domain_id') != domain_id]
                active_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"更新历史记录失败: {e}")
        
        logger.info(f"领域删除完成: {domain_id}, 删除了: {', '.join(deleted_items)}")
        return {
            "success": True,
            "message": f"已删除领域「{domain_id}」",
            "deleted_items": deleted_items
        }
    
    def list_all_domains(self) -> list:
        """列出所有可用的领域"""
        domain_list = []
        if self.domains_dir.exists():
            for d in sorted(self.domains_dir.iterdir()):
                if d.is_dir():
                    skills_file = d / 'skills.json'
                    if skills_file.exists():
                        try:
                            config = json.loads(skills_file.read_text(encoding='utf-8'))
                            domain_list.append({
                                "id": d.name,
                                "name": config.get('domain_name', d.name),
                                "icon": config.get('domain_icon', '📚')
                            })
                        except (json.JSONDecodeError, OSError):
                            domain_list.append({"id": d.name, "name": d.name, "icon": "📚"})
        return domain_list
