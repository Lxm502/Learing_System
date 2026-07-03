"""
DomainManager 测试
"""
import json
import pytest
from pathlib import Path


class TestDomainManager:
    def test_init_domain_manager(self, domain_manager, setup_domain):
        assert domain_manager.domain_id == 'python'
        assert domain_manager.domain_dir == setup_domain['domain_dir']
        assert domain_manager.profile_dir == setup_domain['profiles_dir'] / 'python'
        assert domain_manager.sessions_dir == setup_domain['sessions_dir'] / 'python'

    def test_load_skills_config(self, domain_manager, sample_skills_config):
        assert domain_manager.skills_config['domain_name'] == 'Python编程'
        assert domain_manager.skills_config['domain_icon'] == '🐍'

    def test_switch_domain(self, domain_manager, setup_domain):
        new_domain_dir = setup_domain['domains_dir'] / 'physics'
        new_domain_dir.mkdir(parents=True)
        (new_domain_dir / 'skills.json').write_text(
            json.dumps({"domain_id": "physics", "domain_name": "物理", "domain_icon": "⚛️", "skill_tree": {"core_skills": [], "sub_skill_groups": []}}, ensure_ascii=False),
            encoding='utf-8'
        )
        
        result = domain_manager.switch_domain('physics')
        assert result is True
        assert domain_manager.domain_id == 'physics'
        assert domain_manager.skills_config['domain_name'] == '物理'

    def test_switch_domain_nonexistent(self, domain_manager):
        result = domain_manager.switch_domain('nonexistent')
        assert result is False

    def test_switch_domain_same(self, domain_manager):
        result = domain_manager.switch_domain('python')
        assert result is True

    def test_active_domain_file_updated(self, domain_manager, setup_domain):
        new_domain_dir = setup_domain['domains_dir'] / 'physics'
        new_domain_dir.mkdir(parents=True)
        (new_domain_dir / 'skills.json').write_text(
            json.dumps({"domain_id": "physics", "domain_name": "物理", "domain_icon": "⚛️", "skill_tree": {"core_skills": [], "sub_skill_groups": []}}, ensure_ascii=False),
            encoding='utf-8'
        )
        domain_manager.switch_domain('physics')
        active_file = setup_domain['profiles_dir'] / 'active_domain.json'
        data = json.loads(active_file.read_text(encoding='utf-8'))
        assert data['active_domain'] == 'physics'
        assert 'last_switched' in data
        assert len(data.get('domain_history', [])) > 0

    def test_default_skills_config(self, temp_dir):
        from src.domain_manager import DomainManager
        domains_dir = temp_dir / 'domains'
        profiles_dir = temp_dir / 'profiles'
        domains_dir.mkdir(parents=True)
        profiles_dir.mkdir(parents=True)
        
        domain_dir = domains_dir / 'test_domain'
        domain_dir.mkdir(parents=True)
        
        active_file = profiles_dir / 'active_domain.json'
        active_file.write_text(
            json.dumps({"active_domain": "test_domain"}, ensure_ascii=False),
            encoding='utf-8'
        )
        
        manager = DomainManager(temp_dir)
        config = manager.skills_config
        assert config['domain_id'] == 'general'
        assert config['domain_name'] == '通用学习'
        assert config['domain_icon'] == '📚'
        assert 'skill_tree' in config

    def test_load_active_domain_default(self, temp_dir):
        from src.domain_manager import DomainManager
        profiles_dir = temp_dir / 'profiles'
        profiles_dir.mkdir(parents=True)
        
        domains_dir = temp_dir / 'domains'
        (domains_dir / 'machine_learning').mkdir(parents=True)
        (domains_dir / 'machine_learning' / 'skills.json').write_text(
            json.dumps({"domain_id": "machine_learning", "domain_name": "机器学习", "skill_tree": {"core_skills": [], "sub_skill_groups": []}}, ensure_ascii=False),
            encoding='utf-8'
        )
        
        manager = DomainManager(temp_dir)
        assert manager.domain_id == 'machine_learning'
