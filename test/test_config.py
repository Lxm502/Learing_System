"""
ConfigManager 测试
"""
import os
import json
import pytest
from pathlib import Path


class TestConfigManager:
    def test_load_config(self, config_manager):
        assert config_manager.config['active_provider'] == 'qwen'
        assert 'providers' in config_manager.config
        assert 'system' in config_manager.config

    def test_get_active_provider_config(self, config_manager):
        provider = config_manager.get_active_provider_config()
        assert provider['api_key'] == 'test-key-123'
        assert provider['model_name'] == 'qwen-test'

    def test_get_api_key(self, config_manager):
        assert config_manager.get_api_key() == 'test-key-123'

    def test_get_model_name(self, config_manager):
        assert config_manager.get_model_name() == 'qwen-test'

    def test_get_base_url(self, config_manager):
        assert 'test.example.com' in config_manager.get_base_url()

    def test_get_system_config(self, config_manager):
        assert config_manager.get('HISTORY_LIMIT') == '3'
        assert config_manager.get('LEARNING_TRAJECTORY_LIMIT') == '30'
        assert config_manager.get('LOG_LEVEL') == 'DEBUG'
        assert config_manager.get('NON_EXISTENT', 'default') == 'default'

    def test_get_all_providers(self, config_manager):
        providers = config_manager.get_all_providers()
        assert 'qwen' in providers
        assert 'deepseek' in providers
        assert len(providers) == 2

    def test_get_active_provider_id(self, config_manager):
        assert config_manager.get_active_provider_id() == 'qwen'

    def test_update_provider(self, config_manager):
        config_manager.update_provider('deepseek', {
            'api_key': 'new-key',
            'model_name': 'deepseek-v3'
        })
        providers = config_manager.get_all_providers()
        assert providers['deepseek']['api_key'] == 'new-key'
        assert providers['deepseek']['model_name'] == 'deepseek-v3'

    def test_switch_provider(self, config_manager):
        result = config_manager.switch_provider('deepseek')
        assert result is True
        assert config_manager.get_active_provider_id() == 'deepseek'

    def test_switch_provider_nonexistent(self, config_manager):
        result = config_manager.switch_provider('nonexistent')
        assert result is False
        assert config_manager.get_active_provider_id() == 'qwen'

    def test_update_system(self, config_manager):
        config_manager.update_system({'HISTORY_LIMIT': '5'})
        assert config_manager.get('HISTORY_LIMIT') == '5'
        assert os.environ.get('HISTORY_LIMIT') == '5'

    def test_save_and_reload_config(self, temp_dir):
        config_file = temp_dir / 'config.json'
        from src.config import ConfigManager
        
        config = ConfigManager(temp_dir)
        config.update_provider('qwen', {'api_key': 'save-test'})
        
        config2 = ConfigManager(temp_dir)
        providers = config2.get_all_providers()
        assert providers['qwen']['api_key'] == 'save-test'

    def test_init_default_config(self, temp_dir):
        from src.config import ConfigManager
        config_manager = ConfigManager(temp_dir)
        config = config_manager.config
        assert 'providers' in config
        assert 'system' in config
        assert 'active_provider' in config
