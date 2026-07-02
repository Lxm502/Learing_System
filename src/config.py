"""
应用配置管理模块
- 支持config.json和.env双配置源
- 多模型提供商配置管理
- 热切换支持(无需重启)
"""
import os
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigManager:
    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or Path(__file__).parent.parent
        self.config_file = self.base_dir / 'config.json'
        self.config = self._load_or_init_config()
    
    def _load_or_init_config(self) -> Dict:
        """加载配置或从.env初始化"""
        if self.config_file.exists():
            try:
                return json.loads(self.config_file.read_text(encoding='utf-8'))
            except Exception as e:
                print(f"加载config.json失败: {e}, 使用默认配置")
        
        config = self._init_default_config()
        self.save_config(config)
        return config
    
    def _init_default_config(self) -> Dict:
        """从.env初始化默认配置"""
        return {
            "active_provider": "qwen",
            "providers": {
                "qwen": {
                    "name": "通义千问",
                    "api_key": os.getenv("QWEN_API_KEY", ""),
                    "model_name": os.getenv("QWEN_MODEL_NAME", "qwen-plus"),
                    "base_url": "https://dashscope.aliyuncs.com",
                    "endpoint_path": "/compatible-mode/v1/chat/completions",
                    "custom_endpoint": ""
                },
                "baidu": {
                    "name": "文心一言",
                    "api_key": os.getenv("BAIDU_API_KEY", ""),
                    "model_name": "ernie-4.0-turbo-8k",
                    "base_url": "https://qianfan.baidubce.com",
                    "endpoint_path": "/v2/chat/completions",
                    "custom_endpoint": ""
                },
                "doubao": {
                    "name": "豆包",
                    "api_key": os.getenv("DOUBAO_API_KEY", ""),
                    "model_name": "doubao-pro-32k",
                    "base_url": "https://ark.cn-beijing.volces.com",
                    "endpoint_path": "/api/v3/chat/completions",
                    "custom_endpoint": ""
                },
                "deepseek": {
                    "name": "DeepSeek",
                    "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
                    "model_name": "deepseek-chat",
                    "base_url": "https://api.deepseek.com",
                    "endpoint_path": "/v1/chat/completions",
                    "custom_endpoint": ""
                },
                "tencent": {
                    "name": "腾讯元宝",
                    "api_key": os.getenv("TENCENT_API_KEY", ""),
                    "model_name": "hunyuan-turbo",
                    "base_url": "https://api.hunyuan.cloud.tencent.com",
                    "endpoint_path": "/v1/chat/completions",
                    "custom_endpoint": ""
                },
                "zhipu": {
                    "name": "智谱 AI",
                    "api_key": os.getenv("ZHIPU_API_KEY", ""),
                    "model_name": "glm-4-flash",
                    "base_url": "https://open.bigmodel.cn",
                    "endpoint_path": "/api/paas/v4/chat/completions",
                    "custom_endpoint": ""
                },
                "minimax": {
                    "name": "MiniMax",
                    "api_key": os.getenv("MINIMAX_API_KEY", ""),
                    "model_name": "MiniMax-M1",
                    "base_url": "https://api.minimax.chat",
                    "endpoint_path": "/v1/text/chatcompletion_v2",
                    "custom_endpoint": ""
                },
                "google": {
                    "name": "Gemini",
                    "api_key": os.getenv("GOOGLE_API_KEY", ""),
                    "model_name": "gemini-2.0-flash",
                    "base_url": "https://generativelanguage.googleapis.com",
                    "endpoint_path": "/v1beta/openai/chat/completions",
                    "custom_endpoint": ""
                },
                "openai": {
                    "name": "ChatGPT",
                    "api_key": os.getenv("OPENAI_API_KEY", ""),
                    "model_name": "gpt-4o-mini",
                    "base_url": "https://api.openai.com",
                    "endpoint_path": "/v1/chat/completions",
                    "custom_endpoint": ""
                },
                "anthropic": {
                    "name": "Anthropic",
                    "api_key": os.getenv("ANTHROPIC_API_KEY", ""),
                    "model_name": "claude-3-5-sonnet-latest",
                    "base_url": "https://api.anthropic.com",
                    "endpoint_path": "/v1/messages",
                    "custom_endpoint": ""
                }
            },
            "system": {
                "HISTORY_LIMIT": os.getenv("HISTORY_LIMIT", "2"),
                "LEARNING_TRAJECTORY_LIMIT": os.getenv("LEARNING_TRAJECTORY_LIMIT", "30"),
                "MAX_RECORDS": os.getenv("MAX_RECORDS", "30"),
                "LLM_TIMEOUT": os.getenv("LLM_TIMEOUT", "60"),
                "LOG_LEVEL": os.getenv("LOG_LEVEL", "INFO"),
                "DEBUG_MODE": os.getenv("DEBUG_MODE", "false") == "true"
            }
        }
    
    def get_active_provider_config(self) -> Dict:
        """获取当前激活的提供商配置"""
        active = self.config.get("active_provider", "qwen")
        return self.config.get("providers", {}).get(active, {})
    
    def get_api_key(self) -> str:
        """获取当前API Key"""
        return self.get_active_provider_config().get("api_key", "")
    
    def get_model_name(self) -> str:
        """获取当前模型名称"""
        return self.get_active_provider_config().get("model_name", "")
    
    def get_base_url(self) -> str:
        """获取当前完整请求URL

        优先级: custom_endpoint(高级设置覆盖) > base_url + endpoint_path(默认写死)
        """
        provider = self.get_active_provider_config()
        custom = provider.get("custom_endpoint", "").strip()
        if custom:
            return custom

        base = provider.get("base_url", "").rstrip("/")
        endpoint = provider.get("endpoint_path", "")
        return f"{base}{endpoint}"
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取系统配置"""
        return self.config.get("system", {}).get(key, default)
    
    def get_all_providers(self) -> Dict:
        """获取所有提供商配置"""
        return self.config.get("providers", {})
    
    def get_active_provider_id(self) -> str:
        """获取当前激活的提供商ID"""
        return self.config.get("active_provider", "qwen")
    
    def update_provider(self, provider_id: str, updates: Dict) -> None:
        """更新指定提供商的配置"""
        if provider_id in self.config.get("providers", {}):
            if 'api_key' in updates and not updates['api_key']:
                del updates['api_key']
            if not updates:
                return
            self.config["providers"][provider_id].update(updates)
            self.save_config(self.config)
    
    def switch_provider(self, provider_id: str) -> bool:
        """切换激活的提供商"""
        if provider_id in self.config.get("providers", {}):
            self.config["active_provider"] = provider_id
            self.save_config(self.config)
            return True
        return False
    
    def update_system(self, updates: Dict) -> None:
        """更新系统配置"""
        if "system" not in self.config:
            self.config["system"] = {}
        self.config["system"].update(updates)
        self.save_config(self.config)
        for k, v in updates.items():
            os.environ[k] = str(v)
    
    def save_config(self, config: Dict) -> None:
        """保存配置到文件（原子写入 + 无变更跳过）"""
        new_content = json.dumps(config, ensure_ascii=False, indent=2)
        
        # 无变更则跳过写入
        if self.config_file.exists():
            try:
                old_content = self.config_file.read_text(encoding='utf-8')
                if old_content == new_content:
                    return
            except Exception:
                pass
        
        # 原子写入：先写临时文件，再 rename 覆盖
        fd, tmp_path = tempfile.mkstemp(
            suffix='.json',
            prefix='config_',
            dir=self.config_file.parent
        )
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(new_content)
            shutil.move(tmp_path, str(self.config_file))
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
